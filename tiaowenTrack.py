import cv2
import numpy as np
from time import time

# 设置roi_center_array为全局变量
# 当连续5s无法识别到目标时，需要添加舵机控制的代码，每次旋转10度来搜索目标
# 修改跟踪识别的代码


class YellowStripeTracker:
    def __init__(self, camera_index=1):
        # 摄像头参数
        self.fps = 30  # 帧率调整至15，降低树莓派cpu负载
        self.frame_width = 640
        self.frame_height = 480

        # 跟踪状态
        self.roi_center_array = []  # 历史中心点
        self.roi_dims_array = []  # 历史尺寸
        self.roi_hist = None  # CamShift 直方图
        self.track_window = None  # 跟踪窗口
        self.cnt = 0  # 帧计数器
        self.circle = 20  # 识别跟踪周期5s

        # 颜色阈值
        self.yellow_low = np.array([15, 70, 150])
        self.yellow_upper = np.array([35, 255, 255])
        self.black_low = np.array([0, 0, 0])
        self.black_upper = np.array([180, 255, 100])

        # 初始化摄像头
        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)

        if not self.cap.isOpened():
            raise RuntimeError("无法打开摄像头")

    def __del__(self):
        """资源清理"""
        if self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()

    def hough_detect_line(self, dilate_mask):
        """霍夫变换检测直线"""
        #  canny边缘检测
        edges = cv2.Canny(dilate_mask, 100, 200, apertureSize=3)  # 调参

        # 使用HoughLinesP效率更高，这里需调参
        lines = cv2.HoughLinesP(
            edges, rho=2, theta=np.pi / 180, threshold=30,
            minLineLength=10, maxLineGap=5
        )

        if lines is not None:
            # Compute theta for each line segment
            thetas = []
            for l in lines:
                x1, y1, x2, y2 = l[0]
                theta = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi % 180
                thetas.append(theta)

            # 在直方图中找到显著的theta值
            bins = np.arange(0, 181, 5)
            hist, _ = np.histogram(thetas, bins=bins)
            dominant_bin = np.argmax(hist)
            theta_dom = (bins[dominant_bin] + bins[dominant_bin + 1]) / 2  # 取箱图区间的中间值
            theta_dom_rad = theta_dom * np.pi / 180

            # 选择theta为显著值的线段
            selected_lines = []
            for l, theta in zip(lines, thetas):
                angle_diff = min(abs(theta - theta_dom), 180 - abs(theta - theta_dom))
                if angle_diff < 3:
                    selected_lines.append(l[0])

            # 得到筛选后的线段点集
            points = []
            for l in selected_lines:
                x1, y1, x2, y2 = l
                points.append((x1, y1))
                points.append((x2, y2))
            if len(points) < 10:
                return None

            return (points, theta_dom_rad)  # 传入元组
        else:
            return None

    def get_roi(self, points, known_theta_axis_rad):
        """
        已知直线上的点集，检测4条平行的直线。方法：kmean对rho进行聚类
        """
        # 判断是否有足够的数据量，没有则返回None
        if points is None or len(points) < 10:
            print("Error: Not enough points provided.")
            return None
        if len(points) < 4:
            print("Error: Not enough points for K-Means (k=4). Need at least 4 points.")
            return None

        # 转化为kmeans需要的数据形式（因为像素坐标必须是int）
        points_np = np.array(points, dtype=np.float32)

        # 计算垂直于条纹的法线于x轴的夹角
        theta_normal_rad = known_theta_axis_rad + np.pi / 2.0
        theta_normal_rad = np.arctan2(np.sin(theta_normal_rad), np.cos(theta_normal_rad))
        # 标准化映射到-pi和+pi之间，第一个参数是y坐标，第二个参数是x坐标

        # 计算rho
        cos_normal = np.cos(theta_normal_rad)
        sin_normal = np.sin(theta_normal_rad)
        rhos = points_np[:, 0] * cos_normal + points_np[:, 1] * sin_normal  # 不用for循环，快速计算出rho数组，还不用预先初始化变量

        # 二维投影到一维，是一维数据
        rhos_for_kmeans = rhos.reshape(-1, 1).astype(np.float32)

        # 采用kmeans找到4个聚类中心
        num_clusters = 4
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)  # (type, max_iter, epsilon)
        attempts = 10  # kmeans 执行的次数，建议5-20

        try:
            compactness, labels, centers = cv2.kmeans(rhos_for_kmeans,
                                                      num_clusters,
                                                      None,  # bestLabels (output) - we don't need to pass one in
                                                      criteria,
                                                      attempts,
                                                      cv2.KMEANS_RANDOM_CENTERS)  # or cv2.KMEANS_PP_CENTERS 更加智能的初始化
            # rho 返回的是聚类后的rhos值
        except cv2.error as e:
            print(f"cv2.kmeans error: {e}")
            print("can not carry out cv2.kmeans")
            return None

        if centers is None:
            print("no found centers")
            return None

        rho_centers_estimated = np.sort(centers.flatten())  # 将（4，1）转化为（0，1）二维数组平展为一维的，升序排列

        len_rho_centers_estimated = len(rho_centers_estimated)

        rho_inner1 = 0
        rho_inner2 = 0

        # 识别两条内线
        if len_rho_centers_estimated == 0:
            print("len_rho_centers_estimated is zero")
            return None
        elif len_rho_centers_estimated == 1:
            print("only one centers be identified")
            return None
        elif len_rho_centers_estimated == 2:
            print("only two centers be identified")
            rho_inner1, rho_inner2 = map(np.float32, rho_centers_estimated)
        elif len_rho_centers_estimated == 3:
            print("only three centers be identified")
            rho_inner1 = rho_centers_estimated[0]
            rho_inner2 = rho_centers_estimated[2]  # 距离直接取两端来判断
        elif len_rho_centers_estimated == 4:
            print("four centers be identified")
            # 获得内线
            diffs = np.abs(rho_centers_estimated[:, np.newaxis] - rho_centers_estimated)  # 广播，增加一个维度，用矩阵来处理
            i, j = np.triu_indices(4, k=1)  # 获取上三角矩阵，不包含对角线，i和j为矩阵的索引值
            pair_diffs = diffs[i, j]  # 将插值储存在数组中
            pair_indices = list(zip(i, j))  # 储存索引值
            sorted_indices = np.argsort(pair_diffs)[::-1]
            third_largest_idx = sorted_indices[2]  # 找到第三大的差值，为内线
            rho_idx1, rho_idx2 = pair_indices[third_largest_idx]  # 找到对应索引值
            rho_inner1 = rho_centers_estimated[rho_idx1]
            rho_inner2 = rho_centers_estimated[rho_idx2]
        else:
            print("more four centers be identified")
            # 如果聚类数不止四个
            # 图片在成像区域内的不同，选择的两个线不一定是内线，通过计算距离来判断，
            rho_inner1 = rho_centers_estimated[0]
            rho_inner2 = rho_centers_estimated[3]

        # 计算roi区域的参数x，y，w，h
        if rho_inner1 and rho_inner2:
            roi_height = abs(rho_inner2 - rho_inner1)

            if roi_height < 1e-3:
                print("centers are too close")
                roi_height = 5.0
            elif roi_height > self.frame_height:
                print("roi_height is too large")
                roi_height = self.frame_height

            rho_roi_center = (rho_inner1 + rho_inner2) / 2.0

            cos_axis = np.cos(known_theta_axis_rad)
            sin_axis = np.sin(known_theta_axis_rad)
            projected_t = points_np[:, 0] * cos_axis + points_np[:, 1] * sin_axis

            t_min, t_max = np.min(projected_t), np.max(projected_t)
            roi_width = t_max - t_min

            if roi_width < 1e-3:
                print("roi length is near zero")
                roi_width = 1.0
            elif roi_width > self.frame_width:
                print("roi_width is too large")
                roi_width = self.frame_width

            t_roi_center = (t_min + t_max) / 2.0

            det_M = np.sin(known_theta_axis_rad - theta_normal_rad)
            if abs(abs(det_M) - 1.0) > 1e-6:
                print(f"Warning: Determinant for center calculation is {det_M}, not +/-1.")
                return None
            else:

                center_x = (1 / det_M) * (rho_roi_center * sin_axis - t_roi_center * sin_normal)
                center_y = (1 / det_M) * (-rho_roi_center * cos_axis + t_roi_center * cos_normal)

                roi_angle_deg = np.rad2deg(known_theta_axis_rad)

                self.roi_center_array.append((center_x, center_y))
                self.roi_dims_array.append((roi_width, roi_height))

                return center_x, center_y, roi_width, roi_height, roi_angle_deg

        else:
            print("rho_inner is zero")
            return None


    def detect_yellow_black_stripes(self, hsv_frame):
        """检测ROI内的黄黑条纹，返回掩码"""
        # 形态学操作
        kernel1 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
        kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 2))

        yellow_mask = cv2.inRange(hsv_frame, self.yellow_low, self.yellow_upper)
        dilate_yellow_mask = cv2.dilate(yellow_mask, kernel1, iterations=2)
        dilate_yellow_mask = cv2.GaussianBlur(dilate_yellow_mask, (3, 3), 0)

        black_mask = cv2.inRange(hsv_frame, self.black_low, self.black_upper)
        dilate_black_mask = cv2.dilate(black_mask, kernel2, iterations=3)
        dilate_black_mask = cv2.GaussianBlur(dilate_black_mask, (3, 3), 0)

        mask = cv2.bitwise_and(dilate_yellow_mask, dilate_black_mask)

        return mask

    def camshift_track(self, hsv_frame):
        """改进的CamShift跟踪，结合黄黑条纹轮廓检测并扩展窗口到整个目标"""
        if self.track_window is None or self.roi_hist is None:
            print('camshift未初始化')
            return None

        try:
            print("开始跟踪")
            # 计算反向投影并执行CamShift
            dst = cv2.calcBackProject([hsv_frame], [0], self.roi_hist, [0, 180], 1)
            term_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 8, 1)
            ret, self.track_window = cv2.CamShift(dst, self.track_window, term_crit)

            x, y, w, h = self.track_window
            # 防止越界
            x = max(0, x)
            y = max(0, y)
            w = min(w, hsv_frame.shape[1] - x)
            h = min(h, hsv_frame.shape[0] - y)
            roi = hsv_frame[y:y + h, x:x + w]

            # 检测黄黑条纹掩码
            mask = self.detect_yellow_black_stripes(roi)
            if np.count_nonzero(mask) > 0:
                # 寻找所有轮廓
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    # 过滤小轮廓（面积阈值可调）
                    min_area = 50  # 根据实际场景调整
                    valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]
                    if valid_contours:
                        # 计算所有有效轮廓的边界框
                        all_x, all_y, all_w, all_h = [], [], [], []
                        for cnt in valid_contours:
                            cx, cy, cw, ch = cv2.boundingRect(cnt)
                            all_x.append(cx)
                            all_y.append(cy)
                            all_w.append(cw)
                            all_h.append(ch)
                        # 扩展跟踪窗口：x_min到x_max + w_max, y_min到y_max + h_max
                        x_min = min(all_x)
                        y_min = min(all_y)
                        x_max = max([x + w for x, w in zip(all_x, all_w)])
                        y_max = max([y + h for y, h in zip(all_y, all_h)])
                        # 更新跟踪窗口（相对于ROI）
                        new_x = x + x_min
                        new_y = y + y_min
                        new_w = x_max - x_min
                        new_h = y_max - y_min
                        # 确保新窗口在图像范围内
                        new_x = max(0, new_x)
                        new_y = max(0, new_y)
                        new_w = min(new_w, hsv_frame.shape[1] - new_x)
                        new_h = min(new_h, hsv_frame.shape[0] - new_y)
                        self.track_window = (new_x, new_y, new_w, new_h)

            # 计算中心点和ROI尺寸
            x, y, w, h = self.track_window
            center_x = float(x) + w / 2.0
            center_y = float(y) + h / 2.0
            roi_width = float(w)
            roi_height = float(h)

            self.roi_center_array.append((center_x, center_y))
            self.roi_dims_array.append((roi_width, roi_height))

            return center_x, center_y, roi_width, roi_height

        except Exception as e:
            print(f"track failed: {e}")
            return None

    def process_frame(self, frame):
        """处理单帧"""
        # 预处理
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # 形态学操作
        mask = self.detect_yellow_black_stripes(hsv_frame)

        cv2.imshow('mask', mask)

        # 识别
        if self.cnt == 0:  # 识别周期
            detect_start_time = time()
            result = self.hough_detect_line(mask)
            if result:
                points, theta_dom_rad = result
                roi_params = self.get_roi(points, theta_dom_rad)
                if roi_params:
                    cx, cy, w, h, angle = roi_params
                    # 初始化跟踪器
                    x = int(cx - w / 2)
                    y = int(cy - h / 2)
                    int_w = int(w)
                    int_h = int(h)  # 转化为整数
                    if int_w <= 0 or int_h <= 0 or x < 0 or y < 0:
                        print("尺寸错误")
                        return frame

                    self.track_window = (x, y, int_w, int_h)

                    # 提取ROI计算直方图
                    roi = frame[y:y + int_h, x:x + int_w]

                    # 额外检查ROI是否为空
                    if roi.size == 0:
                        print(f"空ROI: x={x}, y={y}, w={int_w}, h={int_h}")
                        return frame

                    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                    self.roi_hist = cv2.calcHist([hsv_roi], [0], None, [180], [0, 180])
                    cv2.normalize(self.roi_hist, self.roi_hist, 0, 255, cv2.NORM_MINMAX)

                    # 绘制ROI
                    print("正在识别")
                    box = cv2.boxPoints(((cx, cy), (w, h), angle))
                    cv2.drawContours(frame, [np.int64(box)], 0, (0, 0, 255), 2)
                else:
                    print("识别失败2, roi_params = None")
                    return frame
            else:
                print("识别失败1, result = None")
                return frame
            detect_end_time = time()
            print("deta_detect_time=", detect_end_time - detect_start_time)
        else:  # 跟踪模式
            result = self.camshift_track(hsv_frame)
            if result:
                cx, cy, w, h = result
                # 绘制跟踪框
                print("正在跟踪, cnt=", self.cnt)
                pts = cv2.boxPoints(((cx, cy), (w, h), 0))
                cv2.drawContours(frame, [np.int64(pts)], 0, (0, 255, 0), 2)
            else:
                print("跟踪失败")
                # 转入识别模块
                self.cnt = 0  # 将标志变量置0
                return frame  # 如果跟踪异常，不能增加计数器cnt，需要提前返回frame

        # 更新计数器，return frame要在更新计数器之前。跟踪和识别都正常，则计数
        self.cnt = (self.cnt + 1) % self.circle
        # 只识别
        # self.cnt = 0
        return frame

    def run(self):
        """主运行循环"""
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                print("frame 获取失败")
                break

            processed_frame = self.process_frame(frame)
            cv2.imshow("Tracking", processed_frame)

            if cv2.waitKey(self.fps) & 0xFF == ord("q"):
                print("手动终止代码")
                print(self.roi_center_array)
                break


# 使用示例
if __name__ == "__main__":
    tracker = YellowStripeTracker()
    tracker.run()

