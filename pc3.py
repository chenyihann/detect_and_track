import cv2
import numpy as np
import logging
import queue
import threading
import copy
import socket
import json
from time import time, sleep

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger()

"""定义全局变量"""
stop_event = threading.Event()
frame_queue = queue.Queue(maxsize=10)  # 增加队列大小以缓冲更多帧
roi_queue = queue.Queue(maxsize=5)

fail_detect_cnt = 0
fail_detect_num = 15
fail_detect_lock = threading.Lock()


class VideoGetFrame:
    def __init__(self, camera_index=1):
        self.fps = 15
        self.frame_width = 640
        self.frame_height = 480

        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        if not self.cap.isOpened():
            logger.error("无法打开摄像头")
            raise RuntimeError("无法打开摄像头")

    def __del__(self):
        if self.cap.isOpened():
            self.cap.release()

    def get_frame_main(self):
        logger.info("视频读取线程已启动")
        frame_interval = 1.0 / self.fps
        try:
            while not stop_event.is_set():
                start_time = time()
                ret, frame = self.cap.read()
                if not ret:
                    logger.warning("摄像头读取失败，尝试重新初始化")
                    sleep(0.5)
                    continue

                if frame_queue.full():
                    try:
                        frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                frame_queue.put(frame)

                # 控制帧率
                elapsed = time() - start_time
                sleep_time = max(0, frame_interval - elapsed)
                sleep(sleep_time)

        except Exception as e:
            logger.error(f"视频读取出现错误：{e}")
            stop_event.set()
        finally:
            logger.info("视频读取线程退出")


class YellowStripeTracker:
    def __init__(self):
        self.fps = 15  # 与VideoGetFrame同步
        self.frame_width = 640
        self.frame_height = 480

        self.roi_dims_array = []
        self.roi_hist = None
        self.track_window = None
        self.cnt = 0
        self.circle = 30

        self.yellow_low = np.array([20, 90, 90])
        self.yellow_upper = np.array([30, 255, 255])
        self.black_low = np.array([0, 0, 0])
        self.black_upper = np.array([180, 255, 60])

    def __del__(self):
        pass

    def hough_detect_line(self, dilate_mask):
        logger.info("执行霍夫直线检测算法")
        edges = cv2.Canny(dilate_mask, 100, 200, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges, rho=1, theta=np.pi / 180, threshold=20,
            minLineLength=10, maxLineGap=20
        )

        if lines is not None:
            thetas = []
            for l in lines:
                x1, y1, x2, y2 = l[0]
                theta = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi % 180
                thetas.append(theta)

            bins = np.arange(0, 181, 5)
            hist, _ = np.histogram(thetas, bins=bins)
            dominant_bin = np.argmax(hist)
            theta_dom = (bins[dominant_bin] + bins[dominant_bin + 1]) / 2
            theta_dom_rad = theta_dom * np.pi / 180

            selected_lines = []
            for l, theta in zip(lines, thetas):
                angle_diff = min(abs(theta - theta_dom), 180 - abs(theta - theta_dom))
                if angle_diff < 3:
                    selected_lines.append(l[0])

            points = []
            for l in selected_lines:
                x1, y1, x2, y2 = l
                points.append((x1, y1))
                points.append((x2, y2))
            if len(points) < 10:
                return None

            return (points, theta_dom_rad)
        else:
            return None

    def get_roi(self, points, known_theta_axis_rad):
        if points is None or len(points) < 10:
            logger.error("Error: Not enough points provided.")
            return None
        if len(points) < 4:
            logger.error("Error: Not enough points for K-Means (k=4).")
            return None

        points_np = np.array(points, dtype=np.float32)
        theta_normal_rad = known_theta_axis_rad + np.pi / 2.0
        theta_normal_rad = np.arctan2(np.sin(theta_normal_rad), np.cos(theta_normal_rad))

        cos_normal = np.cos(theta_normal_rad)
        sin_normal = np.sin(theta_normal_rad)
        rhos = points_np[:, 0] * cos_normal + points_np[:, 1] * sin_normal
        rhos_for_kmeans = rhos.reshape(-1, 1).astype(np.float32)

        num_clusters = 4
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
        attempts = 10

        try:
            compactness, labels, centers = cv2.kmeans(
                rhos_for_kmeans,
                num_clusters,
                None,
                criteria,
                attempts,
                cv2.KMEANS_RANDOM_CENTERS
            )
        except cv2.error as e:
            logger.error(f"cv2.kmeans error: {e}")
            return None

        if centers is None:
            logger.error("no found centers")
            return None

        rho_centers_estimated = np.sort(centers.flatten())
        len_rho_centers_estimated = len(rho_centers_estimated)

        if len_rho_centers_estimated == 0:
            logger.error("len_rho_centers_estimated is zero")
            return None
        elif len_rho_centers_estimated == 1:
            logger.error("only one centers be identified")
            return None
        elif len_rho_centers_estimated == 2:
            logger.warning("only two centers be identified")
            rho_inner1, rho_inner2 = map(np.float32, rho_centers_estimated)
        elif len_rho_centers_estimated == 3:
            logger.warning("only three centers be identified")
            rho_inner1 = rho_centers_estimated[0]
            rho_inner2 = rho_centers_estimated[2]
        elif len_rho_centers_estimated == 4:
            logger.info("four centers be identified")
            diffs = np.abs(rho_centers_estimated[:, np.newaxis] - rho_centers_estimated)
            i, j = np.triu_indices(4, k=1)
            pair_diffs = diffs[i, j]
            pair_indices = list(zip(i, j))
            sorted_indices = np.argsort(pair_diffs)[::-1]
            third_largest_idx = sorted_indices[2]
            rho_idx1, rho_idx2 = pair_indices[third_largest_idx]
            rho_inner1 = rho_centers_estimated[rho_idx1]
            rho_inner2 = rho_centers_estimated[rho_idx2]
        else:
            logger.warning("more four centers be identified")
            rho_inner1 = rho_centers_estimated[0]
            rho_inner2 = rho_centers_estimated[3]

        if rho_inner1 and rho_inner2:
            roi_height = abs(rho_inner2 - rho_inner1)

            if roi_height < 1e-3:
                logger.warning("centers are too close")
                roi_height = 5.0
            elif roi_height > self.frame_height:
                logger.warning("roi_height is too large")
                roi_height = self.frame_height

            rho_roi_center = (rho_inner1 + rho_inner2) / 2.0

            cos_axis = np.cos(known_theta_axis_rad)
            sin_axis = np.sin(known_theta_axis_rad)
            projected_t = points_np[:, 0] * cos_axis + points_np[:, 1] * sin_axis

            t_min, t_max = np.min(projected_t), np.max(projected_t)
            roi_width = t_max - t_min

            if roi_width < 1e-3:
                logger.warning("roi length is near zero")
                roi_width = 2.0
            elif roi_width > self.frame_width:
                logger.warning("roi_width is too large")
                roi_width = self.frame_width

            t_roi_center = (t_min + t_max) / 2.0

            det_M = np.sin(known_theta_axis_rad - theta_normal_rad)
            if abs(abs(det_M) - 1.0) > 1e-6:
                logger.warning(f"Determinant for center calculation is {det_M}, not +/-1.")
                return None
            else:
                center_x = (1 / det_M) * (rho_roi_center * sin_axis - t_roi_center * sin_normal)
                center_y = (1 / det_M) * (-rho_roi_center * cos_axis + t_roi_center * cos_normal)

                roi_angle_deg = np.rad2deg(known_theta_axis_rad)
                self.roi_dims_array.append((roi_width, roi_height))

                return center_x, center_y, roi_width, roi_height, roi_angle_deg
        else:
            logger.error("rho_inner is zero")
            return None

    def detect_yellow_black_stripes(self, hsv_frame):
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
        if self.track_window is None or self.roi_hist is None:
            logger.warning("跟踪未初始化")
            with fail_detect_lock:
                global fail_detect_cnt
                fail_detect_cnt += 1
            return None

        try:
            logger.info("开始跟踪")
            dst = cv2.calcBackProject([hsv_frame], [0], self.roi_hist, [0, 180], 1)
            term_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 8, 1)
            ret, self.track_window = cv2.CamShift(dst, self.track_window, term_crit)

            x, y, w, h = self.track_window
            center_x = float(x) + w / 2.0
            center_y = float(y) + h / 2.0
            roi_width = float(w)
            roi_height = float(h)

            if roi_queue.full():
                try:
                    roi_queue.get_nowait()
                except queue.Empty:
                    pass

            logger.info("跟踪完成：将目标中心添加进队列")
            roi_queue.put((center_x, center_y))
            self.roi_dims_array.append((roi_width, roi_height))

            return center_x, center_y, roi_width, roi_height
        except Exception as e:
            logger.error(f"track failed: {e}")
            return None

    def process_frame(self, frame):
        global fail_detect_cnt
        logger.info("线程2：处理单帧")
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = self.detect_yellow_black_stripes(hsv_frame)

        if self.cnt == 0:
            detect_start_time = time()
            result = self.hough_detect_line(mask)
            if result:
                points, theta_dom_rad = result
                roi_params = self.get_roi(points, theta_dom_rad)
                if roi_params:
                    cx, cy, w, h, angle = roi_params
                    x = int(cx - w / 2)
                    y = int(cy - h / 2)
                    int_w = int(w)
                    int_h = int(h)

                    if int_w <= 0 or int_h <= 0 or x < 0 or y < 0:
                        logger.error("线程2：识别失败1：尺寸错误")
                        with fail_detect_lock:
                            fail_detect_cnt += 1
                        return frame

                    self.track_window = (x, y, int_w, int_h)
                    roi = frame[y:y + int_h, x:x + int_w]

                    if roi.size == 0:
                        logger.error(f"空ROI: x={x}, y={y}, w={int_w}, h={int_h}")
                        with fail_detect_lock:
                            fail_detect_cnt += 1
                        return frame

                    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                    self.roi_hist = cv2.calcHist([hsv_roi], [0], None, [180], [0, 180])
                    cv2.normalize(self.roi_hist, self.roi_hist, 0, 255, cv2.NORM_MINMAX)

                    logger.info("线程2：识别到目标")
                    box = cv2.boxPoints(((cx, cy), (w, h), angle))
                    cv2.drawContours(frame, [np.int64(box)], 0, (0, 0, 255), 2)

                    if roi_queue.full():
                        try:
                            roi_queue.get_nowait()
                        except queue.Empty:
                            pass

                    logger.info("线程2：识别完成：将目标中心添加进队列")
                    roi_queue.put((cx, cy))

                    with fail_detect_lock:
                        fail_detect_cnt = 0

                    # self.cnt = (self.cnt + 1) % self.circle
                    return frame
                else:
                    logger.error("线程2：识别失败3, roi_params = None")
                    with fail_detect_lock:
                        fail_detect_cnt += 1
                    return frame
            else:
                logger.error("识别失败4: result = None")
                with fail_detect_lock:
                    fail_detect_cnt += 1
                return frame
        else:
            track_start_time = time()
            result = self.camshift_track(hsv_frame)
            if result:
                cx, cy, w, h = result
                logger.info(f"正在跟踪, cnt={self.cnt}")
                pts = cv2.boxPoints(((cx, cy), (w, h), 0))
                cv2.drawContours(frame, [np.int64(pts)], 0, (0, 255, 0), 2)
                self.cnt = (self.cnt + 1) % self.circle
            else:
                logger.error("跟踪失败")
                self.cnt = 0
                with fail_detect_lock:
                    fail_detect_cnt += 1
                return frame
            return frame

    def run(self):
        logger.info("图像处理线程已启动")
        frame_interval = 1.0 / self.fps
        cv2.namedWindow('Tracking', cv2.WINDOW_NORMAL)
        try:
            while not stop_event.is_set():
                start_time = time()
                try:
                    frame1 = frame_queue.get(timeout=0.1)
                    frame = copy.deepcopy(frame1)
                    processed_frame = self.process_frame(frame)
                    cv2.imshow('Tracking', processed_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        stop_event.set()
                except queue.Empty:
                    continue

                elapsed = time() - start_time
                sleep_time = max(0, frame_interval - elapsed)
                sleep(sleep_time)

        except Exception as e:
            logger.error(f"图像处理线程错误：{e}")
            stop_event.set()
        finally:
            cv2.destroyAllWindows()
            logger.info("图像处理线程退出")


class PIDController:
    def __init__(self):
        self.frame_width = 640
        self.frame_height = 480
        self.target_x = self.frame_width / 2
        self.target_y = self.frame_height / 2

        # 优化后的PID参数
        self.btm_Kp = -0.5
        # 底座比例增益
        self.btm_Ki = 0.0  # 底座积分增益，消除稳态误差
        self.btm_Kd = 0.2
        # 底座微分增益，改善动态响应

        self.top_Kp = 0.5  # 顶部比例增益，增加响应能力
        self.top_Ki = 0.01  # 顶部积分增益，消除稳态误差
        self.top_Kd = 0.05  # 顶部微分增益，保持稳定性适当调整

        # 调整死区大小
        self.btm_dead_area = 10 / self.frame_width * 2  # ≈0.0312
        self.top_dead_area = 5 / self.frame_height * 2  # ≈0.0208

        self.max_integral = 10  # 积分限幅
        self.max_angle_adjust = 10  # 角度调整限幅（单位：度）
        self.offset_history = []  # 存储历史偏差
        self.position_history = []  # 存储历史位置用于平滑

        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.connected = False

    def connect_to_raspberry(self, host='192.168.181.146', port=65432):
        try:
            self.socket.connect((host, port))
            self.connected = True
            logger.info(f"成功连接到树莓派 {host}:{port}")
        except Exception as e:
            logger.error(f"连接树莓派失败: {e}")
            self.connected = False

    def send_angles(self, btm_angle, top_angle):
        if not self.connected:
            return False

        try:
            data = json.dumps({
                'btm_angle': btm_angle,
                'top_angle': top_angle,
                'timestamp': time()
            }) + "\n"
            self.socket.sendall(data.encode('utf-8'))
            return True
        except Exception as e:
            logger.error(f"发送失败: {e}")
            self.close_connection()
            self.connected = False
            return False

    def close_connection(self):
        if self.connected:
            self.socket.close()
            self.connected = False

    def calculate_angles(self, x, y):
        # 平滑目标位置：取最近3帧的平均值
        self.position_history.append((x, y))
        if len(self.position_history) > 3:
            self.position_history.pop(0)
        smoothed_x = sum(pos[0] for pos in self.position_history) / len(self.position_history)
        smoothed_y = sum(pos[1] for pos in self.position_history) / len(self.position_history)

        # 计算偏差
        offset_x = (smoothed_x - self.target_x) / self.frame_width * 2.0
        offset_y = (smoothed_y - self.target_y) / self.frame_height * 2.0
        self.offset_history.append((offset_x, offset_y))
        if len(self.offset_history) > 10:
            self.offset_history.pop(0)

        # 积分项
        btm_integral = sum(off_x for off_x, _ in self.offset_history)
        btm_integral = max(min(btm_integral, self.max_integral), -self.max_integral)
        top_integral = sum(off_y for _, off_y in self.offset_history)
        top_integral = max(min(top_integral, self.max_integral), -self.max_integral)

        # 微分项
        btm_derivative = 0
        top_derivative = 0
        if len(self.offset_history) >= 2:
            btm_derivative = offset_x - self.offset_history[-2][0]
            top_derivative = offset_y - self.offset_history[-2][1]

        # PID计算
        btm_angle_adjust = 0
        top_angle_adjust = 0

        if abs(offset_x) > self.btm_dead_area:
            btm_angle_adjust = (self.btm_Kp * offset_x +
                                self.btm_Ki * btm_integral +
                                self.btm_Kd * btm_derivative)
            # 角度限幅
            btm_angle_adjust = max(min(btm_angle_adjust, self.max_angle_adjust), -self.max_angle_adjust)

        if abs(offset_y) > self.top_dead_area:
            top_angle_adjust = (self.top_Kp * offset_y +
                                self.top_Ki * top_integral +
                                self.top_Kd * top_derivative)
            # 角度限幅
            top_angle_adjust = max(min(top_angle_adjust, self.max_angle_adjust), -self.max_angle_adjust)

        return btm_angle_adjust, top_angle_adjust


def main():
    logger.info("主函数：创建对象")
    cap_getter = VideoGetFrame()
    tracker = YellowStripeTracker()
    pid = PIDController()

    pid.connect_to_raspberry(host='192.168.181.146')

    t1 = threading.Thread(target=cap_getter.get_frame_main, daemon=True)
    t2 = threading.Thread(target=tracker.run, daemon=True)

    try:
        logger.info("启动线程")
        t1.start()
        t2.start()

        while not stop_event.is_set():
            try:
                x, y = roi_queue.get_nowait()  # 非阻塞获取
                btm_angle, top_angle = pid.calculate_angles(x, y)

                if not pid.connected:
                    pid.connect_to_raspberry()

                if pid.connected:
                    if not pid.send_angles(btm_angle, top_angle):
                        pid.connect_to_raspberry()

            except queue.Empty:
                logger.warning("等待ROI坐标")
                if not pid.connected:
                    pid.connect_to_raspberry()

    except KeyboardInterrupt:
        logger.info("Ctrl+C手动终止")
        stop_event.set()
    finally:
        logger.info("退出线程")
        pid.close_connection()
        t1.join()
        t2.join()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
