import threading
import logging
import queue
import cv2
import numpy as np
from time import sleep, time
import os
import copy
import socket
import json

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger()

"""定义全局变量"""
stop_event = threading.Event()
frame_queue = queue.Queue(maxsize=5)
roi_queue = queue.Queue(maxsize=5)
fail_detect_cnt = 0
fail_detect_num = 15
fail_detect_lock = threading.Lock()

# UDP配置
UDP_IP = "192.168.43.246"  # 树莓派IP地址
UDP_PORT = 5005
udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# PID参数（可调整）
pid_params = {
    "btm_Kp": 30,
    "btm_Kd": 0.02,
    "btm_Ki": 1,
    "top_Kp": 0.1,
    "top_Kd": 0.2,
    "top_Ki": 1
}


def set_thread_priority_and_affinity(thread_name, priority, cpu_set):
    try:
        os.nice(priority)
        os.sched_setaffinity(0, cpu_set)
        logger.info(f"{thread_name} 优先级设置为 {priority}，绑定到核心 {cpu_set}")
    except PermissionError:
        logger.error(f"{thread_name} 无法设置核心亲和性或优先级，需要root权限")
    except Exception as e:
        logger.error(f"{thread_name} 设置优先级或核心亲和性失败：{e}")


class VideoGetFrame:
    def __init__(self, camera_index=1):
        self.fps = 15
        self.frame_width = 640
        self.frame_height = 480

        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)

        if not self.cap.isOpened():
            logger.error("线程1：无法打开摄像头")
            raise RuntimeError("线程1：无法打开摄像头")

    def __del__(self):
        if self.cap.isOpened():
            self.cap.release()

    def get_frame_main(self):
        set_thread_priority_and_affinity("视频读取线程", 0, {3})
        logger.info("视频读取线程已启动")
        try:
            while not stop_event.is_set():
                ret, frame = self.cap.read()
                if not ret:
                    logger.warning("线程1：摄像头读取失败，尝试重新初始化")
                    sleep(0.5)
                    continue

                if frame_queue.full():
                    try:
                        frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                frame_queue.put(frame)

        except Exception as e:
            logger.error(f"视频读取出现错误：{e}")
            stop_event.set()
        finally:
            logger.info("线程1：视频读取线程退出")


class YellowStripeTracker:
    def __init__(self):
        self.fps = 30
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
            logger.error("Error: Not enough points for K-Means (k=4). Need at least 4 points.")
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
            logger.error("can not carry out cv2.kmeans")
            return None

        if centers is None:
            logger.error("no found centers")
            return None

        rho_centers_estimated = np.sort(centers.flatten())
        len_rho_centers_estimated = len(rho_centers_estimated)

        rho_inner1 = 0
        rho_inner2 = 0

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

    def camshift_track(self, hsv_frame):
        if self.track_window is None or self.roi_hist is None:
            logger.warning("跟踪未初始化")
            with fail_detect_lock:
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

        kernel1 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
        kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 2))

        yellow_mask = cv2.inRange(hsv_frame, self.yellow_low, self.yellow_upper)
        dilate_yellow_mask = cv2.dilate(yellow_mask, kernel1, iterations=2)
        dilate_yellow_mask = cv2.GaussianBlur(dilate_yellow_mask, (3, 3), 0)

        black_mask = cv2.inRange(hsv_frame, self.black_low, self.black_upper)
        dilate_black_mask = cv2.dilate(black_mask, kernel2, iterations=3)
        dilate_black_mask = cv2.GaussianBlur(dilate_black_mask, (3, 3), 0)

        mask = cv2.bitwise_and(dilate_yellow_mask, dilate_black_mask)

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
                        detect_end_time = time()
                        deta_detect_time = detect_end_time - detect_start_time
                        logger.info(f"deta_detect_time={deta_detect_time}")

                        with fail_detect_lock:
                            fail_detect_cnt += 1
                            logger.info(f"线程2：fail_detect_cnt增加到 {fail_detect_cnt}")

                        return frame

                    self.track_window = (x, y, int_w, int_h)

                    roi = frame[y:y + int_h, x:x + int_w]

                    if roi.size == 0:
                        logger.error(f"空ROI: x={x}, y={y}, w={int_w}, h={int_h}")
                        logger.error("线程2：识别失败2：ROI为空")

                        with fail_detect_lock:
                            fail_detect_cnt += 1
                            logger.info(f"线程2：fail_detect_cnt增加到 {fail_detect_cnt}")

                        detect_end_time = time()
                        deta_detect_time = detect_end_time - detect_start_time
                        logger.info(f"deta_detect_time={deta_detect_time}")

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
                    detect_end_time = time()
                    deta_detect_time = detect_end_time - detect_start_time

                    with fail_detect_lock:
                        fail_detect_cnt = 0

                    self.cnt = (self.cnt + 1) % self.circle
                    return frame
                else:
                    logger.error("线程2：识别失败3, roi_params = None")
                    detect_end_time = time()
                    deta_detect_time = detect_end_time - detect_start_time

                    with fail_detect_lock:
                        fail_detect_cnt += 1

                    return frame

            else:
                logger.error("识别失败4: result = None")
                detect_end_time = time()
                deta_detect_time = detect_end_time - detect_start_time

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
            else:
                logger.error("跟踪失败")
                self.cnt = 0
                with fail_detect_lock:
                    fail_detect_cnt += 1

                return frame

            track_end_time = time()
            deta_track_time = track_end_time - track_start_time
            logger.info(f"deta_track_time={deta_track_time}")
            return frame

    def run(self):
        logger.info("图像处理线程已启动")
        set_thread_priority_and_affinity("图像处理线程", -10, {0})
        try:
            while not stop_event.is_set():
                frame1 = frame_queue.get(timeout=1.0)
                frame = copy.deepcopy(frame1)
                processed_frame = self.process_frame(frame)

                # 显示处理后的图像
                cv2.imshow('Tracking', processed_frame)
                key = cv2.waitKey(1)
                if key == ord('q'):
                    stop_event.set()
        except queue.Empty:
            logger.warning("等待帧")
            sleep(0.1)
        except Exception as e:
            logger.error(f"图像处理线程错误：{e}")
            stop_event.set()


class ServoController:
    def __init__(self):
        self.frame_width = 640
        self.frame_height = 480
        self.target_x = self.frame_width / 2
        self.target_y = self.frame_height / 2
        self.btm_current_angle = 0
        self.top_current_angle = 0
        self.offset_history = []
        self.max_integral = 10
        self.btm_dead_area = 20 / self.frame_width * 2
        self.top_dead_area = 20 / self.frame_height * 2

    def calculate_offset(self, x, y):
        offset_x = (x - self.target_x) / self.frame_width * 2.0
        offset_y = (y - self.target_y) / self.frame_height * 2.0
        self.offset_history.append((offset_x, offset_y))
        return offset_x, offset_y

    def send_angles(self, btm_angle, top_angle):
        """通过UDP发送角度给树莓派"""
        data = {
            "btm_angle": btm_angle,
            "top_angle": top_angle
        }
        try:
            udp_socket.sendto(json.dumps(data).encode(), (UDP_IP, UDP_PORT))
            logger.info(f"已发送角度: 水平={btm_angle:.1f}°, 垂直={top_angle:.1f}°")
        except Exception as e:
            logger.error(f"发送角度失败: {e}")

    def search(self):
        """搜索模式"""
        if self.btm_current_angle + 30 < 135:
            new_angle = self.btm_current_angle + 30
        else:
            new_angle = self.btm_current_angle - 30
        self.btm_current_angle = new_angle
        self.send_angles(self.btm_current_angle, self.top_current_angle)
        logger.info(f"搜索模式: 水平舵机角度={self.btm_current_angle:.2f}")
        sleep(0.5)

    def servo_main(self):
        set_thread_priority_and_affinity("舵机控制线程", -10, {0})
        logger.info("舵机控制线程已启动")

        try:
            while not stop_event.is_set():
                with fail_detect_lock:
                    if fail_detect_cnt <= 10:
                        try:
                            x, y = roi_queue.get(timeout=1.0)
                            logger.info("线程3：已读取坐标队列里的x，y")
                            offset_x, offset_y = self.calculate_offset(x, y)

                            # 计算积分项
                            btm_integral = sum(off_x for off_x, _ in self.offset_history[-10:])
                            btm_integral = max(min(btm_integral, self.max_integral), -self.max_integral)
                            top_integral = sum(off_y for _, off_y in self.offset_history[-10:])
                            top_integral = max(min(top_integral, self.max_integral), -self.max_integral)

                            # 计算微分项
                            btm_derivative = 0
                            top_derivative = 0
                            if len(self.offset_history) >= 2:
                                btm_derivative = offset_x - self.offset_history[-2][0]
                                top_derivative = offset_y - self.offset_history[-2][1]

                            # 使用全局PID参数
                            global pid_params
                            btm_Kp = pid_params["btm_Kp"]
                            btm_Kd = pid_params["btm_Kd"]
                            btm_Ki = pid_params["btm_Ki"]
                            top_Kp = pid_params["top_Kp"]
                            top_Kd = pid_params["top_Kd"]
                            top_Ki = pid_params["top_Ki"]

                            # PID控制
                            if abs(offset_x) > self.btm_dead_area:
                                btm_control = (btm_Kp * offset_x +
                                               btm_Ki * btm_integral +
                                               btm_Kd * btm_derivative)
                                btm_new_angle = self.btm_current_angle + btm_control
                                self.btm_current_angle = btm_new_angle
                                logger.info(
                                    f"【水平控制】误差: {offset_x:.3f} | PID输出: {btm_control:.2f} | 新角度: {self.btm_current_angle:.1f}°")
                            else:
                                logger.info("水平误差在死区范围之内")

                            if abs(offset_y) > self.top_dead_area:
                                top_control = (top_Kp * offset_y +
                                               top_Ki * top_integral +
                                               top_Kd * top_derivative)
                                top_new_angle = self.top_current_angle + top_control
                                self.top_current_angle = top_new_angle
                                logger.info(
                                    f"【垂直控制】误差: {offset_y:.3f} | PID输出: {top_control:.2f} | 新角度: {self.top_current_angle:.1f}°")
                            else:
                                logger.info("垂直误差在死区范围之内")

                            # 发送角度给树莓派
                            self.send_angles(self.btm_current_angle, self.top_current_angle)

                        except queue.Empty:
                            logger.warning("线程3：等待ROI坐标")
                    else:
                        logger.warning("线程3：未找到目标区域，开始搜索")
                        self.search()
        except Exception as e:
            logger.error(f"线程3：舵机线程错误：{e}")
            stop_event.set()


def main():
    logger.info("主函数：创建对象")
    cap_getter = VideoGetFrame()
    tracker = YellowStripeTracker()
    servo = ServoController()

    t1 = threading.Thread(target=cap_getter.get_frame_main, daemon=True)
    t2 = threading.Thread(target=tracker.run, daemon=True)
    t3 = threading.Thread(target=servo.servo_main, daemon=True)

    try:
        logger.info("启动线程")
        t1.start()
        t2.start()
        t3.start()

        # 主线程只等待退出信号
        while not stop_event.is_set():
            sleep(1)

    except KeyboardInterrupt:
        logger.info("Ctrl+C手动终止")
        stop_event.set()
    finally:
        logger.info("退出线程")
        t1.join(timeout=1.0)
        t2.join(timeout=1.0)
        t3.join(timeout=1.0)
        cv2.destroyAllWindows()
        udp_socket.close()


if __name__ == '__main__':
    main()

