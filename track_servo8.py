import threading
import logging
from gpiozero import OutputDevice
import queue
import cv2
import numpy as np
from time import sleep, time
import os
from gpiozero import PWMOutputDevice
from gpiozero.pins.lgpio import LGPIOFactory
import copy
import socket
import struct
import pickle

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger()

"""激光器"""
laser_GPIO = 21

# 激光器全程打开，先开激光器再运行识别跟踪舵机控制
laser = OutputDevice(laser_GPIO)
laser.on()

"""定义全局变量"""

# 添加事件
stop_event = threading.Event()

frame_queue = queue.Queue(maxsize=5)  # 保留5帧
roi_queue = queue.Queue(maxsize=5)  # 保存最近的5个坐标

fail_detect_cnt = 0
fail_detect_lock = threading.Lock()  # 丢失目标的锁

"""视频传输设置"""
video_stream_socket = None
video_stream_conn = None


def init_video_stream():
    """初始化视频传输socket"""
    global video_stream_socket, video_stream_conn
    video_stream_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    video_stream_socket.bind(('0.0.0.0', 9999))  # 监听所有接口
    video_stream_socket.listen(1)
    logger.info("等待视频接收客户端连接...")
    video_stream_conn, addr = video_stream_socket.accept()
    logger.info(f"视频接收客户端已连接: {addr}")


def send_video_frame(frame):
    """发送视频帧到客户端"""
    global video_stream_conn
    # 发送单帧，需要放到循环里
    try:
        # 使用JPEG压缩减小数据量
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        data = pickle.dumps(buffer)

        # 先发送数据长度（使用Q格式，8字节无符号整数）
        video_stream_conn.sendall(struct.pack("Q", len(data)))
        # 再发送数据本身
        video_stream_conn.sendall(data)
    except (BrokenPipeError, ConnectionResetError):
        logger.error("视频接收客户端断开连接")
        video_stream_conn.close()
        video_stream_conn = None
    except Exception as e:
        logger.error(f"发送视频帧错误: {e}")

    except (BrokenPipeError, ConnectionResetError):
        print("客户端断开连接")


"""设置线程优先级和核心绑定"""


def set_thread_priority_and_affinity(thread_name, priority, cpu_set):
    """
    设置线程优先级和CPU核心亲和性
    thread_name: 线程名称，用于日志
    priority: nice值，负值表示更高优先级
    cpu_set: 绑定到的核心集合（如{0} 表示核心0）
    """
    try:
        os.nice(priority)  # 设置优先级
        os.sched_setaffinity(0, cpu_set)  # 绑定到指定核心
        logger.info(f"{thread_name} 优先级设置为 {priority}，绑定到核心 {cpu_set}")
    except PermissionError:
        logger.error(f"{thread_name} 无法设置核心亲和性或优先级，需要root权限")
    except Exception as e:
        logger.error(f"{thread_name} 设置优先级或核心亲和性失败：{e}")


"""
视频线程：读取视频帧，传递给图像处理。确保传递的是最新捕获的一帧
"""


class VideoGetFrame:
    def __init__(self, camera_index=0):
        # 摄像头参数
        self.fps = 15  # 帧率调整至15，降低树莓派cpu负载
        self.frame_width = 640  # 分辨率可以自行设置
        self.frame_height = 480

        # 初始化摄像头
        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)

        if not self.cap.isOpened():
            logger.error("线程1：无法打开摄像头")
            raise RuntimeError("线程1：无法打开摄像头")

    def __del__(self):
        """清理资源"""
        if self.cap.isOpened():
            self.cap.release()

    def get_frame_main(self):
        # 设置视频线程优先级和核心绑定（默认优先级，绑定到核心3）
        set_thread_priority_and_affinity("视频读取线程", 0, {3})
        logger.info("视频读取线程已启动")
        try:
            while not stop_event.is_set():
                ret, frame = self.cap.read()
                if not ret:
                    logger.warning("线程1：摄像头读取失败，尝试重新初始化")
                    sleep(0.2)
                    continue

                # 放入队列（只保留最新帧）
                if frame_queue.full():
                    try:
                        frame_queue.get_nowait()  # 丢弃旧帧
                    except queue.Empty:
                        pass
                frame_queue.put(frame)

        except cv2.error as e:
            logger.error(f"OpenCV 视频采集错误：{e}")
            stop_event.set()
        except Exception as e:
            logger.error(f"视频采集意外错误：{e}")
            stop_event.set()
        finally:
            logger.info("线程1：视频读取线程退出")


"""
图像处理：识别跟踪
处理后发送到PC端
"""


class YellowStripeTracker:
    def __init__(self):
        # 摄像头参数
        self.fps = 15
        self.frame_width = 640  # 分辨率可以自行设置
        self.frame_height = 480

        # 跟踪状态
        self.roi_dims_array = []  # 历史尺寸
        self.roi_hist = None  # CamShift 直方图
        self.track_window = None  # 跟踪窗口
        self.cnt = 0  # 帧计数器
        self.circle = 30  # 识别跟踪周期1s

        # 颜色阈值
        self.yellow_low = np.array([20, 90, 90])
        self.yellow_upper = np.array([30, 255, 255])
        self.black_low = np.array([0, 0, 0])
        self.black_upper = np.array([180, 255, 60])

    def __del__(self):
        """资源清理"""
        pass

    def hough_detect_line(self, dilate_mask):
        """霍夫变换检测直线"""
        logger.info("执行霍夫直线检测算法")
        # canny边缘检测
        edges = cv2.Canny(dilate_mask, 100, 200, apertureSize=3)  # 调参

        # 使用HoughLinesP效率更高，这里需调参
        lines = cv2.HoughLinesP(
            edges, rho=2, theta=np.pi / 90, threshold=30,
            minLineLength=10, maxLineGap=5
        )

        if lines is not None:
            # 对所有直线计算一个theta值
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
            logger.error("Error: Not enough points provided.")
            return None
        if len(points) < 4:
            logger.error("Error: Not enough points for K-Means (k=4). Need at least 4 points.")
            return None

        # 转化为kmeans需要的数据形式（因为像素坐标必须是int）
        points_np = np.array(points, dtype=np.float32)

        # 计算垂直于条纹的法线于x轴的夹角
        theta_normal_rad = known_theta_axis_rad + np.pi / 2.0
        theta_normal_rad = np.arctan2(np.sin(theta_normal_rad), np.cos(theta_normal_rad))

        # 计算rho
        cos_normal = np.cos(theta_normal_rad)
        sin_normal = np.sin(theta_normal_rad)
        rhos = points_np[:, 0] * cos_normal + points_np[:, 1] * sin_normal

        # 二维投影到一维，是一维数据
        rhos_for_kmeans = rhos.reshape(-1, 1).astype(np.float32)

        # 采用kmeans找到4个聚类中心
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

        # 识别两条内线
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
            # 获得内线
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

        # 计算roi区域的参数x，y，w，h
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
        """CamShift跟踪结合轮廓检测（矩形），轮廓检测需要使用颜色检测，这里需要修改"""
        if self.track_window is None or self.roi_hist is None:
            logger.warning("跟踪未初始化")
            with fail_detect_lock:
                fail_detect_cnt += 1
            return None

        try:
            logger.info("线程2：开始跟踪")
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

            # 在ROI内检测黄黑条纹
            mask = self.detect_yellow_black_stripes(roi)
            if np.count_nonzero(mask) > 0:  # 如果检测到条纹
                # 寻找轮廓并选择最大轮廓
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    max_contour = max(contours, key=cv2.contourArea)
                    cx, cy, cw, ch = cv2.boundingRect(max_contour)
                    # 更新跟踪窗口
                    self.track_window = (x + cx, y + cy, cw, ch)
                    x, y, w, h = self.track_window

            center_x = float(x) + w / 2.0
            center_y = float(y) + h / 2.0
            roi_width = float(w)
            roi_height = float(h)

            if roi_queue.full():
                try:
                    roi_queue.get_nowait()
                    logger.warning("线程2：队列已满，移除最早的 ROI 坐标")
                except queue.Empty:
                    pass

            logger.info("线程2：跟踪完成：将目标中心添加进队列")
            roi_queue.put((center_x, center_y))
            self.roi_dims_array.append((roi_width, roi_height))

            return center_x, center_y, roi_width, roi_height
        except Exception as e:
            logger.error(f"track failed: {e}")
            return None

    def process_frame(self, frame):
        """处理单帧"""
        global fail_detect_cnt
        logger.info("线程2：处理单帧")
        # 预处理
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        mask = self.detect_yellow_black_stripes(hsv_frame)

        # 识别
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

                        return frame

                    self.track_window = (x, y, int_w, int_h)  # 初始化跟踪目标

                    roi = frame[y:y + int_h, x:x + int_w]

                    if roi.size == 0:
                        logger.error(f"空ROI: x={x}, y={y}, w={int_w}, h={int_h}")
                        logger.error("线程2：识别失败2：ROI为空")

                        with fail_detect_lock:
                            fail_detect_cnt += 1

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
                            logger.warning("线程2：队列已满，移除最早的 ROI 坐标")
                        except queue.Empty:
                            pass

                    logger.info("线程2：识别完成：将目标中心添加进队列")
                    roi_queue.put((cx, cy))
                    detect_end_time = time()
                    deta_detect_time = detect_end_time - detect_start_time
                    logger.info(f"deta_detect_time={deta_detect_time}")

                    with fail_detect_lock:
                        # 识别到目标, 将计数器置0, 舵机线程不再运行search()函数
                        fail_detect_cnt = 0
                else:
                    logger.error("线程2：识别失败3, roi_params = None")
                    detect_end_time = time()
                    deta_detect_time = detect_end_time - detect_start_time
                    logger.info(f"deta_detect_time={deta_detect_time}")
                    with fail_detect_lock:
                        fail_detect_cnt += 1

                    return frame

            else:
                logger.error("线程2：识别失败4: result = None")
                detect_end_time = time()
                deta_detect_time = detect_end_time - detect_start_time
                logger.info(f"deta_detect_time={deta_detect_time}")

                with fail_detect_lock:
                    fail_detect_cnt += 1
                return frame

        else:
            track_start_time = time()
            result = self.camshift_track(hsv_frame)
            if result:
                cx, cy, w, h = result
                logger.info(f"线程2：正在跟踪, cnt={self.cnt}")
                pts = cv2.boxPoints(((cx, cy), (w, h), 0))
                cv2.drawContours(frame, [np.int64(pts)], 0, (0, 255, 0), 2)
            else:
                logger.error("线程2：跟踪失败")
                self.cnt = 0  # 转到识别模块
                with fail_detect_lock:
                    fail_detect_cnt += 1
                return frame

            track_end_time = time()
            deta_track_time = track_end_time - track_start_time
            logger.info(f"deta_track_time={deta_track_time}")

        self.cnt = (self.cnt + 1) % self.circle
        return frame

    def run(self):
        """主循环"""
        logger.info("线程2：图像处理线程已启动")
        set_thread_priority_and_affinity("图像处理线程", -10, {0})
        try:
            while not stop_event.is_set():
                frame1 = frame_queue.get(timeout=1.0)
                frame = copy.deepcopy(frame1)
                processed_frame = self.process_frame(frame)
                # 发送视频帧到电脑
                send_video_frame(processed_frame)
        except queue.Empty:
            logger.warning("等待帧")
            sleep(0.1)
        except Exception as e:
            logger.error(f"线程2：图像处理线程错误：{e}")
            stop_event.set()


"""
舵机控制
"""


class ServoSystem:
    def __init__(self):
        """初始化参数"""
        self.frame_width = 640
        self.frame_height = 480
        self.target_x = self.frame_width / 2
        self.target_y = self.frame_height / 2

        # PID控制参数
        self.btm_Kp = 0.02
        self.btm_Kd = 1
        self.btm_Ki = 0.1
        self.top_Kp = 0.1
        self.top_Kd = 0.2
        self.top_Ki = 1

        # 初始化舵机
        self.factory = LGPIOFactory()
        self.btm_servo = self._init_servo(12, -135, 135)
        self.top_servo = self._init_servo(13, -90, 90)
        self.offset_history = []

        self.btm_current_angle = 0
        self.top_current_angle = 0

        self.btm_dead_area = 20 / self.frame_width * 2
        self.top_dead_area = 20 / self.frame_height * 2

        # 积分项限制
        self.max_integral = 10  # 防止积分累积过大

    def __del__(self):
        self.btm_servo.off()
        self.top_servo.off()
        self.factory.close()

    def _init_servo(self, pin, min_angle, max_angle):
        servo = PWMOutputDevice(pin, pin_factory=self.factory)
        servo.frequency = 50
        initial_angle = 0
        self._set_servo_angle(servo, initial_angle, min_angle, max_angle)
        return servo

    def _set_servo_angle(self, servo, angle, min_angle, max_angle):
        if not min_angle <= angle <= max_angle:
            logger.warning(f"角度 {angle}° 超出范围 [{min_angle}°, {max_angle}°]")
            angle = max(min_angle, min(angle, max_angle))

        if max_angle == 135:
            # 角度转占空比: 0.5ms(-135°) ~ 2.5ms(135°)
            duty_cycle_percent = 0.5 + (angle + 135) * (2.0 / 270)  # 2.0ms对应270°范围
            # 180度舵机(-90°~90°)

        else:
            # 角度转占空比: 0.5ms(-90°) ~ 2.5ms(90°)
            duty_cycle_percent = 0.5 + (angle + 90) * (2.0 / 180)  # 2.0ms对应180°范围

        servo.on()
        servo.value = duty_cycle_percent / 20
        sleep(0.5)
        servo.off()
        sleep(0.1)

    def _get_servo_angle(self, servo, max_angle):
        """从占空比读取当前角度"""
        duty_cycle_percent = servo.value * 20 if servo.value is not None else 7.5

        # 270度舵机
        if max_angle == 135:
            return (duty_cycle_percent - 2.5) * (270 / 2.0) - 135
        # 180度舵机
        else:
            return (duty_cycle_percent - 2.5) * (180 / 2.0) - 90

    def _update_servo(self, servo, new_angle, min_angle, max_angle):
        self._set_servo_angle(servo, new_angle, min_angle, max_angle)

    def calculate_offset(self, x, y):

        offset_x = (x - self.target_x) / self.frame_width * 2.0
        offset_y = (y - self.target_y) / self.frame_height * 2.0
        self.offset_history.append((offset_x, offset_y))

        return offset_x, offset_y

    def search(self):

        if self.btm_current_angle + 30 < 135:
            new_angle = self.btm_current_angle + 30
        else:
            new_angle = self.btm_current_angle - 30
        self._update_servo(self.btm_servo, new_angle, -135, 135)
        logger.info(f"水平舵机当前角度={self.btm_current_angle:.2f}")
        self.btm_current_angle = new_angle  # 更新当前角度

        sleep(0.5)  # 停留0.5s识别

    def servo_main(self):
        global fail_detect_cnt, stop_event, fail_detect_lock, roi_queue
        set_thread_priority_and_affinity("舵机控制线程", -10, {0})
        with fail_detect_lock:
            logger.info(f'fail_detect_cnt={fail_detect_cnt}')  # 格式化
        try:
            while not stop_event.is_set():
                with fail_detect_lock:
                    if fail_detect_cnt <= 10:
                        try:
                            x, y = roi_queue.get(timeout=1.0)
                            logger.info("已读取坐标队列里的x，y")
                            offset_x, offset_y = self.calculate_offset(x, y)

                            # 获取当前角度（调试用）
                            current_btm_angle = self._get_servo_angle(self.btm_servo, 135)
                            current_top_angle = self._get_servo_angle(self.top_servo, 90)
                            logger.debug(f"【当前角度】水平: {current_btm_angle:.1f}° | 垂直: {current_top_angle:.1f}°")

                            logger.info("pid舵机控制")

                            # 计算积分项
                            btm_integral = sum(off_x for off_x, _ in self.offset_history[-10:])  # 最近10次误差
                            btm_integral = max(min(btm_integral, self.max_integral), -self.max_integral)
                            top_integral = sum(off_y for _, off_y in self.offset_history[-10:])  # 最近10次误差
                            top_integral = max(min(top_integral, self.max_integral), -self.max_integral)

                            # 计算微分项
                            btm_derivative = 0
                            top_derivative = 0

                            if len(self.offset_history) >= 2:
                                btm_derivative = offset_x - self.offset_history[-2][0]
                                top_derivative = offset_y - self.offset_history[-2][1]

                            # PID控制
                            if abs(offset_x) > self.btm_dead_area:
                                btm_control = (self.btm_Kp * offset_x +
                                               self.btm_Ki * btm_integral +
                                               self.btm_Kd * btm_derivative)
                                btm_new_angle = self.btm_current_angle + btm_control
                                self.btm_current_angle = btm_new_angle  # 更新当前角度
                                logger.info(
                                    f"【水平控制】误差: {offset_x:.3f} | PID输出: {btm_control:.2f} | 新角度: {self.btm_current_angle:.1f}°")
                                self._update_servo(self.btm_servo, btm_new_angle, -135, 135)
                            else:
                                logger.info("水平误差在死区范围之内")
                            if abs(offset_y) > self.top_dead_area:
                                top_control = (self.top_Kp * offset_y +
                                               self.top_Ki * top_integral +
                                               self.top_Kd * top_derivative)
                                top_new_angle = self.top_current_angle + top_control
                                self.top_current_angle = top_new_angle
                                logger.info(
                                    f"【垂直控制】误差: {offset_y:.3f} | PID输出: {top_control:.2f} | 新角度: {self.top_current_angle:.1f}°")
                                self._update_servo(self.top_servo, top_new_angle, -90, 90)
                            else:
                                logger.info("垂直误差在死区范围之内")

                        except queue.Empty:
                            logger.warning("等待ROI坐标")
                    else:
                        logger.warning("未找到目标区域，开始搜索。当前角度: ")
                        logger.info(f"当前角度：水平={self.btm_current_angle:.1f}° 垂直={self.top_current_angle:.1f}°")
                        self.search()
        except Exception as e:
            logger.error(f"线程3：舵机线程错误：{e}")
            stop_event.set()


def main():
    """线程主函数"""

    # 初始化视频传输
    try:
        init_video_stream()
    except Exception as e:
        logger.error(f"初始化视频传输失败: {e}")
        return

    cap_getter = VideoGetFrame()
    tracker = YellowStripeTracker()
    servo = ServoSystem()

    t1 = threading.Thread(target=cap_getter.get_frame_main, daemon=True)
    t2 = threading.Thread(target=tracker.run, daemon=True)
    t3 = threading.Thread(target=servo.servo_main, daemon=True)

    try:
        logger.info("启动线程")
        t1.start()
        t2.start()
        t3.start()
        while not stop_event.is_set():
            sleep(1)
    except KeyboardInterrupt:
        logger.info("Ctrl+C手动终止")
        stop_event.set()
    finally:
        logger.info("退出线程")
        t1.join()
        t2.join()
        t3.join()
        laser.off()
        laser.close()
        if video_stream_conn:
            video_stream_conn.close()
        if video_stream_socket:
            video_stream_socket.close()


if __name__ == '__main__':
    main()
