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
        return False
    except Exception as e:
        logger.error(f"发送视频帧错误: {e}")
        return False
    return True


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

                # 发送视频帧到电脑
                if video_stream_conn:
                    if not send_video_frame(frame):
                        break

        except Exception as e:
            logger.error(f"视频读取出现错误：{e}")
            stop_event.set()
        finally:
            logger.info("线程1：视频读取线程退出")


# ... (保留原有的 YellowStripeTracker 和 ServoSystem 类代码不变) ...

def main():
    """线程主函数"""
    logger.info("主函数：创建对象")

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