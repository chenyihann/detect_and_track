import time
import logging
import socket
import json
from gpiozero import PWMOutputDevice
from gpiozero.pins.lgpio import LGPIOFactory
from gpiozero import OutputDevice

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


class ServoController:
    def __init__(self):
        self.factory = LGPIOFactory()
        self.btm_servo = self._init_servo(12, -135, 135)  # 水平舵机
        self.top_servo = self._init_servo(13, -90, 90)  # 垂直舵机
        self.btm_current_angle = 0
        self.top_current_angle = 0

    def _init_servo(self, pin, min_angle, max_angle):
        servo = PWMOutputDevice(pin, pin_factory=self.factory)
        servo.frequency = 50
        self._set_servo_angle(servo, 0, min_angle, max_angle)
        return servo

    def _set_servo_angle(self, servo, angle, min_angle, max_angle):
        if not min_angle <= angle <= max_angle:
            angle = max(min_angle, min(angle, max_angle))

        if max_angle == 135:
            duty_cycle_percent = 0.5 + (angle + 135) * (2.0 / 270)
        else:
            duty_cycle_percent = 0.5 + (angle + 90) * (2.0 / 180)

        servo.on()
        servo.value = duty_cycle_percent / 20
        time.sleep(0.01)
        # servo.off()

    def update_angles(self, btm_angle_adjust, top_angle_adjust):
        new_btm_angle = self.btm_current_angle + btm_angle_adjust
        new_btm_angle = max(-135, min(135, new_btm_angle))
        self._set_servo_angle(self.btm_servo, new_btm_angle, -135, 135)
        self.btm_current_angle = new_btm_angle

        new_top_angle = self.top_current_angle + top_angle_adjust
        new_top_angle = max(-90, min(90, new_top_angle))
        self._set_servo_angle(self.top_servo, new_top_angle, -90, 90)
        self.top_current_angle = new_top_angle

        logger.info(f"舵机角度已更新 - 水平: {self.btm_current_angle:.1f}°, 垂直: {self.top_current_angle:.1f}°")


class AngleReceiver:
    def __init__(self, host='0.0.0.0', port=65432):
        self.host = host
        self.port = port
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind((self.host, self.port))
        self.socket.listen(1)
        self.connection = None
        self.client_address = None

        self.buffer = b""  # 新增接收缓冲区

    def wait_for_connection(self):
        logger.info(f"等待PC端连接在 {self.host}:{self.port}...")
        self.connection, self.client_address = self.socket.accept()
        logger.info(f"已连接来自 {self.client_address} 的PC")
        return True

    def receive_angles(self):
        try:
            while b"\n" not in self.buffer:
                data = self.connection.recv(1024)
                if not data:
                    logger.warning("连接关闭")
                    return None, None
                self.buffer += data

            # 分割完整消息
            line, self.buffer = self.buffer.split(b"\n", 1)
            angles = json.loads(line.decode('utf-8'))
            return angles['btm_angle'], angles['top_angle']
        except (json.JSONDecodeError, KeyError) as e:
            logger.error(f"数据解析错误: {e}")
            return None, None
        except ConnectionResetError:
            logger.warning("PC端断开连接")
            return None, None
        except Exception as e:
            logger.error(f"接收数据错误: {e}")
            return None, None

    def close(self):
        if self.connection:
            self.connection.close()
        self.socket.close()
        logger.info("Socket连接已关闭")


def main():
    servo = ServoController()
    receiver = AngleReceiver()

    try:
        while True:
            if not receiver.connection:
                receiver.wait_for_connection()

            # 非阻塞检查
            btm_angle, top_angle = receiver.receive_angles()
            if btm_angle is None:
                logger.warning("等待数据...")
                time.sleep(0.1)  # 避免CPU占用
                continue

            # 更新舵机角度
            servo.update_angles(btm_angle, top_angle)

    except KeyboardInterrupt:
        logger.info("程序终止")
    except Exception as e:
        logger.error(f"程序异常: {e}")
    finally:
        receiver.close()
        servo.btm_servo.off()
        servo.top_servo.off()
        logger.info("舵机已关闭")
        laser.off()
        laser.close()


if __name__ == '__main__':
    main()
