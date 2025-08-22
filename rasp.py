import socket
import json
from gpiozero import PWMOutputDevice
from gpiozero.pins.lgpio import LGPIOFactory
import time
import logging

# UDP配置
UDP_IP = "0.0.0.0"  # 监听所有接口
UDP_PORT = 5005

# 初始化舵机
factory = LGPIOFactory()
btm_servo = PWMOutputDevice(12, pin_factory=factory, frequency=50)
top_servo = PWMOutputDevice(13, pin_factory=factory, frequency=50)


# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger()

def set_servo_angle(servo, angle, min_angle, max_angle):
    """设置舵机角度"""
    if not min_angle <= angle <= max_angle:
        logger.info(f"角度 {angle}° 超出范围 [{min_angle}°, {max_angle}°]")
        angle = max(min_angle, min(angle, max_angle))

    if max_angle == 135:  # 270度舵机
        duty_cycle_percent = 0.5 + (angle + 135) * (2.0 / 270)
    else:  # 180度舵机
        duty_cycle_percent = 0.5 + (angle + 90) * (2.0 / 180)

    servo.value = duty_cycle_percent / 20
    time.sleep(0.1)  # 等待舵机运动


def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_IP, UDP_PORT))
    logger.info(f"监听UDP端口: {UDP_PORT}")

    try:
        while True:
            data, addr = sock.recvfrom(1024)
            try:
                angles = json.loads(data.decode())
                btm_angle = angles["btm_angle"]
                top_angle = angles["top_angle"]

                print(f"接收角度: 水平={btm_angle}°, 垂直={top_angle}°")

                # 控制舵机
                set_servo_angle(btm_servo, btm_angle, -135, 135)
                set_servo_angle(top_servo, top_angle, -90, 90)

            except Exception as e:
                print(f"数据处理错误: {e}")
    except KeyboardInterrupt:
        print("程序终止")
    finally:
        btm_servo.close()
        top_servo.close()
        sock.close()


if __name__ == '__main__':
    main()
