from gpiozero import PWMOutputDevice
from gpiozero.pins.lgpio import LGPIOFactory
from time import sleep
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger()


class ServoSystem:
    def __init__(self):
        """初始化参数"""
        self.frame_width = 640
        self.frame_height = 480
        self.target_x = self.frame_width / 2
        self.target_y = self.frame_height / 2

        # PID控制参数
        self.btm_Kp = 30
        self.btm_Kd = 0.02
        self.btm_Ki = 1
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
        sleep(0.01)  # 等待舵机稳定
        # servo.off()  # 可以减少舵机抖动？

    def _get_servo_angle(self, servo, max_angle):
        """从占空比读取当前角度"""
        duty_cycle_percent = servo.value * 20 if servo.value is not None else 7.5

        # 270度舵机
        if max_angle == 135:
            return (duty_cycle_percent - 2.5) * (270 / 2.0) - 135
        # 180度舵机
        else:
            return (duty_cycle_percent - 2.5) * (180 / 2.0) - 90
servo
    def _update_servo(self, servo, new_angle, min_angle, max_angle):
        self._set_servo_angle(servo, new_angle, min_angle, max_angle)

    def servo_main(self):
        for i in range(-135, 136, 30):
            logger.info(f'角度: {i}')
            self._update_servo(self.btm_servo, i, -135, 135)
            sleep(1)


if __name__ == '__main__':
    servo = ServoSystem()

    servo.servo_main()
    

