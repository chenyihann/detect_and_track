import RPi.GPIO as GPIO
import time

# 设置 GPIO 模式为 BCM
GPIO.setmode(GPIO.BCM)

# 定义舵机连接的 GPIO 引脚
SERVO_PIN = 18

# 设置 PWM 频率为 50Hz（舵机标准频率，周期为 20ms）
PWM_FREQUENCY = 50

# 脉宽与角度的对应关系
# 0.5ms -> -135°, 1ms -> -67.5°, 1.5ms -> 0°, 2ms -> 67.5°, 2.5ms -> 135°
def angle_to_duty_cycle(angle):
    # 根据脉宽和角度的线性关系计算占空比
    # 脉宽范围：0.5ms 到 2.5ms，对应角度 -135° 到 135°
    # 占空比 = (脉宽 / 周期) * 100，周期 = 20ms (50Hz)
    pulse_width = ((angle + 135) / 270) * (2.5 - 0.5) + 0.5  # 线性插值
    duty_cycle = (pulse_width / 20) * 100
    return duty_cycle

try:
    # 设置 GPIO 引脚为输出
    GPIO.setup(SERVO_PIN, GPIO.OUT)

    # 初始化 PWM，频率为 50Hz
    pwm = GPIO.PWM(SERVO_PIN, PWM_FREQUENCY)
    pwm.start(0)  # 启动 PWM，初始占空比为 0

    print("舵机控制示例：按 Ctrl+C 退出")

    # 示例：循环旋转到不同角度
    while True:
        # 旋转到 -135°
        pwm.ChangeDutyCycle(angle_to_duty_cycle(-135))
        print("旋转到 -135°")
        time.sleep(1)

        # 旋转到 -67.5°
        pwm.ChangeDutyCycle(angle_to_duty_cycle(-67.5))
        print("旋转到 -67.5°")
        time.sleep(1)

        # 旋转到 0°
        pwm.ChangeDutyCycle(angle_to_duty_cycle(0))
        print("旋转到 0°")
        time.sleep(1)

        # 旋转到 67.5°
        pwm.ChangeDutyCycle(angle_to_duty_cycle(67.5))
        print("旋转到 67.5°")
        time.sleep(1)

        # 旋转到 135°
        pwm.ChangeDutyCycle(angle_to_duty_cycle(135))
        print("旋转到 135°")
        time.sleep(1)

except KeyboardInterrupt:
    print("\n程序退出")

finally:
    # 清理资源
    pwm.stop()
    GPIO.cleanup()