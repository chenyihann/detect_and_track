from time import sleep
from gpiozero import AngularServo
from gpiozero.pins.pigpio import PiGPIOFactory
from gpiozero import Device


Device.pin_factory = PiGPIOFactory()

# 添加pigpio实例用于精确控制PWM
pi = pigpio.pi()

frame_width = 640
frame_height = 480
target_x = frame_width / 2
target_y = frame_height / 2
dead_zone_pixels_x = 10
dead_zone_pixels_y = 10
offset_dead_block_x = dead_zone_pixels_x / (frame_width / 2)
offset_dead_block_y = dead_zone_pixels_y / (frame_height / 2)


btm_Kp = 0.5
btm_Kd = 0.1
top_Kp = 10
top_Kd = 5

btm_GPIO = 23
top_GPIO = 18

maxPW = 2.5 / 1000
minPW = 0.5 / 1000
btm_max_degree = 170
btm_min_degree = 5
top_max_degree = 85
top_min_degree = 0
initial_btm_deg = 90

btm_now_degree = initial_btm_deg


offset_normal_x_array = []
offset_normal_y_array = []


btm_servo = AngularServo(
    btm_GPIO,
    min_pulse_width=minPW,
    max_pulse_width=maxPW,
    pin_factory=Device.pin_factory  # 使用相同的工厂
)

btm_servo.angle = initial_btm_deg



def CalculateOffset(center_x, center_y):
    offset_x = center_x - target_x
    offset_y = center_y - target_y
    offset_normal_x = float(offset_x / frame_width) * 2.0
    offset_normal_y = float(offset_y / frame_height) * 2.0
    offset_normal_x_array.append(offset_normal_x)
    offset_normal_y_array.append(offset_normal_y)
    return offset_normal_x, offset_normal_y


def BottomServoDeg(offset_normal_x):
    global offset_dead_block_x, btm_Kp, btm_Kd
    if abs(offset_normal_x) <= offset_dead_block_x:
        btm_delta_degree = 0.0
    else:
        idx_offset_normal_x = len(offset_normal_x_array)
        if idx_offset_normal_x == 1:
            btm_delta_degree = btm_Kp * offset_normal_x
        else:
            btm_delta_degree = (btm_Kp * offset_normal_x
                                + btm_Kd * (offset_normal_x - offset_normal_x_array[idx_offset_normal_x-2]))
    return btm_delta_degree


def BottomServoCon(btm_delta_degree):
    global btm_now_degree
    btm_now_degree += btm_delta_degree
    if btm_now_degree > btm_max_degree:
        btm_now_degree = btm_max_degree
    elif btm_now_degree < btm_min_degree:
        btm_now_degree = btm_min_degree
    btm_servo.angle = btm_now_degree

    return btm_now_degree


def servo_main(roi_center, roi_dims):
    global btm_now_degree, top_now_degree
    center_x, center_y = roi_center
    roi_length, roi_width = roi_dims
    offset_normal_x, offset_normal_y = CalculateOffset(center_x, center_y)
    btm_delta_degree = BottomServoDeg(offset_normal_x)
    if btm_delta_degree > 5:
        btm_now_degree = BottomServoCon(btm_delta_degree)
        pi.set_servo_pulsewidth(btm_GPIO, 0)  # clean up pwm
        sleep(0.02)


if __name__ == "__main__":
    roi_center = (320, 240)
    roi_dims = (100, 100)
    servo_main(roi_center, roi_dims)