from time import sleep
from gpiozero import AngularServo

# 初始化参数
frame_width = 640
frame_height = 480
target_x = frame_width / 2  # 目标点的位置
target_y = frame_height / 2
dead_zone_pixels_x = 10  # 死区范围
dead_zone_pixels_y = 10
offset_dead_block_x = dead_zone_pixels_x / (frame_width / 2)  # ≈ 0.03125, normalize
offset_dead_block_y = dead_zone_pixels_y / (frame_height / 2)  # ≈ 0.04167
# pd控制参数
btm_Kp = 1
btm_Kd = 0.2
top_Kp = 1
top_Kd = 0.2

btm_GPIO = 23  # 水平舵机的GPIO口
top_GPIO = 18  # 垂直舵机的GPIO口

maxPW = 2.5 / 1000
minPW = 0.5 / 1000
btm_max_degree = 175  # 最大限位角度
btm_min_degree = 0
top_max_degree = 85  # 最大限位角度
top_min_degree = 0
initial_btm_deg = 90  # 舵机初始时位于中间位置
initial_top_deg = 45
btm_now_degree = initial_btm_deg
top_now_degree = initial_top_deg


offset_normal_x_array = []
offset_normal_y_array = []


def CalculateOffset(center_x, center_y):

    offset_x = center_x - target_x
    offset_y = center_y - target_y
    # 归一化到[-1，1]
    offset_normal_x = float(offset_x / frame_width) * 2.0
    offset_normal_y = float(offset_y / frame_height) * 2.0

    offset_normal_x_array.append(offset_normal_x)
    offset_normal_y_array.append(offset_normal_y)

    return offset_normal_x, offset_normal_y


def BottomServoDeg(offset_normal_x):
    """
    使用pd闭环控制
    :param offset_normal_x: 输入偏差坐标
    :return: 旋转角度, float
    """
    global offset_dead_block_x, btm_Kp, btm_Kd

    # 设置最小阈值
    if abs(offset_normal_x) <= offset_dead_block_x:
        btm_delta_degree = 0.0

    else:
        idx_offset_normal_x = len(offset_normal_x_array)
        if idx_offset_normal_x == 1:
            # 初始时，仅有比例项
            btm_delta_degree = btm_Kp * offset_normal_x
        else:
            btm_delta_degree = (btm_Kp * offset_normal_x
                                + btm_Kd * (offset_normal_x - offset_normal_x_array[idx_offset_normal_x-2]))

    return btm_delta_degree


def TopServoDeg(offset_normal_y):
    """
    使用pd闭环控制
    :param offset_normal_y: 输入偏差坐标
    :return: 旋转角度, float
    """
    global offset_dead_block_y, top_Kp, top_Kd

    # 设置最小阈值
    if abs(offset_normal_y) <= offset_dead_block_y:
        top_delta_degree = 0.0

    else:
        idx_offset_normal_y = len(offset_normal_y_array)
        if idx_offset_normal_y == 1:
            # 初始时，仅有比例项
            top_delta_degree = top_Kp * offset_normal_y
        else:
            top_delta_degree = (top_Kp * offset_normal_y
                                + top_Kd * (offset_normal_y - offset_normal_x_array[idx_offset_normal_y-2]))

    return top_delta_degree


def BottomServoCon(btm_delta_degree):

    global btm_now_degree

    btm_servo = AngularServo(btm_GPIO, min_pulse_width=minPW, max_pulse_width=maxPW, min_angle=btm_min_degree, max_angle=btm_max_degree)
    # 更新当前角度
    btm_now_degree += btm_delta_degree
    # 判断是否限位
    if btm_now_degree >= btm_max_degree or btm_now_degree <= btm_min_degree:
        # 如果限位了，舵机保持不动，返回原来的角度
        return btm_now_degree - btm_delta_degree
    else:
        btm_servo.angle = btm_now_degree

    return btm_now_degree


def TopServoCon(top_delta_degree):

    global top_now_degree
    top_servo = AngularServo(top_GPIO, min_pulse_width=minPW, max_pulse_width=maxPW, min_angle=top_min_degree, max_angle=top_max_degree)
    # 更新当前角度
    top_now_degree += top_delta_degree
    # 判断是否限位
    if top_now_degree >= top_max_degree or top_now_degree <= top_min_degree:
        return top_now_degree - top_delta_degree
    else:
        top_servo.angle = top_now_degree

    return top_now_degree


def servo_main(roi_center):
    # 初始化舵机角度
    global btm_now_degree, top_now_degree

    center_x, center_y = roi_center
    offset_normal_x, offset_normal_y = CalculateOffset(center_x, center_y)
    btm_delta_degree = BottomServoCon(offset_normal_x)
    top_delta_degree = TopServoDeg(offset_normal_y)
    btm_now_degree = BottomServoCon(btm_delta_degree)
    top_now_degree = TopServoCon(top_delta_degree)



