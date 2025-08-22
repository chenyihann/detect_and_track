"""
识别、跟踪、舵机、激光
"""

import cv2
import numpy as np
# from time import sleep
# from gpiozero import AngularServo
# from gpiozero import OutputDevice
# from gpiozero import Device
#
# # Set pigpio pin factory
# Device.pin_factory = PiGPIOFactory()

# 初始化参数
# 摄像头参数
fps = 30
frame_width = 1280
frame_height = 480
output_path = r"C:\Users\huawei\Desktop\version.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

roi_center_array = []  # 设置centers的全局变量，作用域在整个文件
roi_dims_array = []  # 元素float
roi_hist = None  # CamShift 直方图
track_window = None

# 黄色区域识别参数
yellow_low = np.array([20, 90, 90])
yellow_upper = np.array([30, 255, 255])

# # 舵机参数初始化
# target_x = frame_width / 2  # 目标点的位置
# target_y = frame_height / 2
# dead_zone_pixels_x = 10
# dead_zone_pixels_y = 10
# offset_dead_block_x = dead_zone_pixels_x / (frame_width / 2)  # ≈ 0.03125, normalize
# offset_dead_block_y = dead_zone_pixels_y / (frame_height / 2)  # ≈ 0.04167
# # pd控制参数
# btm_Kp = 5
# btm_Kd = 2
# top_Kp = 5
# top_Kd = 2
#
# btm_GPIO = 23  # 水平舵机的GPIO口
# top_GPIO = 18  # 垂直舵机的GPIO口
#
# maxPW = 2.5 / 1000
# minPW = 0.5 / 1000
# btm_max_degree = 175  # 最大限位角度
# btm_min_degree = 0
# top_max_degree = 85  # 最大限位角度
# top_min_degree = 0
# initial_btm_deg = 90  # 舵机初始时位于中间位置
# initial_top_deg = 45
# btm_now_degree = initial_btm_deg
# top_now_degree = initial_top_deg
#
#
# offset_normal_x_array = []  # float
# offset_normal_y_array = []


# btm_servo = AngularServo(btm_GPIO, min_pulse_width=minPW, max_pulse_width=maxPW, min_angle=btm_min_degree, max_angle=btm_max_degree)
# top_servo = AngularServo(top_GPIO, min_pulse_width=minPW, max_pulse_width=maxPW, min_angle=top_min_degree, max_angle=top_max_degree)


# 全程开启激光
# laserGPIO = 21
# laser = OutputDevice(laserGPIO)
# laser.on()


def HoughDetectLine(dilate_mask):

    #  Use canny edges to get the edges of the image mask
    edges = cv2.Canny(dilate_mask, 100, 200, apertureSize=3)  # the para represent the intensity of lines

    # the func of HoughLinesP is more efficient
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180, threshold=20,
        minLineLength=10, maxLineGap=20
    )

    if lines is not None:
        # Compute theta for each line segment
        thetas = []
        for l in lines:
            x1, y1, x2, y2 = l[0]
            theta = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi % 180
            thetas.append(theta)

        # Find dominant theta using histogram
        bins = np.arange(0, 181, 5)
        hist, _ = np.histogram(thetas, bins=bins)
        dominant_bin = np.argmax(hist)
        theta_dom = (bins[dominant_bin] + bins[dominant_bin + 1]) / 2  # 取箱图区间的中间值
        theta_dom_rad = theta_dom * np.pi / 180

        # Select lines close to dominant theta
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


def get_roi(points: np.ndarray, known_theta_axis_rad: float):
    """
    已知直线上的点集，检测4条平行的直线。方法：kmean对rho进行聚类.

    Args:
        points (np.ndarray): Nx2 array of (x, y) coordinates.
        known_theta_axis_rad (float): The known angle (in radians) of the
                                      stripes' length axis with the x-axis.

    Returns:
        tuple: ((center_x, center_y), (length, width), angle_deg_of_length) for cv2.boxPoints,
               or None if detection fails.

    处理识别失败的逻辑
    """
    # 判断是否有足够的数据量，没有则返回None
    if points is None or len(points) < 10:
        print("Error: Not enough points provided.")
        return None
    if len(points) < 4:
        print("Error: Not enough points for K-Means (k=4). Need at least 4 points.")
        return None

    # 转化为kmeans需要的数据形式（因为像素坐标必须是int）
    points_np = np.array(points, dtype=np.float32)

    # 计算垂直于条纹的法线于x轴的夹角
    theta_normal_rad = known_theta_axis_rad + np.pi / 2.0
    theta_normal_rad = np.arctan2(np.sin(theta_normal_rad), np.cos(theta_normal_rad))
    # 标准化映射到-pi和+pi之间，第一个参数是y坐标，第二个参数是x坐标

    # 计算rho
    cos_normal = np.cos(theta_normal_rad)
    sin_normal = np.sin(theta_normal_rad)
    rhos = points_np[:, 0] * cos_normal + points_np[:, 1] * sin_normal  # 不用for循环，快速计算出rho数组，还不用预先初始化变量

    # 二维投影到一维，是一维数据
    rhos_for_kmeans = rhos.reshape(-1, 1).astype(np.float32)

    # 采用kmeans找到4个聚类中心
    num_clusters = 4
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)  # (type, max_iter, epsilon)
    attempts = 10  # kmeans 执行的次数，建议5-20

    try:
        # compactness: Sum of squared distance from each point to its corresponding center.
        # labels: Array of labels (0 to k-1) for each sample.
        # centers: Array of cluster centers.
        compactness, labels, centers = cv2.kmeans(rhos_for_kmeans,
                                                  num_clusters,
                                                  None,  # bestLabels (output) - we don't need to pass one in
                                                  criteria,
                                                  attempts,
                                                  cv2.KMEANS_RANDOM_CENTERS)  # or cv2.KMEANS_PP_CENTERS 更加智能的初始化
        # rho 返回的是聚类后的rhos值
    except cv2.error as e:
        print(f"cv2.kmeans error: {e}")
        print("can not carry out cv2.kmeans")
        return None

    if centers is None:
        print("no found centers")
        return None

    rho_centers_estimated = np.sort(centers.flatten())  # 将（4，1）转化为（0，1）二维数组平展为一维的，升序排列

    # 识别两条内线
    if len(rho_centers_estimated) == 2:
        print("only two centers be identified")
        rho_inner1, rho_inner2 = map(np.float32, rho_centers_estimated)
    if len(rho_centers_estimated) == 3:
        rho_inner1 = rho_centers_estimated[0]
        rho_inner2 = rho_centers_estimated[2]  # 距离直接取两端来判断

    if len(rho_centers_estimated) == 4:
        # 获得内线
        diffs = np.abs(rho_centers_estimated[:, np.newaxis] - rho_centers_estimated)  # 广播，增加一个维度，用矩阵来处理
        i, j = np.triu_indices(4, k=1)  # 获取上三角矩阵，不包含对角线，i和j为矩阵的索引值
        pair_diffs = diffs[i, j]  # 将插值储存在数组中
        pair_indices = list(zip(i, j))  # 储存索引值
        sorted_indices = np.argsort(pair_diffs)[::-1]
        third_largest_idx = sorted_indices[2]  # 找到第三大的差值，为内线
        rho_idx1, rho_idx2 = pair_indices[third_largest_idx]  # 找到对应索引值
        rho_inner1 = rho_centers_estimated[rho_idx1]
        rho_inner2 = rho_centers_estimated[rho_idx2]
        if rho_inner1 > rho_inner2:
            rho_inner1, rho_inner2 = rho_inner2, rho_inner1

    else:
        # 如果聚类数不止四个
        # 图片在成像区域内的不同，选择的两个线不一定是内线，通过计算距离来判断，
        rho_inner1 = rho_centers_estimated[0]
        rho_inner2 = rho_centers_estimated[3]

    # 计算roi区域的参数x，y，w，h
    roi_height = abs(rho_inner2 - rho_inner1)
    if roi_height < 1e-3:
        print("centers are too close")
        roi_height = 5.0

    rho_roi_center = (rho_inner1 + rho_inner2) / 2.0

    cos_axis = np.cos(known_theta_axis_rad)
    sin_axis = np.sin(known_theta_axis_rad)
    projected_t = points_np[:, 0] * cos_axis + points_np[:, 1] * sin_axis

    t_min, t_max = np.min(projected_t), np.max(projected_t)
    roi_width = t_max - t_min
    if roi_width < 1e-3:
        print("roi length is near zero")
        roi_length = 1.0

    t_roi_center = (t_min + t_max) / 2.0

    det_M = np.sin(known_theta_axis_rad - theta_normal_rad)
    if abs(abs(det_M) - 1.0) > 1e-6:
        print(f"Warning: Determinant for center calculation is {det_M}, not +/-1.")

    center_x = (1 / det_M) * (rho_roi_center * sin_axis - t_roi_center * sin_normal)
    center_y = (1 / det_M) * (-rho_roi_center * cos_axis + t_roi_center * cos_normal)

    roi_angle_deg = np.rad2deg(known_theta_axis_rad)

    return center_x, center_y, roi_width, roi_height, roi_angle_deg


# def CalculateOffset(center_x, center_y):
#
#     offset_x = center_x - target_x
#     offset_y = center_y - target_y
#     # 归一化到[-1，1]
#     offset_normal_x = float(offset_x / frame_width) * 2.0
#     offset_normal_y = float(offset_y / frame_height) * 2.0
#
#     offset_normal_x_array.append(offset_normal_x)
#     offset_normal_y_array.append(offset_normal_y)
#
#     return offset_normal_x, offset_normal_y


# def BottomServoDeg(offset_normal_x):
#     """
#     使用pd闭环控制
#     :param offset_normal_x: 输入偏差坐标
#     :return: 旋转角度, float
#     """
#     global offset_dead_block_x, btm_Kp, btm_Kd
#
#     # 设置最小阈值
#     if abs(offset_normal_x) <= offset_dead_block_x:
#         btm_delta_degree = 0.0
#
#     else:
#         idx_offset_normal_x = len(offset_normal_x_array)
#         if idx_offset_normal_x == 1:
#             # 初始时，仅有比例项
#             btm_delta_degree = btm_Kp * offset_normal_x
#         else:
#             btm_delta_degree = (btm_Kp * offset_normal_x
#                                 + btm_Kd * (offset_normal_x - offset_normal_x_array[idx_offset_normal_x-2]))
#
#     return btm_delta_degree


# def TopServoDeg(offset_normal_y):
#     """
#     使用pd闭环控制
#     :param offset_normal_y: 输入偏差坐标
#     :return: 旋转角度, float
#     """
#     global offset_dead_block_y, top_Kp, top_Kd
#
#     # 设置最小阈值
#     if abs(offset_normal_y) <= offset_dead_block_y:
#         top_delta_degree = 0.0
#
#     else:
#         idx_offset_normal_y = len(offset_normal_y_array)
#         if idx_offset_normal_y == 1:
#             # 初始时，仅有比例项
#             top_delta_degree = top_Kp * offset_normal_y
#         else:
#             top_delta_degree = (top_Kp * offset_normal_y
#                                 + top_Kd * (offset_normal_y - offset_normal_y_array[idx_offset_normal_y-2]))
#
#     return top_delta_degree


# def BottomServoCon(btm_delta_degree):
#     global btm_now_degree
#
#     # 更新当前角度
#     btm_now_degree += btm_delta_degree
#     # 判断是否限位
#     if btm_now_degree >= btm_max_degree or btm_now_degree <= btm_min_degree:
#         # 如果限位了，舵机保持不动，返回原来的角度
#         return btm_now_degree - btm_delta_degree
#     else:
#         btm_servo.angle = btm_now_degree
#
#     return btm_now_degree


# def TopServoCon(top_delta_degree):
#     global top_now_degree
#
#     # 更新当前角度
#     top_now_degree += top_delta_degree
#     # 判断是否限位
#     if top_now_degree >= top_max_degree or top_now_degree <= top_min_degree:
#         return top_now_degree - top_delta_degree
#     else:
#         top_servo.angle = top_now_degree
#
#     return top_now_degree
#
#
# def servo_main(center_x, center_y):
#     # 初始化舵机角度
#     global btm_now_degree, top_now_degree
#
#     offset_normal_x, offset_normal_y = CalculateOffset(center_x, center_y)
#     btm_delta_degree = BottomServoDeg(offset_normal_x)
#     top_delta_degree = TopServoDeg(offset_normal_y)
#
#     btm_now_degree = BottomServoCon(btm_delta_degree)
#     top_now_degree = TopServoCon(top_delta_degree)
#

def CamshiftTrack(hsv_frame: np.ndarray, frame: np.ndarray):

    global track_window, roi_hist

    # 这里需要处理报错情况，确保程序能继续运行下去
    if track_window is None or roi_hist is None:
        print("Tracking not initialized. Call detection first.")
        return None

    try:
        # 跟踪
        dst = cv2.calcBackProject([hsv_frame], [0], roi_hist, [0, 180], 1)
        term_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)
        ret, track_window = cv2.CamShift(dst, track_window, term_crit)

        (x, y, w, h) = track_window  # 更新
        roi_width = float(w)  # 直接使用 w
        roi_height = float(h)  # 直接使用 h
        center_x = float(x) + roi_width / 2.0  # 中心点 x 坐标
        center_y = float(y) + roi_height / 2.0  # 中心点 y 坐标
        roi_center_array.append((center_x, center_y))  # 更新
        roi_dims_array.append((roi_width, roi_height))

        return center_x, center_y, roi_width, roi_height
    except Exception as e:
        print(f"Tracking failed: {e}")
        return None


# 识别一次，后面跟踪14帧，周期为15
# 如果当前帧跟踪失败，则继续识别，直到识别到目标为止
def main():

    global roi_hist, track_window  # camshift的全局变量

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
    # 初始化参数
    cnt = 0
    circle = 15

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("fail to capture video")
            break  # 获取下一次识别
        # 跟踪前，frame预处理
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv_frame, yellow_low, yellow_upper)
        cv2.imshow("Mask", mask)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))  # size不能过大，非条纹区域也会被覆盖
        dilate_mask = cv2.dilate(mask, horizontal_kernel, iterations=3)
        cv2.imshow("Dilate Mask", dilate_mask)

        # 识别
        if cnt == 0:
            result = HoughDetectLine(dilate_mask)
            if result is not None:
                points, theta_dom_rad = result
                center_x, center_y, roi_width, roi_height, roi_angle_deg = get_roi(points, theta_dom_rad)
                roi_center = (center_x, center_y)
                roi_dims = (roi_width, roi_height)
                roi_center_array.append(roi_center)  # 以元组的形式存入
                # servo_main(center_x, center_y)  # 舵机控制
                # 初始化跟踪器
                x = int(center_x - roi_width / 2)
                y = int(center_y - roi_height / 2)
                w = int(roi_width)
                h = int(roi_height)
                track_window = (x, y, w, h)
                roi = frame[y:y + h, x:x + w]
                hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                roi_hist = cv2.calcHist([hsv_roi], [0], None, [180], [0, 180])
                cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)

                # 绘制roi矩形
                box = cv2.boxPoints((roi_center, roi_dims, roi_angle_deg))
                box = np.int64(box)  # 将float转为np.int64
                cv2.drawContours(frame, [box], 0, (0, 0, 255), 2)
                # 显示
                cv2.imshow("Result", frame)
                out.write(frame)
                continue  # 获得到当前目标信息后，退出本次循环
            else:
                # 如果当前帧未识别到，则获取下一帧，
                print("HoughDetectLine failed")
                cv2.imshow("Result", frame)
                out.write(frame)
                continue  # 如果当前帧识别失败就跳过该帧，继续识别获取到的下一帧

        else:  # 跟踪
            camshift_result = CamshiftTrack(hsv_frame, frame)
            if camshift_result is not None:
                center_x, center_y, roi_width, roi_height = camshift_result
                # servo_main(center_x, center_y)  # 舵机控制
                cv2.imshow('Result', frame)
                out.write(frame)
            else:
                print("Camshift Track Failed, Detect again")
                cv2.imshow("Result", frame)
                out.write(frame)
                cnt = -1  # 重置，下一帧做跟踪处理

        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

        # 更新计数器，在while里
        cnt = (cnt + 1) % circle

    # 释放资源
    cap.release()
    out.release()
    cv2.destroyAllWindows()

main()