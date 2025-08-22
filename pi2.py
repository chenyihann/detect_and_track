import cv2
import numpy as np
from gpiozero import AngularServo
from gpiozero import OutputDevice

fps = 30
frame_width = 680
frame_height = 480
output_path = r"/home/pi/test_video.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))


yellow_low = np.array([20, 90, 90])
yellow_upper = np.array([30, 255, 255])


target_x = frame_width / 2
target_y = frame_height / 2
dead_zone_pixels_x = 10
dead_zone_pixels_y = 10
offset_dead_block_x = dead_zone_pixels_x / (frame_width / 2)
offset_dead_block_y = dead_zone_pixels_y / (frame_height / 2)

btm_Kp = 0.2
btm_Kd = 0.1

maxPW = 2.5 / 1000
minPW = 0.5 / 1000
btm_max_degree = 175
btm_min_degree = 0
initial_btm_deg = 90

btm_GPIO = 17
btm_now_degree = initial_btm_deg
btm_servo = AngularServo(btm_GPIO, min_pulse_width=minPW, max_pulse_width=maxPW, min_angle=btm_min_degree, max_angle=btm_max_degree)

offset_normal_x_array = []
offset_normal_y_array = []


laserGPIO = 21
laser = OutputDevice(laserGPIO)
laser.on()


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

    if btm_now_degree >= btm_max_degree or btm_now_degree <= btm_min_degree:

        return btm_now_degree - btm_delta_degree
    else:
        btm_servo.angle = btm_now_degree

    return btm_now_degree


def servo_main(roi_center, roi_dims):
    global btm_now_degree

    center_x, center_y = roi_center
    roi_length, roi_width = roi_dims
    offset_normal_x, offset_normal_y = CalculateOffset(center_x, center_y)
    btm_delta_degree = BottomServoCon(offset_normal_x)
    if btm_delta_degree > 5:
        btm_now_degree = BottomServoCon(btm_delta_degree)
        btm_servo.angle = btm_now_degree


def HoughDetectLine(frame):
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(hsv_frame, yellow_low, yellow_upper)

    cv2.imshow("Mask", mask)

    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))  # size不能过大，非条纹区域也会被覆盖
    dilate_mask = cv2.dilate(mask, horizontal_kernel, iterations=3)

    cv2.imshow("Dilate Mask", dilate_mask)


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

        return points, theta_dom_rad
    else:
        return None


def get_roi(points, known_theta_axis_rad):

    if points is None or len(points) < 10:
        print("Error: Not enough points provided.")
        return None
    if len(points) < 4:
        print("Error: Not enough points for K-Means (k=4). Need at least 4 points.")
        return None

    points_np = np.array(points, dtype=np.float32)

    theta_normal_rad = known_theta_axis_rad + np.pi / 2.0
    theta_normal_rad = np.arctan2(np.sin(theta_normal_rad), np.cos(theta_normal_rad))

    cos_normal = np.cos(theta_normal_rad)
    sin_normal = np.sin(theta_normal_rad)
    rhos = points_np[:, 0] * cos_normal + points_np[:, 1] * sin_normal

    rhos_for_kmeans = rhos.reshape(-1, 1).astype(np.float32)

    num_clusters = 4
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)  # (type, max_iter, epsilon)
    attempts = 10

    try:
        compactness, labels, centers = cv2.kmeans(rhos_for_kmeans,
                                                  num_clusters,
                                                  None,
                                                  criteria,
                                                  attempts,
                                                  cv2.KMEANS_RANDOM_CENTERS)

    except cv2.error as e:
        print(f"cv2.kmeans error: {e}")
        print("can not carry out cv2.kmeans")
        return None

    if centers is None:
        print("no found centers")
        return None

    rho_centers_estimated = np.sort(centers.flatten())


    if len(rho_centers_estimated) == 2:
        print("only two centers be identified")
        rho_inner1, rho_inner2 = map(np.float32, rho_centers_estimated)
    if len(rho_centers_estimated) == 3:
        rho_inner1 = rho_centers_estimated[0]
        rho_inner2 = rho_centers_estimated[2]

    if len(rho_centers_estimated) == 4:

        diffs = np.abs(rho_centers_estimated[:, np.newaxis] - rho_centers_estimated)
        i, j = np.triu_indices(4, k=1)
        pair_diffs = diffs[i, j]
        pair_indices = list(zip(i, j))
        sorted_indices = np.argsort(pair_diffs)[::-1]
        third_largest_idx = sorted_indices[2]
        rho_idx1, rho_idx2 = pair_indices[third_largest_idx]
        rho_inner1 = rho_centers_estimated[rho_idx1]
        rho_inner2 = rho_centers_estimated[rho_idx2]
        if rho_inner1 > rho_inner2:
            rho_inner1, rho_inner2 = rho_inner2, rho_inner1

    else:

        rho_inner1 = rho_centers_estimated[0]
        rho_inner2 = rho_centers_estimated[3]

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
        roi_width = 1.0

    t_roi_center = (t_min + t_max) / 2.0

    det_M = np.sin(known_theta_axis_rad - theta_normal_rad)
    if abs(abs(det_M) - 1.0) > 1e-6:
        print(f"Warning: Determinant for center calculation is {det_M}, not +/-1.")

    center_x = (1 / det_M) * (rho_roi_center * sin_axis - t_roi_center * sin_normal)
    center_y = (1 / det_M) * (-rho_roi_center * cos_axis + t_roi_center * cos_normal)

    roi_center = (center_x, center_y)
    roi_dims = (roi_width, roi_height)
    roi_angle_deg = np.rad2deg(known_theta_axis_rad)

    return roi_center, roi_dims, roi_angle_deg


def hough_main():

    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
    # every 30 servo move
    cnt = -1
    circle = 30

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("fail to capture video")
            break
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        if HoughDetectLine(frame) is not None:
            points, theta_dom_rad = HoughDetectLine(frame)
            roi_center, roi_dims, roi_angle_deg = get_roi(points, theta_dom_rad)

            box = cv2.boxPoints((roi_center, roi_dims, roi_angle_deg))
            box = np.int64(box)
            cv2.drawContours(frame, [box], 0, (0, 0, 255), 2)

        cv2.imshow("Result", frame)
        out.write(frame)
        cnt = (cnt + 1) % circle
        if cnt == 0:
            servo_main(roi_center, roi_dims)
            cnt = -1

        if cv2.waitKey(fps) & 0xFF == ord("q"):
            cap.release()
            out.release()
            cv2.destroyAllWindows()
            break


if __name__ == "__main__":
    hough_main()
