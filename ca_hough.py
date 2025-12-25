import cv2
import numpy as np

"""初始化参数"""

# 摄像头参数
fps = 30
frame_width = 680
frame_height = 480


# 黄色区域识别参数
yellow_low = np.array([20, 90, 90])
yellow_upper = np.array([30, 255, 255])


def HoughDetectLine(frame):
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    mask = cv2.inRange(hsv_frame, yellow_low, yellow_upper)

    cv2.imshow("Mask", mask)

    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))  # size不能过大，非条纹区域也会被覆盖
    dilate_mask = cv2.dilate(mask, horizontal_kernel, iterations=3)

    cv2.imshow("Dilate Mask", dilate_mask)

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

        return points, theta_dom_rad
    else:
        return None


def get_roi(points, known_theta_axis_rad):
    """
    已知直线上的点集，检测4条平行的直线。方法：kmean对rho进行聚类.

    Args:
        points (np.ndarray): Nx2 array of (x, y) coordinates.
        known_theta_axis_rad (float): The known angle (in radians) of the
                                      stripes' length axis with the x-axis.
        image_shape_for_drawing (tuple, optional): (height, width) for visualization.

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

    # 转化为kmean需要的数据形式（因为像素坐标必须是int）
    points_np = np.array(points, dtype=np.float32)

    # 计算垂直于条纹的法线于x轴的夹角
    theta_normal_rad = known_theta_axis_rad + np.pi / 2.0
    theta_normal_rad = np.arctan2(np.sin(theta_normal_rad), np.cos(theta_normal_rad))
    # 标准化映射到-pi和+pi之间，第一个参数是y坐标，第二个参数是x坐标

    # 计算rho
    cos_normal = np.cos(theta_normal_rad)
    sin_normal = np.sin(theta_normal_rad)
    rhos = points_np[:, 0] * cos_normal + points_np[:, 1] * sin_normal  # 不用for循环，快速计算出rho数组，还不用预先初始化变量

    # Reshape rhos for cv2.kmeans: (num_samples, num_features)
    # Here, num_features is 1, as we are clustering 1D rho values.
    # 二维投影到一维，是一维数据
    rhos_for_kmeans = rhos.reshape(-1, 1).astype(np.float32)

    # 采用kmean找到4个聚类中心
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

    # 求解矩阵方程, 这个方法速度慢
    #     T = np.array([[rho_roi_center], [t_roi_center]])
    #     A = np.array([
    #     [np.cos(theta_normal_rad), np.sin(theta_normal_rad)],  # 法线方向方程系数
    #     [np.cos(known_theta_axis_rad), np.sin(known_theta_axis_rad)]   # 条纹方向方程系数
    # ])
    #     R = np.linalg.solve(A, T)
    #     center_x, center_y = R.flatten()  # 将列向量展平

    roi_center = (center_x, center_y)
    roi_dims = (roi_width, roi_height)
    roi_angle_deg = np.rad2deg(known_theta_axis_rad)

    return roi_center, roi_dims, roi_angle_deg


def hough_main():
    # 摄像头参数
    cap = cv2.VideoCapture(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
    # cap.set(cv2.CV_CAP_PROP_FPS, 30)
    # cap.set(cv2.CV_CAP_PROP_BRIGHTNESS, 1)  # 亮度
    # cap.set(cv2.CV_CAP_PROP_CONTRAST, 40)  # 对比度
    # cap.set(cv2.CV_CAP_PROP_SATURATION, 50)  # 饱和度
    # cap.set(cv2.CV_CAP_PROP_HUE, 50)  # 色调
    # cap.set(cv2.CV_CAP_PROP_EXPOSURE, 50)  # 曝光

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("fail to capture video")
            break
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        if HoughDetectLine(frame) is not None:
            points, theta_dom_rad = HoughDetectLine(frame)
            roi_center, roi_dims, roi_angle_deg = get_roi(points, theta_dom_rad)

            # 绘制roi矩形
            box = cv2.boxPoints((roi_center, roi_dims, roi_angle_deg))
            box = np.int64(box)
            cv2.drawContours(frame, [box], 0, (0, 0, 255), 2)


        cv2.imshow("Result", frame)
        # out.write(frame)

        if cv2.waitKey(fps) & 0xFF == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            break


if __name__ == "__main__":
    hough_main()
