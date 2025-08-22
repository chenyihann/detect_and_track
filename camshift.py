import cv2
import numpy as np
from ca_hough import roi_center, roi_dims, roi_angle_deg

# 初始化参数
# 不考虑目标矩形框的角度，先按不旋转后的进行跟踪，最后输出跟踪roi时，
# 再加上角度，假设在跟踪过程中角度不变
x = int(roi_center[0] - roi_dims[0] / 2)  # 得到的说上一帧的目标参数，camshift要用此处理下一面几帧
y = int(roi_center[1] - roi_dims[1] / 2)
w = roi_dims[0]
h = roi_dims[1]
track_window = (x, y, w, h)

# 黄色区域识别参数,用于跟踪的掩膜参数
yellow_low = np.array([20, 90, 90])
yellow_upper = np.array([30, 255, 255])

cap = cv2.VideoCapture(0)

# take first frame of the video,需要将frame作为传递的参数
ret, frame = cap.read()


# set up the ROI for tracking
roi = frame[y:y + h, x:x + w]
hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
mask = cv2.inRange(hsv_roi, yellow_low, yellow_upper)
horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))  # size不能过大，非条纹区域也会被覆盖
mask = cv2.dilate(mask, horizontal_kernel, interations=2)
roi_hist = cv2.calcHist([hsv_roi], [0], mask, [180], [0, 180])
cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)

# Setup the termination criteria, either 10 iteration or move by at least 1 pt
term_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)

# 下面几帧的识别
while True:
    ret, frame = cap.read()

    if ret is not None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        dst = cv2.calcBackProject([hsv], [0], roi_hist, [0, 180], 1)

        # apply camshift to get the new location
        ret, track_window = cv2.CamShift(dst, track_window, term_crit)

        # Draw it on image
        pts = cv2.boxPoints(ret)
        pts = np.int64(pts)
        img2 = cv2.polylines(frame, [pts], True, 255, 2)
        cv2.imshow('img2', img2)

        if cv2.waitKey(30) & 0xff == ord('q'):
            break
    else:
        break

