import cv2

frame_width = 1280
frame_hight = 480
fps = 30

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_hight)
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("e")
        break
    cv2.imshow("frame", frame)
    if cv2.waitKey(fps) & 0xFF == ord("q"):
        cap.release()
        cv2.destroyAllWindows()
        break
