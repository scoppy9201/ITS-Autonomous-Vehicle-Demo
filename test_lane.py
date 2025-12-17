import cv2
from lane_detection import process_lane

VIDEO_PATH = "data/road2.mp4"  

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Không mở được video")
    exit()
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = process_lane(frame)

    cv2.imshow("Lane Detection Demo", frame)

    # ESC để thoát
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
