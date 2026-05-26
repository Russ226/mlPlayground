import cv2

url = "http://192.168.1.111:81/stream"

cap = cv2.VideoCapture(url)
if not cap.isOpened():
    print("Cannot open ESP32 stream.")
    raise SystemExit

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Failed to receive frame.")
        break
    
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    cv2.imshow("ESP32-CAM Stream", hsv_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()