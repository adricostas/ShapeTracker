import cv2
from detector import ObjectDetector

cap = cv2.VideoCapture("luxonis_task_video.mp4")
detector = ObjectDetector()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    detections = detector.detect(frame)

    for det in detections:
        x, y, w, h = det["bbox"]
        cx, cy = det["centroid"]

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.circle(frame, (cx,cy), 3, (0,0,255), -1)
        label = f'{det["shape"]}'
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)

    cv2.imshow("Detector", frame)
    key = cv2.waitKey(30)
    if key == 27:  
        break


cap.release()
cv2.destroyAllWindows()
