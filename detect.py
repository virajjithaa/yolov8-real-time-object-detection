from ultralytics import YOLO
import cv2

# Load YOLOv8 model (nano version - fast)
model = YOLO("yolov8n.pt")

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Perform detection
    results = model(frame)

    # Plot bounding boxes
    annotated_frame = results[0].plot()

    # Show frame
    cv2.imshow("YOLO Real-Time Detection", annotated_frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
