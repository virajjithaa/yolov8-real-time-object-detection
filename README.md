# Real-Time Object Detection using YOLOv8

## Project Overview
This project implements a real-time object detection system using the YOLOv8 deep learning algorithm and OpenCV. The system captures video frames from a webcam and detects multiple objects in real time by drawing bounding boxes and labels on detected objects.

## Deep Learning Algorithm
YOLOv8 (You Only Look Once Version 8) – a CNN-based real-time object detection model.

## Technologies Used
- Python
- YOLOv8 (Ultralytics)
- OpenCV
- Deep Learning
- Computer Vision

## Features
- Real-time object detection using webcam
- Detects multiple objects simultaneously
- Displays bounding boxes and confidence scores
- Lightweight YOLOv8 Nano model for faster processing

## System Requirements
- Python 3.8+
- Webcam
- Required libraries:
  - ultralytics
  - opencv-python

Install dependencies:

pip install ultralytics
pip install opencv-python

## Project Structure

project-folder/
│
├── object_detection.py
├── requirements.txt
├── README.md

## Code

```python
from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame)

    annotated_frame = results[0].plot()

    cv2.imshow("YOLO Real-Time Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
