# 🧠 Real-Time Object Detection using YOLOv4 & OpenCV

## 📌 Project Overview

This project implements **real-time object detection** using the YOLOv4 model with OpenCV’s DNN module. It captures live video from a webcam and detects objects such as people, cars, phones, etc., displaying bounding boxes and confidence scores.

---

## 🚀 Features

* 🎥 Real-time webcam object detection
* 🧠 YOLOv4 deep learning model
* 📦 Supports 80 COCO dataset classes
* 🟩 Bounding boxes with labels & confidence
* ⚡ Efficient detection using OpenCV DNN

---

## 🛠️ Technologies Used

* Python 3.12
* OpenCV (`cv2`)
* NumPy
* YOLOv4 (Darknet model)

---

## 📂 Project Structure

```
object_detector/
│── yolo_detector.py
│── yolov4.weights
│── yolov4.cfg
│── coco.names
```

---
## 📥 Download Weights

Download YOLOv4 weights from:
https://pjreddie.com/media/files/yolov4.weights

## ⚙️ Installation

### 1. Clone or Download Project

```
git clone <your-repo-link>
cd object_detector
```

### 2. Install Dependencies

```
pip install opencv-python numpy
```

---

## ▶️ How to Run

### Run using Python:

```
python yolo_detector.py
```

OR (if Python path issue):

```
& "C:/Program Files/Python312/python.exe" yolo_detector.py
```

---

## 🧪 How It Works

1. Loads YOLOv4 model (`.weights` + `.cfg`)
2. Reads class labels from `coco.names`
3. Captures webcam frames
4. Converts frame into blob
5. Runs forward pass through network
6. Applies Non-Max Suppression (NMS)
7. Draws bounding boxes on detected objects

---

## 🎯 Output

* Live video feed with detected objects
* Console prints detected object names with confidence

---

## ⚠️ Notes

* Press **'q'** to exit
* Ensure webcam access is enabled
* YOLOv4 is heavy → may lag on low-end systems

---

## ⚡ Improvements (Future Work)

* Use YOLOv4-tiny for faster performance
* Add object tracking
* Save detection logs
* Build GUI / Web interface
* Add alert system (sound/notification)

---

## 🙌 Acknowledgements

* YOLO (You Only Look Once)
* OpenCV Library
* COCO Dataset

---

## 📜 License

This project is for educational purposes.
