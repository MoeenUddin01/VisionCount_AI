# VisionCount AI — Real-Time People Counting System

## Project Overview

**VisionCount AI** is a beginner-friendly, modular real-time computer vision project developed as an academic assignment. It captures live video from a laptop webcam, detects people in each frame using a lightweight YOLO model, counts how many people are currently visible, and displays the count live on the video stream.

---

## Planned Features

- **Live Webcam Ingestion**: Real-time video frame capture using OpenCV.
- **Pretrained Person Detection**: Fast, CPU-friendly object detection filtered specifically for the `person` class.
- **Live Frame Counting**: Instant count of visible people in each captured video frame.
- **Clean Visual Feedback**: On-screen bounding boxes, confidence labels, and a prominent people counter overlay.
- **Keyboard Controls**: Graceful shutdown when pressing the `Q` key.

---

## Technology Stack

- **Python 3**
- **OpenCV (`opencv-python`)**: Webcam frame capture and visual window display.
- **Ultralytics YOLO**: Pretrained lightweight object detection (`yolo26n.pt`).
- **Pytest**: Unit testing for modular components.

---

## Folder Structure

```text
visioncount-ai/
├── main.py                     # Application entry point
├── README.md                   # Project documentation
├── requirements.txt            # Project dependencies
├── .gitignore                  # Git exclusions for Python & models
├── models/
│   └── README.md               # Notes on model weights
├── src/
│   ├── __init__.py             # Makes src a Python package
│   ├── app.py                  # Coordinates the processing pipeline
│   ├── camera/
│   │   └── __init__.py         # Camera package
│   ├── detection/
│   │   └── __init__.py         # Detection package
│   ├── counting/
│   │   └── __init__.py         # Counting package
│   └── visualization/
│       └── __init__.py         # Visualization package
└── tests/                      # Unit tests
```

---

## Linux / Ubuntu Setup Instructions

### 1. Prerequisites

Ensure Python 3 and the Python virtual environment package are installed on your Ubuntu system:

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip
```

### 2. Create and Activate Virtual Environment

From the project root directory (`VisionCount_AI`), create and activate a virtual environment:

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate
```

### 3. Install Requirements

Install the project dependencies inside the virtual environment:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run Application

Execute the application entry point:

```bash
python main.py
```

### 5. Run Unit Tests

Execute automated tests:

```bash
pytest
```
