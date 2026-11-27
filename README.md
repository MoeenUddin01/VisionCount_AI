# VisionCount AI — Real-Time People Counting System

## Project Overview

**VisionCount AI** is a beginner-friendly, modular real-time computer vision project developed for an academic assignment. It captures live video from your laptop's webcam, uses a lightweight pretrained YOLO model to detect people in the room, counts how many people are visible in each frame, and displays the count live with bounding boxes on screen.

---

## Features

- **Live Webcam Ingestion**: Streams frames directly from the webcam using OpenCV.
- **Pretrained Person Detection**: Leverages the official Ultralytics YOLOv8 nano model (`yolov8n.pt`) running on CPU, filtering exclusively for the `person` class (COCO class ID 0).
- **Current Frame Counting**: Counts the people visible in each frame without complex tracking or cumulative counters.
- **Visual Feedback**:
  - Crisp bounding box around every detected person.
  - Class name (`Person`) and confidence percentage label.
  - Top banner displaying the project title `VisionCount AI` and live `People Detected: X` count.
- **Keyboard Controls**: Safe and graceful shutdown by pressing the `Q` key.
- **Modular Architecture**: Clean separation between camera capture, detection, counting, visualization, and application orchestration.

---

## Technology Stack

- **Python 3** (3.10+)
- **OpenCV (`opencv-python`)**: Webcam frame capture and visual window rendering.
- **Ultralytics YOLO (`ultralytics`)**: Pretrained `yolov8n.pt` person detector on CPU.
- **Pytest (`pytest`)**: Unit testing suite.

---

## Folder Structure

```text
visioncount-ai/
├── main.py                     # Entry point (python main.py)
├── README.md                   # Project documentation
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git exclusions for Python & model weights
├── models/
│   └── README.md               # Guide on model weights
├── src/
│   ├── __init__.py             # Makes src a Python package
│   ├── app.py                  # Coordinates the processing pipeline
│   ├── camera/
│   │   ├── __init__.py
│   │   └── webcam.py           # Webcam frame capture and release
│   ├── detection/
│   │   ├── __init__.py
│   │   └── person_detector.py  # YOLO person detection logic
│   ├── counting/
│   │   ├── __init__.py
│   │   └── people_counter.py   # Frame-based people counting logic
│   └── visualization/
│       ├── __init__.py
│       └── display.py          # Bounding box & text overlay rendering
└── tests/
    └── test_people_counter.py  # Unit tests for the people counter
```

---

## Module Breakdown

1. **`main.py`**:
   The entry point of the project. Simply calls `run_app()` from `src/app.py`.
2. **`src/app.py`**:
   The orchestrator. Initializes the camera, detector, counter, and display modules, then executes the main frame-by-frame loop with error handling and guaranteed resource cleanup.
3. **`src/camera/webcam.py`**:
   Encapsulates OpenCV's `VideoCapture`. Handles opening index `0`, reading frames, verifying availability, and releasing camera hardware cleanly.
4. **`src/detection/person_detector.py`**:
   Loads `yolov8n.pt`, restricts inference to class 0 (`person`) at confidence threshold `0.40`, and returns bounding boxes with confidence scores.
5. **`src/counting/people_counter.py`**:
   Calculates the number of detected people in the active frame (`len(detections)`).
6. **`src/visualization/display.py`**:
   Draws green bounding boxes, confidence tags, the header banner, live count, and manages the OpenCV window.

---

## Installation & Setup (Linux / Ubuntu)

### 1. Prerequisites

Ensure Python 3 and the venv tool are available:

```bash
sudo apt update
sudo apt install python3 python3-venv python3-pip
```

### 2. Create and Activate Virtual Environment

From the project root:

```bash
# Create virtual environment named venv
python3 -m venv venv

# Activate the virtual environment
source venv/bin/activate
```

*(Alternatively, if using `uv`: `uv venv && source .venv/bin/activate`)*

### 3. Install Dependencies

Install the required packages from `requirements.txt`:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Running the Application

Make sure your virtual environment is activated and execute:

```bash
python main.py
```

*(Or with `uv`: `uv run python main.py`)*

### Keyboard Controls

- **`Q`**: Press the `Q` key while focused on the video window to cleanly exit the program and release the camera.

---

## Running Unit Tests

Run the test suite using `pytest`:

```bash
pytest
```

*(Or with `uv`: `uv run pytest`)*

All unit tests are fully isolated and do not require a camera or internet connection.

---

## How People Counting Works

1. The webcam captures a single video frame.
2. The frame is fed into the YOLO person detector (`PersonDetector.detect()`).
3. Detections are filtered for COCO class 0 (`person`) with confidence $\ge 0.40$.
4. The counter counts how many detections were produced for that specific frame:
   $$\text{count} = \text{len}(\text{detections})$$
5. The visualization module draws bounding boxes around all detected persons and displays `People Detected: X` on the screen.
6. The process repeats on the next frame.

> **Note**: This is a **frame-based counter**, not an accumulated visitor or entry/exit tracker. The count represents how many people are currently visible in front of the camera right now.

---

## Known Limitations

1. **Occlusion & Cluttered Scenes**: If a person is partially hidden behind furniture or another person, detection confidence may drop below the 40% threshold.
2. **Camera Angle & Lighting**: Very dim or heavily backlit environments can impact detection accuracy.
3. **No Identity Tracking**: Since tracking algorithms (like DeepSORT/ByteTrack) are intentionally omitted for beginner simplicity, two people momentarily crossing paths are treated purely as two separate bounding boxes in each frame.
4. **Single Camera**: Designed for one local webcam device (default index `0`).
