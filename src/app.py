"""
Application Coordinator Module.

Coordinates the webcam capture, YOLO person detector, people counter,
and visual display into a real-time people counting pipeline.
"""

import sys
from src.camera import Webcam
from src.counting import PeopleCounter
from src.detection import PersonDetector
from src.visualization import Display


def run_app() -> None:
    """
    Run the main VisionCount AI real-time pipeline.

    Flow:
    1. Initialize the YOLO person detector.
    2. Initialize the people counter.
    3. Initialize the display window.
    4. Open the laptop webcam.
    5. Loop: read frame -> detect people -> count people -> annotate -> display.
    6. Exit cleanly on 'Q' press or when an error occurs.
    """
    print("=" * 50)
    print("VisionCount AI - Starting People Counting System")
    print("=" * 50)

    # 1. Initialize YOLO Person Detector
    print("[1/4] Loading YOLO person detector...")
    try:
        detector = PersonDetector(model_path="yolov8n.pt", confidence_threshold=0.40)
    except Exception as error:
        print(f"Error loading YOLO model: {error}", file=sys.stderr)
        return

    # 2. Initialize Counter and Display
    print("[2/4] Initializing counter and display...")
    counter = PeopleCounter()
    display = Display(window_name="VisionCount AI")

    # 3. Initialize Webcam
    print("[3/4] Opening laptop webcam (camera index 0)...")
    webcam = Webcam(camera_index=0)

    if not webcam.is_opened():
        print(
            "Error: Could not open webcam at index 0. "
            "Please check camera connections and permissions.",
            file=sys.stderr,
        )
        webcam.release()
        display.close()
        return

    print("[4/4] Camera opened successfully! Starting live loop...")
    print("-> Press 'Q' inside the video window to quit.\n")

    # 4. Main Processing Loop
    try:
        while True:
            # Step A: Capture frame from webcam
            success, frame = webcam.read_frame()
            if not success or frame is None:
                print("Warning: Failed to capture frame from webcam. Retrying...")
                continue

            # Step B: Detect people in frame
            detections = detector.detect(frame)

            # Step C: Count detected people
            count = counter.count(detections)

            # Step D: Draw bounding boxes, labels, and count banner
            annotated_frame = display.draw_detections(frame, detections, count)

            # Step E: Display annotated video frame
            display.show_frame(annotated_frame)

            # Step F: Check for user quit signal ('Q')
            if display.should_quit():
                print("\nQuit key ('Q') pressed. Exiting...")
                break

    except KeyboardInterrupt:
        print("\nKeyboard interrupt received. Exiting...")
    except Exception as error:
        print(f"\nUnexpected runtime error: {error}", file=sys.stderr)
    finally:
        # 5. Clean Shutdown: Release camera and destroy windows
        print("Releasing webcam and closing display windows...")
        webcam.release()
        display.close()
        print("Shutdown complete. Goodbye!")
