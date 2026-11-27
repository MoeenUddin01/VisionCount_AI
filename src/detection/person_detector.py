"""
Person Detection Module.

Uses Ultralytics YOLO to detect people in images and video frames.
Filters specifically for the COCO 'person' class (class ID 0).
"""

from typing import Any, Dict, List
import numpy as np
from ultralytics import YOLO


class PersonDetector:
    """Detects people in images or video frames using a pretrained YOLO model."""

    # In the COCO dataset, class ID 0 corresponds to 'person'
    PERSON_CLASS_ID: int = 0

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.40,
        device: str = "cpu",
    ) -> None:
        """
        Initialize the YOLO person detector.

        :param model_path: Name or path of the pretrained model weights.
        :param confidence_threshold: Minimum confidence score to accept a detection (0.0 to 1.0).
        :param device: Device to run inference on ('cpu' by default).
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.device = device

        # Load the pretrained model (weights are downloaded automatically if not present locally)
        self.model = YOLO(self.model_path)

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect people in a given video frame.

        :param frame: Input image/frame in BGR format (numpy array).
        :return: A list of detection dictionaries. Each detection has:
                 - 'bbox': [x1, y1, x2, y2] (coordinates in pixels)
                 - 'confidence': float (detection confidence between 0.0 and 1.0)
                 - 'class_id': int (always 0 for person)
        """
        if frame is None or not isinstance(frame, np.ndarray):
            return []

        # Run inference filtering by class 0 ('person') and confidence threshold
        results = self.model.predict(
            source=frame,
            classes=[self.PERSON_CLASS_ID],
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False,
        )

        detections: List[Dict[str, Any]] = []

        if not results:
            return detections

        first_result = results[0]
        if first_result.boxes is None:
            return detections

        # Extract coordinates and confidence scores
        for box in first_result.boxes:
            coords = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
            conf = float(box.conf[0].item())

            detections.append(
                {
                    "bbox": [round(c, 2) for c in coords],
                    "confidence": round(conf, 4),
                    "class_id": self.PERSON_CLASS_ID,
                }
            )

        return detections
