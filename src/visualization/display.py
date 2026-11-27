"""
Visualization Module.

Responsible for drawing bounding boxes, labels, confidence scores,
header information, and the people count on video frames, as well as
displaying the video window via OpenCV.
"""

from typing import Any, Dict, List
import cv2
import numpy as np


class Display:
    """Handles rendering detections and display window management."""

    def __init__(self, window_name: str = "VisionCount AI") -> None:
        """
        Initialize the display module.

        :param window_name: Title of the OpenCV display window.
        """
        self.window_name = window_name

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        people_count: int,
    ) -> np.ndarray:
        """
        Draw bounding boxes, labels, and count overlay on a copy of the frame.

        :param frame: Original video frame (numpy array).
        :param detections: List of detection dicts (bbox, confidence, class_id).
        :param people_count: Total number of people detected in this frame.
        :return: Annotated frame.
        """
        output_frame = frame.copy()

        # 1. Draw bounding boxes and confidence labels for each detected person
        for det in detections:
            bbox = det.get("bbox", [])
            if len(bbox) == 4:
                x1, y1, x2, y2 = map(int, bbox)
                confidence = det.get("confidence", 0.0)

                # Draw green bounding box around person
                cv2.rectangle(
                    output_frame,
                    (x1, y1),
                    (x2, y2),
                    color=(0, 255, 0),
                    thickness=2,
                )

                # Format label with confidence percentage
                label = f"Person: {int(confidence * 100)}%"
                (text_w, text_h), baseline = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.6,
                    thickness=2,
                )

                # Draw label background rectangle for better readability
                label_y1 = max(y1 - text_h - baseline - 5, 0)
                label_y2 = label_y1 + text_h + baseline + 5
                cv2.rectangle(
                    output_frame,
                    (x1, label_y1),
                    (x1 + text_w + 6, label_y2),
                    color=(0, 255, 0),
                    thickness=-1,
                )

                # Draw label text in black over green background
                cv2.putText(
                    output_frame,
                    label,
                    (x1 + 3, label_y2 - baseline - 2),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.6,
                    color=(0, 0, 0),
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )

        # 2. Draw top banner for Project Title & People Count
        # Add a dark semi-transparent banner across the top for clean readability
        banner_height = 55
        frame_width = output_frame.shape[1]
        cv2.rectangle(
            output_frame,
            (0, 0),
            (frame_width, banner_height),
            color=(30, 30, 30),
            thickness=-1,
        )

        # Title on top left
        cv2.putText(
            output_frame,
            "VisionCount AI",
            (15, 36),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.8,
            color=(255, 255, 255),
            thickness=2,
            lineType=cv2.LINE_AA,
        )

        # People count text in bright yellow/cyan on top right
        count_text = f"People Detected: {people_count}"
        (count_w, _), _ = cv2.getTextSize(
            count_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.85,
            thickness=2,
        )
        count_x = max(frame_width - count_w - 20, 220)
        cv2.putText(
            output_frame,
            count_text,
            (count_x, 37),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.85,
            color=(0, 255, 255),
            thickness=2,
            lineType=cv2.LINE_AA,
        )

        # 3. Add quit hint in bottom left
        cv2.putText(
            output_frame,
            "Press 'Q' to quit",
            (15, output_frame.shape[0] - 15),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.55,
            color=(200, 200, 200),
            thickness=1,
            lineType=cv2.LINE_AA,
        )

        return output_frame

    def show_frame(self, frame: np.ndarray) -> None:
        """
        Display the frame in the OpenCV window.

        :param frame: Frame to show.
        """
        cv2.imshow(self.window_name, frame)

    def should_quit(self) -> bool:
        """
        Check if the user pressed the 'q' or 'Q' key to exit.

        :return: True if 'q' or 'Q' was pressed, False otherwise.
        """
        key = cv2.waitKey(1) & 0xFF
        return key in (ord("q"), ord("Q"))

    def close(self) -> None:
        """Close OpenCV windows."""
        cv2.destroyAllWindows()
