"""
Webcam management module.

This module provides a simple, beginner-friendly Webcam class to capture
video frames from a camera using OpenCV.
"""

from typing import Optional, Tuple
import cv2
import numpy as np


class Webcam:
    """Manages video capture from a local camera device using OpenCV."""

    def __init__(self, camera_index: int = 0) -> None:
        """
        Initialize and open the webcam.

        :param camera_index: Hardware index of the camera (default is 0 for laptop webcam).
        """
        self.camera_index = camera_index
        self.capture = cv2.VideoCapture(camera_index)

    def is_opened(self) -> bool:
        """
        Check if the webcam opened successfully.

        :return: True if the camera is opened, False otherwise.
        """
        return self.capture is not None and self.capture.isOpened()

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a single frame from the webcam.

        :return: A tuple of (success, frame).
                 If successful, returns (True, frame_array).
                 If reading fails or camera is not open, returns (False, None).
        """
        if not self.is_opened():
            return False, None

        success, frame = self.capture.read()
        if not success or frame is None:
            return False, None

        return True, frame

    def release(self) -> None:
        """Release the camera hardware resources cleanly."""
        if self.capture is not None and self.capture.isOpened():
            self.capture.release()

    def __enter__(self) -> "Webcam":
        """Support using the webcam as a context manager (with statement)."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Automatically release camera resources when exiting context."""
        self.release()

    def __del__(self) -> None:
        """Fallback cleanup when the webcam instance is garbage collected."""
        self.release()
