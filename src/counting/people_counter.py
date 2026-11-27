"""
People Counter Module.

Counts the number of detected people visible in the current video frame.
Does not perform cross-frame tracking, ID assignment, or cumulative counting.
"""

from typing import Any, Dict, List


class PeopleCounter:
    """Calculates the count of people detected in the current video frame."""

    def __init__(self) -> None:
        """Initialize the people counter."""
        self._current_count: int = 0

    def count(self, detections: List[Dict[str, Any]]) -> int:
        """
        Count the number of detected people in the current frame.

        :param detections: List of person detections from the detector module.
        :return: Total number of people detected in this frame.
        """
        if not detections:
            self._current_count = 0
            return 0

        self._current_count = len(detections)
        return self._current_count

    @property
    def current_count(self) -> int:
        """
        Get the most recent count.

        :return: Current frame's person count.
        """
        return self._current_count
