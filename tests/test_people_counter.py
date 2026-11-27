"""
Unit tests for PeopleCounter.

Tests that person detections in a single frame are counted accurately,
and that the count updates correctly across different frames.
These tests do not require a camera or model weights download.
"""

from src.counting.people_counter import PeopleCounter


def test_zero_detections() -> None:
    """Test that an empty list of detections returns a count of 0."""
    counter = PeopleCounter()
    empty_detections = []

    count = counter.count(empty_detections)

    assert count == 0
    assert counter.current_count == 0


def test_one_detection() -> None:
    """Test that a single person detection returns a count of 1."""
    counter = PeopleCounter()
    one_detection = [
        {"bbox": [50.0, 60.0, 150.0, 200.0], "confidence": 0.88, "class_id": 0}
    ]

    count = counter.count(one_detection)

    assert count == 1
    assert counter.current_count == 1


def test_three_detections() -> None:
    """Test that three person detections return a count of 3."""
    counter = PeopleCounter()
    three_detections = [
        {"bbox": [10.0, 20.0, 100.0, 150.0], "confidence": 0.82, "class_id": 0},
        {"bbox": [120.0, 30.0, 210.0, 160.0], "confidence": 0.75, "class_id": 0},
        {"bbox": [220.0, 40.0, 310.0, 170.0], "confidence": 0.91, "class_id": 0},
    ]

    count = counter.count(three_detections)

    assert count == 3
    assert counter.current_count == 3


def test_count_updates_between_frames() -> None:
    """Test that the count correctly updates when detections change from frame to frame."""
    counter = PeopleCounter()

    # Frame 1: 2 people detected
    frame1_detections = [
        {"bbox": [10.0, 20.0, 100.0, 150.0], "confidence": 0.80, "class_id": 0},
        {"bbox": [120.0, 30.0, 210.0, 160.0], "confidence": 0.77, "class_id": 0},
    ]
    assert counter.count(frame1_detections) == 2
    assert counter.current_count == 2

    # Frame 2: 1 person leaves the frame (1 person remains)
    frame2_detections = [
        {"bbox": [10.0, 20.0, 100.0, 150.0], "confidence": 0.83, "class_id": 0}
    ]
    assert counter.count(frame2_detections) == 1
    assert counter.current_count == 1

    # Frame 3: no one in frame
    assert counter.count([]) == 0
    assert counter.current_count == 0

    # Frame 4: 3 people enter frame
    frame4_detections = [
        {"bbox": [10.0, 20.0, 100.0, 150.0], "confidence": 0.85, "class_id": 0},
        {"bbox": [120.0, 30.0, 210.0, 160.0], "confidence": 0.79, "class_id": 0},
        {"bbox": [220.0, 40.0, 310.0, 170.0], "confidence": 0.92, "class_id": 0},
    ]
    assert counter.count(frame4_detections) == 3
    assert counter.current_count == 3
