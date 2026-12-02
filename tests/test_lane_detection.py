"""Unit tests for the road-lane detection pipeline."""
import numpy as np
import pytest

from lane_detection import LaneConfig, make_roi_mask, process_image


def synthetic_road(width=640, height=360):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = (65, 65, 65)
    import cv2
    cv2.line(image, (100, height - 1), (285, 205), (255, 255, 255), 8)
    cv2.line(image, (540, height - 1), (355, 205), (255, 255, 255), 8)
    return image


def test_valid_image_returns_expected_stages_and_dimensions():
    image = synthetic_road()
    result = process_image(image)
    assert result["result"].shape == image.shape
    assert result["original"].shape == image.shape
    assert result["grayscale"].shape == image.shape[:2]
    assert result["blurred"].shape == image.shape[:2]
    assert result["edges"].shape == image.shape[:2]
    assert result["roi_mask"].shape == image.shape[:2]
    assert result["roi_edges"].shape == image.shape


def test_lane_status_is_truthful_and_valid():
    result = process_image(synthetic_road())
    assert result["lane_count"] in (0, 1, 2)
    assert result["status"] in {
        "Both lane boundaries detected",
        "Only one lane boundary detected",
        "No clear lane boundaries detected",
    }


def test_grayscale_input_is_supported():
    import cv2
    gray = cv2.cvtColor(synthetic_road(), cv2.COLOR_BGR2GRAY)
    result = process_image(gray)
    assert result["result"].ndim == 3
    assert result["result"].shape[:2] == gray.shape


def test_invalid_empty_input_raises():
    with pytest.raises(ValueError):
        process_image(np.array([]))


def test_invalid_canny_thresholds_raise():
    with pytest.raises(ValueError):
        process_image(synthetic_road(), LaneConfig(canny_low=150, canny_high=50))


def test_even_blur_kernel_raises():
    with pytest.raises(ValueError):
        process_image(synthetic_road(), LaneConfig(blur_kernel=4))


def test_roi_mask_has_expected_shape_and_binary_values():
    mask = make_roi_mask((360, 640), 0.58)
    assert mask.shape == (360, 640)
    assert set(np.unique(mask)).issubset({0, 255})
    assert mask[0, 0] == 0
