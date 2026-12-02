"""Automated tests for the road-lane detection pipeline.

Tests use generated images so the suite does not depend on external datasets.
"""
import cv2
import numpy as np
import pytest

from lane_detection import (
    LaneConfig,
    _robust_segments,
    make_roi_mask,
    process_image,
    process_video,
)


def synthetic_road(width=640, height=360):
    """Create a simple road-like frame with two bright lane markings."""
    image = np.full((height, width, 3), 65, dtype=np.uint8)
    cv2.line(image, (100, height - 1), (285, 205), (255, 255, 255), 8)
    cv2.line(image, (540, height - 1), (355, 205), (255, 255, 255), 8)
    return image


def test_default_config_is_valid():
    LaneConfig().validate()


def test_process_image_returns_all_expected_stages():
    image = synthetic_road()
    result = process_image(image)

    expected_keys = {
        "original", "grayscale", "blurred", "edges", "roi_mask",
        "roi_edges", "result", "left_lane", "right_lane",
        "lane_count", "status", "hough_segment_count",
    }
    assert expected_keys.issubset(result)
    assert result["original"].shape == image.shape
    assert result["result"].shape == image.shape
    for key in ("grayscale", "blurred", "edges", "roi_mask"):
        assert result[key].shape == image.shape[:2]
    assert result["roi_edges"].shape == image.shape
    assert result["hough_segment_count"] >= 0


def test_process_image_accepts_grayscale_input():
    gray = cv2.cvtColor(synthetic_road(), cv2.COLOR_BGR2GRAY)
    result = process_image(gray)
    assert result["result"].shape == (*gray.shape, 3)


def test_process_image_accepts_bgra_input():
    bgra = cv2.cvtColor(synthetic_road(), cv2.COLOR_BGR2BGRA)
    result = process_image(bgra)
    assert result["result"].shape[:2] == bgra.shape[:2]
    assert result["result"].shape[2] == 3


@pytest.mark.parametrize(
    "image",
    [
        np.array([]),
        np.zeros((1, 20, 3), dtype=np.uint8),
        np.zeros((20, 1, 3), dtype=np.uint8),
        np.zeros((20, 20, 2), dtype=np.uint8),
        np.zeros((20, 20, 3), dtype=np.float32),
    ],
)
def test_invalid_images_raise_value_error(image):
    with pytest.raises(ValueError):
        process_image(image)


@pytest.mark.parametrize(
    "config",
    [
        LaneConfig(canny_low=150, canny_high=50),
        LaneConfig(canny_low=-1, canny_high=150),
        LaneConfig(blur_kernel=0),
        LaneConfig(blur_kernel=4),
        LaneConfig(roi_top=0.0),
        LaneConfig(roi_top=1.0),
        LaneConfig(hough_threshold=0),
        LaneConfig(min_line_length=0),
        LaneConfig(max_line_gap=-1),
        LaneConfig(overlay_alpha=1.5),
        LaneConfig(canny_low=50.5, canny_high=150),
        LaneConfig(hough_threshold=True),
        LaneConfig(roi_top=float("nan")),
        LaneConfig(overlay_alpha=float("inf")),
    ],
)
def test_invalid_configurations_raise_value_error(config):
    with pytest.raises(ValueError):
        process_image(synthetic_road(), config)


def test_roi_mask_is_binary_and_has_expected_dimensions():
    mask = make_roi_mask((360, 640), 0.58)
    assert mask.shape == (360, 640)
    assert set(np.unique(mask)).issubset({0, 255})
    assert mask[0, 0] == 0
    assert mask[-1, 320] == 255


@pytest.mark.parametrize("shape", [(1, 640), (360, 1), (0, 0)])
def test_invalid_roi_dimensions_raise(shape):
    with pytest.raises(ValueError):
        make_roi_mask(shape)


def test_non_finite_roi_fraction_is_rejected():
    with pytest.raises(ValueError):
        make_roi_mask((360, 640), float("nan"))


def test_tiny_grayscale_image_is_rejected():
    with pytest.raises(ValueError):
        process_image(np.zeros((1, 20), dtype=np.uint8))


def test_blank_image_reports_no_detected_lanes():
    result = process_image(np.zeros((240, 320, 3), dtype=np.uint8))
    assert result["lane_count"] == 0
    assert result["left_lane"] is None
    assert result["right_lane"] is None
    assert result["status"] == "No clear lane boundaries detected"


def test_lane_count_and_status_are_consistent():
    result = process_image(synthetic_road())
    count = int(result["left_lane"] is not None) + int(result["right_lane"] is not None)
    assert result["lane_count"] == count
    expected = {
        2: "Both lane boundaries detected",
        1: "Only one lane boundary detected",
        0: "No clear lane boundaries detected",
    }
    assert result["status"] == expected[count]


def test_robust_segment_filter_rejects_an_isolated_outlier():
    segments = [
        (-0.70, 430.0, 120.0),
        (-0.72, 432.0, 150.0),
        (-0.69, 428.0, 110.0),
        (-2.80, 40.0, 180.0),
    ]
    filtered = _robust_segments(segments, width=640)
    assert len(filtered) == 3
    assert all(abs(segment[0]) < 1.0 for segment in filtered)


def test_processed_overlay_differs_from_original_when_lanes_are_found():
    image = synthetic_road()
    result = process_image(image)
    if result["lane_count"] > 0:
        assert np.any(result["result"] != result["original"])


def test_invalid_video_path_raises_clear_error(tmp_path):
    with pytest.raises(ValueError, match="Could not open the video"):
        process_video(tmp_path / "missing.mp4", tmp_path / "out.mp4")


def test_video_rejects_too_small_max_width(tmp_path):
    with pytest.raises(ValueError, match="Maximum output width"):
        process_video(tmp_path / "missing.mp4", tmp_path / "out.mp4", max_width=1)
