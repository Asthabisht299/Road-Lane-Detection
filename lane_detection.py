"""Road lane detection with a configurable classical computer-vision pipeline.

Stages: grayscale -> Gaussian blur -> Canny -> trapezoidal ROI -> HoughLinesP
-> robust slope/intercept filtering -> length-weighted lane fitting -> overlay.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class LaneConfig:
    """Parameters for the image-processing pipeline."""

    canny_low: int = 50
    canny_high: int = 150
    blur_kernel: int = 5
    roi_top: float = 0.58
    hough_threshold: int = 30
    min_line_length: int = 35
    max_line_gap: int = 100
    overlay_alpha: float = 0.85

    def validate(self) -> None:
        integer_parameters = {
            "Canny lower threshold": self.canny_low,
            "Canny upper threshold": self.canny_high,
            "Gaussian blur kernel": self.blur_kernel,
            "Hough threshold": self.hough_threshold,
            "Minimum line length": self.min_line_length,
            "Maximum line gap": self.max_line_gap,
        }
        for label, value in integer_parameters.items():
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{label} must be an integer.")
        if not (0 <= self.canny_low < self.canny_high <= 255):
            raise ValueError("Canny thresholds must satisfy 0 <= lower < upper <= 255.")
        if self.blur_kernel < 1 or self.blur_kernel % 2 == 0:
            raise ValueError("Gaussian blur kernel must be a positive odd integer.")
        if isinstance(self.roi_top, bool) or not isinstance(
            self.roi_top, (int, float, np.integer, np.floating)
        ):
            raise ValueError("ROI top must be a finite number between 0.1 and 0.95.")
        if not np.isfinite(self.roi_top) or not (0.1 <= self.roi_top <= 0.95):
            raise ValueError("ROI top must be a finite number between 0.1 and 0.95.")
        if self.hough_threshold < 1 or self.min_line_length < 1 or self.max_line_gap < 0:
            raise ValueError(
                "Hough threshold and minimum line length must be positive; gap cannot be negative."
            )
        if isinstance(self.overlay_alpha, bool) or not isinstance(
            self.overlay_alpha, (int, float, np.integer, np.floating)
        ):
            raise ValueError("Overlay alpha must be a finite number between 0 and 1.")
        if not np.isfinite(self.overlay_alpha) or not (0.0 <= self.overlay_alpha <= 1.0):
            raise ValueError("Overlay alpha must be a finite number between 0 and 1.")


def _validate_image(image: np.ndarray) -> np.ndarray:
    """Return a safe BGR copy of a grayscale, BGR, or BGRA image."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty or invalid.")
    if image.dtype != np.uint8:
        raise ValueError("Input image must use uint8 pixel values.")
    if image.ndim == 2:
        if image.shape[0] < 2 or image.shape[1] < 2:
            raise ValueError("Input image must be at least 2 pixels wide and high.")
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("Expected a grayscale, BGR, or BGRA image.")
    if image.shape[0] < 2 or image.shape[1] < 2:
        raise ValueError("Input image must be at least 2 pixels wide and high.")
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def make_roi_mask(image_shape: tuple[int, ...], top_fraction: float = 0.58) -> np.ndarray:
    """Create a filled trapezoid mask around the likely road area."""
    if not isinstance(image_shape, (tuple, list)) or len(image_shape) < 2:
        raise ValueError("Image shape must contain height and width.")
    try:
        height, width = int(image_shape[0]), int(image_shape[1])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Image dimensions must be valid integers.") from exc
    if height < 2 or width < 2:
        raise ValueError("Image dimensions must be at least 2 by 2.")
    if isinstance(top_fraction, bool) or not isinstance(
        top_fraction, (int, float, np.integer, np.floating)
    ) or not np.isfinite(top_fraction) or not (0.1 <= top_fraction <= 0.95):
        raise ValueError("ROI top must be a finite number between 0.1 and 0.95.")

    top_y = min(height - 1, max(0, int(height * top_fraction)))
    polygon = np.array([[
        (int(width * 0.08), height - 1),
        (int(width * 0.42), top_y),
        (int(width * 0.58), top_y),
        (int(width * 0.95), height - 1),
    ]], dtype=np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, polygon, 255)
    return mask


def _robust_segments(
    segments: list[tuple[float, float, float]], width: int
) -> list[tuple[float, float, float]]:
    """Remove slope/intercept outliers before fitting a lane boundary."""
    if len(segments) < 3:
        return segments

    values = np.asarray(segments, dtype=np.float64)
    slopes, intercepts = values[:, 0], values[:, 1]
    median_slope = float(np.median(slopes))
    median_intercept = float(np.median(intercepts))
    slope_mad = float(np.median(np.abs(slopes - median_slope)))
    intercept_mad = float(np.median(np.abs(intercepts - median_intercept)))

    # MAD-based limits are robust to a few unrelated road markings or shadows.
    slope_limit = max(0.25, 3.0 * 1.4826 * slope_mad)
    intercept_limit = max(width * 0.08, 3.0 * 1.4826 * intercept_mad)
    keep = (
        (np.abs(slopes - median_slope) <= slope_limit)
        & (np.abs(intercepts - median_intercept) <= intercept_limit)
    )
    filtered = values[keep]
    if len(filtered) == 0:
        return segments
    return [tuple(map(float, row)) for row in filtered]


def _fit_lane_lines(
    lines: np.ndarray | None, image_shape: tuple[int, ...], roi_top: float = 0.58
) -> tuple[list[int] | None, list[int] | None]:
    """Classify Hough segments and fit robust, length-weighted lane boundaries."""
    height, width = image_shape[:2]
    buckets: dict[str, list[tuple[float, float, float]]] = {"left": [], "right": []}
    if lines is None:
        return None, None

    for item in lines:
        x1, y1, x2, y2 = map(float, item[0])
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) < 1e-6:
            continue
        slope = dy / dx
        if abs(slope) < 0.35 or abs(slope) > 4.0:
            continue
        side = "left" if slope < 0 else "right"
        length = float(np.hypot(dx, dy))
        intercept = y1 - slope * x1
        buckets[side].append((slope, intercept, length))

    y_bottom = height - 1
    y_top = min(height - 1, max(0, int(height * roi_top)))
    fitted: dict[str, list[int] | None] = {"left": None, "right": None}
    for side, raw_segments in buckets.items():
        if not raw_segments:
            continue
        segments = _robust_segments(raw_segments, width)
        weights = np.asarray([segment[2] for segment in segments], dtype=np.float64)
        slope = float(np.average([segment[0] for segment in segments], weights=weights))
        intercept = float(np.average([segment[1] for segment in segments], weights=weights))
        if abs(slope) < 1e-6:
            continue

        x_bottom = int(round((y_bottom - intercept) / slope))
        x_top = int(round((y_top - intercept) / slope))
        # Keep extrapolated boundaries near the road area and on their expected side.
        if not (-width * 0.1 <= x_bottom <= width * 1.1):
            continue
        if not (-width * 0.1 <= x_top <= width * 1.1):
            continue
        if side == "left" and x_bottom > width * 0.78:
            continue
        if side == "right" and x_bottom < width * 0.22:
            continue
        fitted[side] = [x_bottom, y_bottom, x_top, y_top]

    return fitted["left"], fitted["right"]


def process_image(image: np.ndarray, config: LaneConfig | None = None) -> dict[str, Any]:
    """Process one image and return all stages, fitted lines, and detection status."""
    cfg = config or LaneConfig()
    cfg.validate()
    original = _validate_image(image)

    grayscale = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(grayscale, (cfg.blur_kernel, cfg.blur_kernel), 0)
    edges = cv2.Canny(blurred, cfg.canny_low, cfg.canny_high)
    roi_mask = make_roi_mask(edges.shape, cfg.roi_top)
    roi_edges_gray = cv2.bitwise_and(edges, roi_mask)

    segments = cv2.HoughLinesP(
        roi_edges_gray,
        rho=1,
        theta=np.pi / 180,
        threshold=cfg.hough_threshold,
        minLineLength=cfg.min_line_length,
        maxLineGap=cfg.max_line_gap,
    )
    raw_segment_count = 0 if segments is None else int(len(segments))
    left_lane, right_lane = _fit_lane_lines(segments, original.shape, cfg.roi_top)

    lane_layer = np.zeros_like(original)
    thickness = max(3, original.shape[1] // 240)
    for lane in (left_lane, right_lane):
        if lane is not None:
            x1, y1, x2, y2 = lane
            cv2.line(lane_layer, (x1, y1), (x2, y2), (0, 255, 0), thickness, cv2.LINE_AA)

    result_image = cv2.addWeighted(original, 1.0, lane_layer, cfg.overlay_alpha, 0)
    lane_count = int(left_lane is not None) + int(right_lane is not None)
    status = {
        2: "Both lane boundaries detected",
        1: "Only one lane boundary detected",
        0: "No clear lane boundaries detected",
    }[lane_count]

    return {
        "original": original,
        "grayscale": grayscale,
        "blurred": blurred,
        "edges": edges,
        "roi_mask": roi_mask,
        "roi_edges": cv2.cvtColor(roi_edges_gray, cv2.COLOR_GRAY2BGR),
        "result": result_image,
        "left_lane": left_lane,
        "right_lane": right_lane,
        "lane_count": lane_count,
        "status": status,
        "hough_segment_count": raw_segment_count,
    }


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    config: LaneConfig | None = None,
    max_width: int = 1280,
) -> dict[str, Any]:
    """Process a video frame by frame and save an MP4 file."""
    cfg = config or LaneConfig()
    cfg.validate()
    if isinstance(max_width, bool) or not isinstance(max_width, (int, np.integer)) or max_width < 2:
        raise ValueError("Maximum output width must be an integer of at least 2 pixels.")

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError("Could not open the video. Please provide a valid video file.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width < 2 or height < 2:
        capture.release()
        raise ValueError("Video dimensions are invalid or the file is corrupted.")

    scale = min(1.0, max_width / width)
    out_width = max(2, int(width * scale))
    out_height = max(2, int(height * scale))
    out_width -= out_width % 2
    out_height -= out_height % 2

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(destination),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (out_width, out_height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("Could not create the output video. Check the OpenCV video codec support.")

    frames_processed = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if (frame.shape[1], frame.shape[0]) != (out_width, out_height):
                frame = cv2.resize(frame, (out_width, out_height), interpolation=cv2.INTER_AREA)
            processed = process_image(frame, cfg)["result"]
            writer.write(processed)
            frames_processed += 1
    finally:
        capture.release()
        writer.release()

    if frames_processed == 0:
        destination.unlink(missing_ok=True)
        raise ValueError("No readable frames were found in the video.")

    if not destination.exists() or destination.stat().st_size == 0:
        raise RuntimeError("The processed video could not be saved.")

    return {
        "output_path": str(destination),
        "frames_processed": frames_processed,
        "fps": float(fps),
        "width": out_width,
        "height": out_height,
    }
