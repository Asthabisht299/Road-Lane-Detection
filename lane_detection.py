"""Classical road-lane detection pipeline using OpenCV edge detection."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import cv2
import numpy as np

@dataclass
class LaneConfig:
    canny_low: int = 50
    canny_high: int = 150
    blur_kernel: int = 5
    roi_top: float = 0.58
    hough_threshold: int = 30
    min_line_length: int = 35
    max_line_gap: int = 100
    overlay_alpha: float = 0.85

    def validate(self) -> None:
        if not (0 <= self.canny_low < self.canny_high <= 255):
            raise ValueError("Canny thresholds must satisfy 0 <= lower < upper <= 255.")
        if self.blur_kernel < 1 or self.blur_kernel % 2 == 0:
            raise ValueError("Gaussian blur kernel must be a positive odd integer.")
        if not (0.1 <= self.roi_top <= 0.95):
            raise ValueError("ROI top must be between 0.1 and 0.95.")
        if self.hough_threshold < 1 or self.min_line_length < 1 or self.max_line_gap < 0:
            raise ValueError("Hough parameters must be positive (gap may be zero).")

def _validate_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty or invalid.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("Expected a grayscale, BGR, or BGRA image.")
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()

def make_roi_mask(image_shape: tuple[int, ...], top_fraction: float = 0.58) -> np.ndarray:
    """Create a trapezoid covering the likely road area."""
    height, width = image_shape[:2]
    top_y = int(height * top_fraction)
    polygon = np.array([[(int(width*.08), height-1), (int(width*.42), top_y),
                         (int(width*.58), top_y), (int(width*.95), height-1)]], dtype=np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, polygon, 255)
    return mask

def _fit_lane_lines(lines: np.ndarray | None, image_shape: tuple[int, ...]) -> tuple[list[int] | None, list[int] | None]:
    """Classify Hough segments by slope and fit length-weighted left/right lines."""
    height, width = image_shape[:2]
    buckets: dict[str, list[tuple[float, float, float]]] = {"left": [], "right": []}
    if lines is None:
        return None, None
    for item in lines:
        x1, y1, x2, y2 = map(float, item[0])
        dx, dy = x2-x1, y2-y1
        if abs(dx) < 1e-6:
            continue
        slope = dy/dx
        if abs(slope) < .35 or abs(slope) > 4.0:
            continue
        buckets["left" if slope < 0 else "right"].append((slope, y1-slope*x1, float(np.hypot(dx,dy))))
    y_bottom, y_top = height-1, int(height*.62)
    fitted: dict[str, list[int] | None] = {"left": None, "right": None}
    for side, segments in buckets.items():
        if not segments:
            continue
        weights = np.array([v[2] for v in segments], dtype=np.float64)
        slope = float(np.average([v[0] for v in segments], weights=weights))
        intercept = float(np.average([v[1] for v in segments], weights=weights))
        if abs(slope) < 1e-6:
            continue
        xb, xt = int((y_bottom-intercept)/slope), int((y_top-intercept)/slope)
        if -width <= xb <= 2*width and -width <= xt <= 2*width:
            fitted[side] = [xb, y_bottom, xt, y_top]
    return fitted["left"], fitted["right"]

def process_image(image: np.ndarray, config: LaneConfig | None = None) -> dict[str, Any]:
    """Run all processing stages and return stage images, overlay, and status."""
    cfg = config or LaneConfig()
    cfg.validate()
    original = _validate_image(image)
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (cfg.blur_kernel, cfg.blur_kernel), 0)
    edges = cv2.Canny(blurred, cfg.canny_low, cfg.canny_high)
    roi_mask = make_roi_mask(edges.shape, cfg.roi_top)
    roi_edges = cv2.bitwise_and(edges, roi_mask)
    lines = cv2.HoughLinesP(roi_edges, rho=1, theta=np.pi/180, threshold=cfg.hough_threshold,
                            minLineLength=cfg.min_line_length, maxLineGap=cfg.max_line_gap)
    left, right = _fit_lane_lines(lines, original.shape)
    layer = np.zeros_like(original)
    for lane in (left, right):
        if lane is not None:
            x1,y1,x2,y2 = lane
            cv2.line(layer, (x1,y1), (x2,y2), (0,255,0), max(3,original.shape[1]//240), cv2.LINE_AA)
    overlay = cv2.addWeighted(original, 1.0, layer, cfg.overlay_alpha, 0)
    count = int(left is not None)+int(right is not None)
    status = {2:"Both lane boundaries detected",1:"Only one lane boundary detected",0:"No clear lane boundaries detected"}[count]
    return {"original":original,"grayscale":gray,"blurred":blurred,"edges":edges,
            "roi_mask":roi_mask,"roi_edges":cv2.cvtColor(roi_edges,cv2.COLOR_GRAY2BGR),
            "result":overlay,"left_lane":left,"right_lane":right,"lane_count":count,"status":status}

def process_video(input_path: str | Path, output_path: str | Path, config: LaneConfig | None = None, max_width: int = 1280) -> dict[str, Any]:
    """Process a video frame by frame and save an MP4 result."""
    cfg=config or LaneConfig(); cfg.validate()
    cap=cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video. Try a valid MP4, AVI, or MOV file.")
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps<=0: fps=25.0
    width,height=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width<=0 or height<=0:
        cap.release(); raise ValueError("Video metadata is invalid or the file is corrupted.")
    scale=min(1.0,max_width/width)
    out_w,out_h=max(2,int(width*scale)),max(2,int(height*scale))
    out_w-=out_w%2; out_h-=out_h%2
    output_path=str(output_path)
    writer=cv2.VideoWriter(output_path,cv2.VideoWriter_fourcc(*"mp4v"),fps,(out_w,out_h))
    if not writer.isOpened():
        cap.release(); raise RuntimeError("Could not create the output video on this system.")
    frames=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            if (out_w,out_h)!=(frame.shape[1],frame.shape[0]):
                frame=cv2.resize(frame,(out_w,out_h),interpolation=cv2.INTER_AREA)
            writer.write(process_image(frame,cfg)["result"]); frames+=1
    finally:
        cap.release(); writer.release()
    if frames==0: raise ValueError("No readable frames were found in the video.")
    return {"output_path":output_path,"frames_processed":frames,"fps":fps,"width":out_w,"height":out_h}
