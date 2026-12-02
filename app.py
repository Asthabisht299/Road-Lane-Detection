"""Streamlit UI for image and video road-lane detection."""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from lane_detection import LaneConfig, process_image, process_video

st.set_page_config(page_title="Road Lane Detection", page_icon="🛣️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px;}
.hero {padding: 1.6rem 1.8rem; border-radius: 18px; background: linear-gradient(120deg,#102a43,#1d4e89); color: white; margin-bottom: 1.2rem;}
.hero h1 {color:white; margin:0 0 .35rem 0;}
.hero p {color:#d9e8f5; margin:0;}
.small-note {color:#64748b; font-size:.9rem;}
</style>
<div class="hero">
<h1>🛣️ Road Lane Detection</h1>
<p>Digital Image Processing with Gaussian smoothing, Canny edges, Region of Interest and Hough Line Transform.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Detection settings")
    st.caption("Adjust parameters and rerun processing.")
    low = st.slider("Canny lower threshold", 0, 254, 50)
    high = st.slider("Canny upper threshold", 1, 255, 150)
    if high <= low:
        st.warning("Upper Canny threshold must be greater than lower threshold.")
    blur = st.select_slider("Gaussian blur kernel", options=[3, 5, 7, 9, 11], value=5)
    roi_top = st.slider("ROI top position", 0.30, 0.85, 0.58, 0.01)
    hough_threshold = st.slider("Hough threshold", 5, 100, 30)
    min_line_length = st.slider("Minimum line length", 10, 200, 35)
    max_line_gap = st.slider("Maximum line gap", 0, 200, 100)
    st.divider()
    st.caption("Tip: use a clear forward-facing road image with visible lane markings.")

try:
    config = LaneConfig(canny_low=low, canny_high=high, blur_kernel=blur,
                        roi_top=roi_top, hough_threshold=hough_threshold,
                        min_line_length=min_line_length, max_line_gap=max_line_gap)
    config.validate()
except ValueError as exc:
    st.error(str(exc))
    st.stop()

image_tab, video_tab, about_tab = st.tabs(["🖼️ Image detection", "🎞️ Video detection", "ℹ️ How it works"])

with image_tab:
    uploaded_image = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png"], key="road_image")
    if uploaded_image is not None:
        image_bytes = uploaded_image.getvalue()
        image_key = hashlib.sha256(image_bytes).hexdigest()
        image_signature = (
            image_key, low, high, blur, roi_top,
            hough_threshold, min_line_length, max_line_gap,
        )
        if st.session_state.get("lane_image_signature") != image_signature:
            st.session_state.pop("lane_result", None)
            st.session_state["lane_image_signature"] = image_signature
        raw = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if image is None:
            st.error("This image could not be decoded. Please try another JPG or PNG file.")
        else:
            if st.button("Detect lanes in image", type="primary", key="detect_image"):
                with st.spinner("Running the image-processing pipeline..."):
                    try:
                        st.session_state["lane_result"] = process_image(image, config)
                    except (ValueError, cv2.error) as exc:
                        st.error(f"Image processing failed: {exc}")
            result = st.session_state.get("lane_result")
            if result is not None and result["original"].shape[:2] == image.shape[:2]:
                if result["lane_count"] == 2:
                    st.success(result["status"])
                elif result["lane_count"] == 1:
                    st.warning(result["status"])
                else:
                    st.info(result["status"] + ". Try adjusting the ROI or thresholds.")
                left, right = st.columns(2)
                with left:
                    st.subheader("Original image")
                    st.image(cv2.cvtColor(result["original"], cv2.COLOR_BGR2RGB), use_container_width=True)
                with right:
                    st.subheader("Lane detection result")
                    st.image(cv2.cvtColor(result["result"], cv2.COLOR_BGR2RGB), use_container_width=True)
                st.subheader("Intermediate processing stages")
                stage_cols = st.columns(3)
                stages = [
                    ("Grayscale", result["grayscale"], "GRAY"),
                    ("Gaussian blur", result["blurred"], "GRAY"),
                    ("Canny edges", result["edges"], "GRAY"),
                    ("ROI mask", result["roi_mask"], "GRAY"),
                    ("Edges inside ROI", result["roi_edges"], "BGR"),
                ]
                for index, (label, frame, mode) in enumerate(stages):
                    with stage_cols[index % 3]:
                        st.caption(label)
                        st.image(frame, channels=mode, use_container_width=True)
                ok, encoded = cv2.imencode(".png", result["result"])
                if ok:
                    st.download_button("⬇️ Download processed image", encoded.tobytes(),
                                       file_name="lane_detection_result.png", mime="image/png")

with video_tab:
    uploaded_video = st.file_uploader("Upload a road video", type=["mp4", "avi", "mov"], key="road_video")
    if uploaded_video is not None:
        video_bytes = uploaded_video.getvalue()
        video_key = hashlib.sha256(video_bytes).hexdigest()
        video_signature = (
            video_key, low, high, blur, roi_top,
            hough_threshold, min_line_length, max_line_gap,
        )
        if st.session_state.get("video_signature") != video_signature:
            st.session_state.pop("processed_video", None)
            st.session_state.pop("processed_video_meta", None)
            st.session_state["video_signature"] = video_signature
        st.video(video_bytes)
        if st.button("Process video", type="primary", key="process_video"):
            suffix = Path(uploaded_video.name).suffix.lower() or ".mp4"
            try:
                with tempfile.TemporaryDirectory() as temp_dir:
                    input_path = Path(temp_dir) / f"input{suffix}"
                    output_path = Path(temp_dir) / "lane_detection_output.mp4"
                    input_path.write_bytes(uploaded_video.getvalue())
                    progress = st.progress(0, text="Processing video frames...")
                    # Processing is performed by OpenCV; keep the output in session state after temp cleanup.
                    with st.spinner("Processing video frame by frame. Longer videos may take a little time..."):
                        metadata = process_video(input_path, output_path, config)
                        output_bytes = output_path.read_bytes()
                    st.session_state["processed_video"] = output_bytes
                    st.session_state["processed_video_meta"] = metadata
                    progress.progress(100, text="Video processing complete.")
            except (ValueError, RuntimeError, cv2.error, OSError) as exc:
                st.error(f"Video processing failed: {exc}")
        if st.session_state.get("processed_video"):
            meta = st.session_state.get("processed_video_meta", {})
            st.success(f"Processed {meta.get('frames_processed', 0)} frames.")
            st.video(st.session_state["processed_video"])
            st.download_button("⬇️ Download processed video", st.session_state["processed_video"],
                               file_name="lane_detection_output.mp4", mime="video/mp4")

with about_tab:
    st.subheader("Processing pipeline")
    steps = [
        ("1. Grayscale conversion", "Converts the BGR image to one intensity channel."),
        ("2. Gaussian smoothing", "Reduces noise before edge detection. The kernel size is configurable and odd."),
        ("3. Canny edge detection", "Uses gradient calculation, non-maximum suppression, double thresholding and hysteresis."),
        ("4. Region of Interest", "Masks the image to a trapezoid around the likely road area."),
        ("5. Probabilistic Hough transform", "Extracts line segments, classifies left/right candidates by slope and fits representative boundaries."),
        ("6. Overlay", "Draws detected lane boundaries in green and blends them with the original image."),
    ]
    for title, description in steps:
        with st.expander(title, expanded=True):
            st.write(description)
    st.info("This is an educational classical-computer-vision demonstration. It is not a driver-assistance or safety system.")

st.markdown('<p class="small-note">Built with Python, OpenCV, NumPy and Streamlit.</p>', unsafe_allow_html=True)
