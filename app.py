"""Presentation-ready Streamlit interface for road-lane detection."""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from lane_detection import LaneConfig, process_image, process_video

st.set_page_config(
    page_title="Road Lane Detection",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1380px; padding-top: 1.8rem; padding-bottom: 3rem;}
    .hero {padding: 1.65rem 1.9rem; border-radius: 18px;
           background: linear-gradient(115deg,#102a43 0%,#1d4e89 65%,#2563a6 100%);
           color: #fff; margin-bottom: 1.1rem; box-shadow: 0 10px 28px rgba(0,0,0,.16);}
    .hero h1 {color:#fff; font-size:2.25rem; margin:0 0 .35rem 0; font-weight:750;}
    .hero p {color:#e1efff; font-size:1rem; margin:0;}
    .section-note {color:rgba(220,230,242,.72); font-size:.9rem;}
    div[data-testid="stMetric"] {background:rgba(120,140,170,.08); padding:12px 14px;
                                 border:1px solid rgba(140,160,190,.18); border-radius:12px;}
    .footer-note {text-align:center; color:rgba(160,175,195,.7); font-size:.85rem; padding-top:1.5rem;}
    </style>
    <div class="hero">
      <h1>🛣️ Road Lane Detection</h1>
      <p>Classical computer vision for identifying road-lane boundaries in images and videos.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Detection settings")
    st.caption("Start with the recommended defaults. Adjust only when needed.")
    low = st.slider("Canny lower threshold", 0, 254, 50)
    high = st.slider("Canny upper threshold", 1, 255, 150)
    blur = st.select_slider("Gaussian blur kernel", options=[3, 5, 7, 9, 11], value=5)
    roi_top = st.slider("ROI top position", 0.30, 0.85, 0.58, 0.01)
    hough_threshold = st.slider("Hough threshold", 5, 100, 30)
    min_line_length = st.slider("Minimum line length", 10, 200, 35)
    max_line_gap = st.slider("Maximum line gap", 0, 200, 100)
    st.divider()
    st.markdown("**Recommended input**")
    st.caption("Forward-facing road view, visible lane markings, limited motion blur and good lighting.")
    st.caption("This is an academic demonstration, not a vehicle safety system.")

if high <= low:
    st.error("The upper Canny threshold must be greater than the lower threshold.")
    st.stop()

config = LaneConfig(
    canny_low=low,
    canny_high=high,
    blur_kernel=blur,
    roi_top=roi_top,
    hough_threshold=hough_threshold,
    min_line_length=min_line_length,
    max_line_gap=max_line_gap,
)
config.validate()
settings_signature = (low, high, blur, roi_top, hough_threshold, min_line_length, max_line_gap)

image_tab, video_tab, about_tab = st.tabs(
    ["🖼️  Image analysis", "🎞️  Video analysis", "📘  Methodology"]
)

with image_tab:
    st.subheader("Analyse a road image")
    st.write("Upload a JPG, JPEG or PNG image to view the detected lane boundaries and every major processing stage.")
    uploaded_image = st.file_uploader(
        "Choose a road image",
        type=["jpg", "jpeg", "png"],
        key="road_image",
        help="Use a clear road image with visible lane markings.",
    )

    if uploaded_image is None:
        st.info("Your image preview and analysis results will appear here after you upload a file.")
        st.markdown(
            '<p class="section-note">Tip: a landscape image captured from the front of a vehicle usually works best.</p>',
            unsafe_allow_html=True,
        )
    else:
        image_bytes = uploaded_image.getvalue()
        image_key = hashlib.sha256(image_bytes).hexdigest()
        image_signature = (image_key, *settings_signature)
        if st.session_state.get("lane_image_signature") != image_signature:
            st.session_state.pop("lane_result", None)
            st.session_state["lane_image_signature"] = image_signature

        decoded = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            st.error("This image could not be decoded. Please upload a valid JPG or PNG file.")
        else:
            h, w = decoded.shape[:2]
            st.caption(f"File: {uploaded_image.name}  ·  Dimensions: {w:,} × {h:,} px  ·  Size: {len(image_bytes) / 1024:.1f} KB")
            if st.button("✨ Detect lane boundaries", type="primary", key="detect_image"):
                with st.spinner("Applying grayscale, Gaussian smoothing, Canny edges, ROI and Hough transform..."):
                    try:
                        st.session_state["lane_result"] = process_image(decoded, config)
                    except (ValueError, cv2.error) as exc:
                        st.session_state.pop("lane_result", None)
                        st.error(f"Image processing failed: {exc}")

            result = st.session_state.get("lane_result")
            if result is not None and result["original"].shape[:2] == decoded.shape[:2]:
                st.divider()
                if result["lane_count"] == 2:
                    st.success("Both lane boundaries detected")
                elif result["lane_count"] == 1:
                    st.warning("One lane boundary detected — review the overlay")
                else:
                    st.info("No clear lane boundaries detected — try adjusting the settings or using a clearer image.")

                m1, m2, m3 = st.columns(3)
                m1.metric("Lane boundaries", f'{result["lane_count"]} / 2')
                m2.metric("Hough segments", f'{result.get("hough_segment_count", 0):,}')
                m3.metric("Image resolution", f"{w:,} × {h:,}")

                original_col, result_col = st.columns(2, gap="large")
                with original_col:
                    st.markdown("**Original image**")
                    st.image(cv2.cvtColor(result["original"], cv2.COLOR_BGR2RGB), use_container_width=True)
                with result_col:
                    st.markdown("**Detected lane overlay**")
                    st.image(cv2.cvtColor(result["result"], cv2.COLOR_BGR2RGB), use_container_width=True)

                st.subheader("Image-processing stages")
                stage_cols = st.columns(3)
                stages = [
                    ("1 · Grayscale", result["grayscale"], "GRAY"),
                    ("2 · Gaussian blur", result["blurred"], "GRAY"),
                    ("3 · Canny edges", result["edges"], "GRAY"),
                    ("4 · ROI mask", result["roi_mask"], "GRAY"),
                    ("5 · Edges inside ROI", result["roi_edges"], "BGR"),
                ]
                for index, (label, frame, mode) in enumerate(stages):
                    with stage_cols[index % 3]:
                        st.caption(label)
                        st.image(frame, channels=mode, use_container_width=True)

                ok, encoded = cv2.imencode(".png", result["result"])
                if ok:
                    st.download_button(
                        "⬇️ Download detected image",
                        encoded.tobytes(),
                        file_name="road_lane_detection_result.png",
                        mime="image/png",
                        type="primary",
                    )

with video_tab:
    st.subheader("Process a road video")
    st.write("Upload an MP4, AVI or MOV clip. The application processes each frame and exports an annotated MP4.")
    uploaded_video = st.file_uploader(
        "Choose a road video",
        type=["mp4", "avi", "mov"],
        key="road_video",
        help="Short clips are recommended for faster processing, especially on free hosting.",
    )
    if uploaded_video is None:
        st.info("Upload a short road video to start frame-by-frame lane detection.")
    else:
        video_bytes = uploaded_video.getvalue()
        video_key = hashlib.sha256(video_bytes).hexdigest()
        video_signature = (video_key, *settings_signature)
        if st.session_state.get("video_signature") != video_signature:
            st.session_state.pop("processed_video", None)
            st.session_state.pop("processed_video_meta", None)
            st.session_state["video_signature"] = video_signature
        st.caption(f"File: {uploaded_video.name}  ·  Size: {len(video_bytes) / (1024 * 1024):.2f} MB")
        st.video(video_bytes)

        if st.button("🎬 Process video frames", type="primary", key="process_video"):
            suffix = Path(uploaded_video.name).suffix.lower() or ".mp4"
            try:
                with tempfile.TemporaryDirectory() as temp_dir:
                    input_path = Path(temp_dir) / f"input{suffix}"
                    output_path = Path(temp_dir) / "lane_detection_output.mp4"
                    input_path.write_bytes(video_bytes)
                    progress = st.progress(0, text="Preparing video...")
                    with st.spinner("Processing video frame by frame. Please keep this page open..."):
                        metadata = process_video(input_path, output_path, config)
                        output_bytes = output_path.read_bytes()
                    st.session_state["processed_video"] = output_bytes
                    st.session_state["processed_video_meta"] = metadata
                    progress.progress(100, text="Video processing complete.")
            except (ValueError, RuntimeError, cv2.error, OSError) as exc:
                st.session_state.pop("processed_video", None)
                st.session_state.pop("processed_video_meta", None)
                st.error(f"Video processing failed: {exc}")

        if st.session_state.get("processed_video"):
            meta = st.session_state.get("processed_video_meta", {})
            st.success("Video processing completed successfully.")
            a, b, c = st.columns(3)
            a.metric("Frames processed", f'{meta.get("frames_processed", 0):,}')
            b.metric("Frame rate", f'{meta.get("fps", 0):.2f} FPS')
            c.metric("Output resolution", f'{meta.get("width", 0)} × {meta.get("height", 0)}')
            st.video(st.session_state["processed_video"])
            st.download_button(
                "⬇️ Download processed video",
                st.session_state["processed_video"],
                file_name="road_lane_detection_output.mp4",
                mime="video/mp4",
                type="primary",
            )

with about_tab:
    st.subheader("How the lane-detection system works")
    st.write("The application uses a classical image-processing pipeline. Each stage transforms the input to make likely lane boundaries easier to identify.")
    methodology = [
        ("01", "Grayscale conversion", "Converts the colour image to a single intensity channel."),
        ("02", "Gaussian smoothing", "Reduces small image variations and noise before edge detection."),
        ("03", "Canny edge detection", "Finds strong intensity boundaries using gradient and hysteresis thresholds."),
        ("04", "Region of Interest", "Masks the image to a trapezoidal region around the likely road area."),
        ("05", "Probabilistic Hough transform", "Extracts candidate line segments from the masked edge image."),
        ("06", "Lane fitting and overlay", "Filters segments by slope, rejects isolated outliers, combines candidates using length-weighted fitting, and draws the estimated boundaries."),
    ]
    for number, title, description in methodology:
        with st.expander(f"{number}  ·  {title}", expanded=False):
            st.write(description)

    st.subheader("Default processing parameters")
    st.dataframe(
        {
            "Parameter": [
                "Canny lower threshold", "Canny upper threshold", "Gaussian kernel",
                "ROI top position", "Hough threshold", "Minimum line length", "Maximum line gap",
            ],
            "Default": ["50", "150", "5 × 5", "0.58", "30", "35 px", "100 px"],
        },
        hide_index=True,
        use_container_width=True,
    )
    st.warning(
        "Limitations: this classical method is designed for visible, approximately straight lane markings. "
        "Curves, shadows, glare, worn markings, rain, night scenes and unusual camera angles can reduce reliability. "
        "It is not a driver-assistance or road-safety system."
    )

st.markdown(
    '<p class="footer-note">Road Lane Detection · Digital Image Processing Project · Built with Python, OpenCV, NumPy and Streamlit</p>',
    unsafe_allow_html=True,
)
