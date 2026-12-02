# Road Lane Detection Using Edge Detection

A B.Tech CSE Digital Image Processing project for detecting approximate road-lane boundaries in images and videos using classical computer vision.

## Features
- Upload JPG, JPEG, and PNG road images and inspect intermediate processing stages.
- Upload MP4, AVI, and MOV videos for frame-by-frame lane overlay and MP4 download.
- Tune Canny thresholds, Gaussian blur kernel, ROI position, and Hough parameters.
- Honest status: both boundaries, one boundary, or no clear boundaries.
- Download processed image and video results.

## Stack
Python 3.10+, OpenCV, NumPy, Pillow, Streamlit, pytest.

## Setup (Windows PowerShell)
```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again.

## Run
```powershell
streamlit run app.py
```

## Processing pipeline
1. Grayscale conversion reduces BGR colour channels to intensity.
2. Gaussian blur suppresses small noise and texture variations.
3. Canny edge detection applies gradient calculation, non-maximum suppression, double thresholding, and hysteresis.
4. A trapezoidal ROI mask keeps edge pixels in the likely road area.
5. `cv2.HoughLinesP()` extracts segments; slope separates left/right candidates and segment-length weighting estimates representative lane boundaries.
6. Green lane lines are blended with the source image.

## Tests
```powershell
pytest -q
```
Tests cover image processing, dimensions, intermediate stages, grayscale input, invalid image data, Canny thresholds, and Gaussian kernel validation. Test video processing by uploading a short clip in the app.

## Structure
```text
app.py
lane_detection.py
requirements.txt
README.md
REPORT.md
.gitignore
assets/
tests/test_lane_detection.py
output/.gitkeep
docs/project_report.docx
docs/project_presentation.pptx
```

## Limitations
This classical method assumes visible lane markings and a reasonably stable forward-facing camera. Shadows, worn markings, curves, intersections, rain, night scenes, and unusual camera angles can reduce accuracy. It is an educational demonstration, not a certified driver-assistance system.

## Future improvements
Curved-lane fitting, temporal smoothing, perspective transformation, adaptive ROI, and evaluation on labelled road-scene datasets.

Add genuine screenshots and actual observations from your own run to the academic report; do not claim unrun results.
