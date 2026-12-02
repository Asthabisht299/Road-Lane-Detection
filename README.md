# Road Lane Detection Using Edge Detection

A Python-based Digital Image Processing project that identifies approximate left and right road-lane boundaries in road images and videos using classical computer vision.

> **Academic/demo use only.** This project is not an autonomous-driving, driver-assistance, or road-safety system.

## Project overview

The application accepts a road image or video, applies a sequence of image-processing operations, estimates lane boundaries, and displays a green overlay. The image workflow also exposes intermediate stages so the processing can be studied and demonstrated.

### Main features

- Image input: JPG, JPEG and PNG.
- Video input: MP4, AVI and MOV; processes frames and exports an MP4.
- Configurable Canny thresholds, Gaussian kernel, ROI position and Hough parameters.
- Intermediate views: grayscale, blurred image, Canny edges, ROI mask and masked edges.
- Three honest outcomes: both lane boundaries, one boundary, or no clear boundary.
- Download processed image and video.
- Robust slope/intercept outlier filtering for candidate line segments.\n- Automated tests for core image processing, outlier filtering and parameter validation.

## Technology

| Technology | Purpose |
|---|---|
| Python 3.10+ | Application language |
| OpenCV | Image processing, Hough transform and video I/O |
| NumPy | Image arrays and numerical calculations |
| Streamlit | Interactive web interface |
| pytest | Automated tests |

## Project structure

```text
Road-Lane-Detection/
├── app.py
├── lane_detection.py
├── requirements.txt
├── README.md
├── REPORT.md
├── .gitignore
├── .github/
│   └── workflows/
│       └── tests.yml
├── assets/
│   └── README.md
├── docs/
│   └── README.md
├── output/
│   └── .gitkeep
└── tests/
    └── test_lane_detection.py
```

The report draft is intentionally kept separate from this implementation update. Editable DOCX and PPTX deliverables can be prepared later using verified personal details and genuine screenshots/results.

## Setup on Windows (PowerShell)

Open the repository folder in VS Code, then run:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, run this only in the current terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

If the `py -3.10` launcher is unavailable, use an installed supported Python version with `python -m venv .venv`. The project has been configured for Python 3.10 and newer; a recent Python release is recommended.

## Run the application

```powershell
python -m streamlit run app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`). Open it in your browser.

### Image workflow

1. Open **Image detection** and upload a road image.
2. Adjust settings in the sidebar if necessary.
3. Select **Detect lanes in image**.
4. Review the original image, result and intermediate stages.
5. Download the processed image if required.

### Video workflow

1. Open **Video detection** and upload a supported video.
2. Select **Process video**.
3. Wait for frame-by-frame processing to finish.
4. Preview and download the generated MP4.

## Image-processing methodology

1. **Input validation:** accepts grayscale, BGR or BGRA uint8 images and converts them to BGR.
2. **Grayscale conversion:** reduces the colour image to one intensity channel.
3. **Gaussian smoothing:** uses a configurable odd-sized Gaussian kernel (default 5×5) to suppress small noise.
4. **Canny edge detection:** default lower and upper thresholds are 50 and 150.
5. **Region of Interest (ROI):** applies a trapezoidal mask to focus on the likely road region.
6. **Probabilistic Hough transform:** `cv2.HoughLinesP` extracts candidate line segments from the masked edge image.
7. **Lane classification and fitting:** segments are filtered by slope; negative-slope candidates are grouped as left and positive-slope candidates as right. A median/MAD-based outlier filter reduces the influence of unrelated segments, then segment lengths weight the representative line fit. The fitted lines are extrapolated through the selected road region.
8. **Overlay and status:** fitted boundaries are drawn in green and blended with the original image. The status reflects whether zero, one or two boundaries were fitted.

### Default parameters

| Parameter | Default | Meaning |
|---|---:|---|
| Canny lower threshold | 50 | Lower hysteresis threshold |
| Canny upper threshold | 150 | Upper hysteresis threshold |
| Gaussian kernel | 5×5 | Smoothing window |
| ROI top fraction | 0.58 | Vertical position of trapezoid top |
| Hough threshold | 30 | Minimum accumulator votes |
| Minimum line length | 35 px | Minimum accepted Hough segment |
| Maximum line gap | 100 px | Maximum gap joined between segments |

## Run tests

```powershell
python -m pytest -q
```

The test suite uses generated synthetic images and does not require you to download a dataset. It checks output dimensions and intermediate stages, grayscale/BGRA input, invalid images and configuration values, ROI geometry, honest empty-frame status, and invalid video inputs. A passing unit test does not establish real-world detection accuracy. Record actual test output and screenshots from your own machine in the academic submission.

## Troubleshooting

- If `pytest` or `streamlit` is not recognised in PowerShell, use the module commands shown above: `python -m pytest -q` and `python -m streamlit run app.py`.
- If a virtual environment is active, confirm that `python --version` and `python -m pip --version` point to that environment.
- If a video cannot be opened or exported, try MP4 and check that the local OpenCV build supports the input/output codecs.
- If no lane is detected, try a clear forward-facing road image and adjust the ROI and Canny/Hough settings. A no-detection result is a valid outcome.

## Limitations

- The algorithm assumes visible lane markings and a reasonably forward-facing camera.
- Shadows, glare, worn markings, road repairs, curves, intersections, rain, night scenes and unusual camera angles may cause missed or incorrect lines.
- The fixed trapezoidal ROI may need adjustment for different camera positions.
- Slope-based straight-line fitting does not model curved lanes or complex road geometry. Robust outlier filtering reduces some false candidates but does not guarantee lane accuracy.
- Video processing is frame-by-frame and does not use temporal tracking or smoothing.
- No labelled dataset evaluation or safety validation is included.

## Future enhancements

- Curved-lane fitting with polynomial models.
- Perspective transformation / bird's-eye view.
- Temporal smoothing and tracking between frames.
- Adaptive ROI and lighting compensation.
- Evaluation against a labelled road-lane dataset using suitable metrics.
- Optional deep-learning comparison, clearly separated from the classical pipeline.

## Academic integrity note

Do not insert invented accuracy percentages, dataset results, screenshots, hardware specifications, or claims that tests were run when they were not. Update `REPORT.md` with your actual name, roll number, institution, supervisor, execution environment, screenshots and observed results.
