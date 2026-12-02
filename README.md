# 🚘 Road Lane Detection Using Edge Detection

<div align="center">

  <img src="https://img.shields.io/badge/Computer_Vision-Road_Lane_Detection-B19CD9?style=for-the-badge&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/Python-3.10+-E8A0BF?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-Live_App-C8B6E2?style=for-the-badge&logo=streamlit&logoColor=white"/>

  <p><i>୨୧ Exploring computer vision, detecting road boundaries, and turning pixels into possibilities. ♡</i></p>

  <a href="https://road-lane-detection-p.streamlit.app/?utm_source=chatgpt.com">
    <img src="https://img.shields.io/badge/♡_LIVE_DEMO-Explore_Project-B19CD9?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Road Lane Detection Demo"/>
  </a>

  <br/><br/>

  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:C8B6E2,50:E8A0BF,100:B19CD9&height=3" width="85%"/>

</div>

## 🌸 About the Project

**Road Lane Detection Using Edge Detection** is a B.Tech CSE Digital Image Processing project that detects approximate road-lane boundaries in images and videos using classical computer vision techniques.

Developed using Python and OpenCV, this project processes road scenes, identifies potential lane markings, and overlays detected boundaries to make road structures easier to visualize.

The application provides an interactive interface where users can upload road images or videos, explore intermediate image-processing stages, adjust detection parameters, and download processed results.

## ✨ Features

| Feature | Description |
|---|---|
| 🖼️ Image Processing | Upload JPG, JPEG, and PNG road images |
| 🎬 Video Processing | Process MP4, AVI, and MOV videos frame by frame |
| 🔍 Intermediate Stages | Inspect different image-processing stages |
| 🎨 Lane Visualization | Display detected boundaries using green overlays |
| ⚙️ Adjustable Parameters | Tune Canny thresholds, Gaussian blur, ROI, and Hough parameters |
| 📊 Detection Status | Identify both boundaries, one boundary, or no clear boundaries |
| 💾 Download Results | Download processed images and MP4 videos |

## 🛠️ Technology Stack

<div align="center">

  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white"/>
  <img src="https://img.shields.io/badge/Pillow-B19CD9?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/pytest-E8A0BF?style=for-the-badge&logo=pytest&logoColor=white"/>

</div>

- **Language:** Python 3.10+
- **Computer Vision:** OpenCV
- **Numerical Processing:** NumPy
- **Image Handling:** Pillow
- **Web Interface:** Streamlit
- **Testing:** pytest

## ⚙️ How It Works

The application follows a classical computer vision pipeline to identify approximate lane boundaries.

<div align="center">

  <img src="https://img.shields.io/badge/01-Grayscale_Conversion-C8B6E2?style=flat-square"/>
  <img src="https://img.shields.io/badge/02-Gaussian_Blur-E8A0BF?style=flat-square"/>
  <img src="https://img.shields.io/badge/03-Canny_Edge_Detection-B19CD9?style=flat-square"/>
  <img src="https://img.shields.io/badge/04-ROI_Masking-C8B6E2?style=flat-square"/>
  <img src="https://img.shields.io/badge/05-Hough_Transform-E8A0BF?style=flat-square"/>
  <img src="https://img.shields.io/badge/06-Lane_Overlay-B19CD9?style=flat-square"/>

</div>

### 🔬 Processing Pipeline

**1. Grayscale Conversion**

Converts the input image into grayscale intensity values, reducing the BGR colour channels to a single intensity channel.

**2. Gaussian Blur**

Applies Gaussian smoothing to suppress small noise and unwanted texture variations.

**3. Canny Edge Detection**

Identifies significant edges through:
- Gradient calculation.
- Non-maximum suppression.
- Double thresholding.
- Edge tracking by hysteresis.

**4. Region of Interest (ROI)**

Applies a trapezoidal mask to focus edge detection on the likely road area and ignore irrelevant regions.

**5. Hough Line Transform**

Uses `cv2.HoughLinesP()` to extract line segments. Their slopes are used to separate left and right lane candidates, while segment-length weighting helps estimate representative lane boundaries.

**6. Lane Overlay**

Blends the detected green lane lines with the original image to produce the final visualization.

## 🚀 Live Demo

<div align="center">

  <img src="https://img.shields.io/badge/INTERACTIVE_APPLICATION-Now_Available-B19CD9?style=for-the-badge&logo=streamlit&logoColor=white"/>

  <p><b>Explore the working Road Lane Detection application!</b></p>

  <a href="https://road-lane-detection-p.streamlit.app/?utm_source=chatgpt.com">
    <img src="https://img.shields.io/badge/♡_OPEN_LIVE_PROJECT-Click_Here-E8A0BF?style=for-the-badge&logo=streamlit&logoColor=white" alt="Open Live Project"/>
  </a>

  <p><i>Upload an image or video, experiment with processing parameters, and explore the results. 🌷</i></p>

</div>

## 💻 Installation and Setup

### Prerequisites

- Python 3.10 or above.
- pip package manager.
- Windows PowerShell (for the commands below).

### Step 1: Clone the Repository

```powershell
git clone <your-repository-url>
cd Road-Lane-Detection
```

### Step 2: Create a Virtual Environment

```powershell
py -3.10 -m venv .venv
```

### Step 3: Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, execute:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### Step 4: Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5: Run the Application

```powershell
streamlit run app.py
```

The application will open in your browser.

## 🧪 Testing

The project includes automated tests using `pytest`.

Run the test suite:

```powershell
pytest -q
```

### Test Coverage

- Image processing functionality.
- Output dimension validation.
- Intermediate processing stages.
- Grayscale image input.
- Invalid image data handling.
- Canny threshold validation.
- Gaussian blur kernel validation.

Video processing can also be tested by uploading a short video clip through the application.

*Note: Add actual test execution results and observations after running the tests.*

## 📂 Project Structure

```text
Road-Lane-Detection/
│
├── app.py
├── lane_detection.py
├── requirements.txt
├── README.md
├── REPORT.md
├── .gitignore
│
├── assets/
│
├── output/
│   └── .gitkeep
│
├── tests/
│   └── test_lane_detection.py
│
└── docs/
    ├── project_report.docx
    └── project_presentation.pptx
```

## ⚠️ Limitations

Although the project demonstrates classical lane detection techniques, it has certain limitations:

- Assumes reasonably visible lane markings.
- Works best with a relatively stable, forward-facing camera.
- Shadows and worn road markings may affect detection.
- Curves and intersections can reduce accuracy.
- Rain, night scenes, and unusual camera angles may produce unreliable results.

**Disclaimer:** This is an educational Digital Image Processing demonstration, not a certified driver-assistance or autonomous driving system.

## 🌱 Future Improvements

Some possible enhancements for future development include:

- Curved-lane detection and fitting.
- Temporal smoothing across video frames.
- Perspective transformation.
- Adaptive Region of Interest (ROI).
- Evaluation using labelled road-scene datasets.
- Improved detection under challenging lighting and weather conditions.

---

## 🎀 Project Note

This project was developed as part of a B.Tech Computer Science and Engineering Digital Image Processing project to understand and implement fundamental image-processing and computer-vision concepts.

<div align="center">

  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:C8B6E2,50:E8A0BF,100:B19CD9&height=3" width="85%"/>

  <br/>

  <i>୨୧ Every pixel has a story, every edge has a direction, and every project is another step forward. ♡</i>

  <br/><br/>

  <a href="https://road-lane-detection-p.streamlit.app/?utm_source=chatgpt.com">
    <img src="https://img.shields.io/badge/♡_VISIT_LIVE_DEMO-B19CD9?style=for-the-badge&logo=streamlit&logoColor=white"/>
  </a>

  <br/><br/>

  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:C8B6E2,50:E8A0BF,100:B19CD9&height=120&section=footer" width="100%" alt="Lavender and blush pink footer"/>

</div>
