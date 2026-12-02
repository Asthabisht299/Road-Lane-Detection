# PROJECT REPORT
## ROAD LANE DETECTION USING EDGE DETECTION

**Digital Image Processing — B.Tech Computer Science and Engineering**

> This is an editable report draft. Replace every bracketed field and insert genuine screenshots and measured results from your own execution. Do not submit placeholder values as facts.

## Title Page

**Project Title:** Road Lane Detection Using Edge Detection  
**Submitted by:** [Student Name]  
**Roll Number:** [Roll Number]  
**Programme:** B.Tech Computer Science and Engineering  
**Department:** [Department Name]  
**Institution:** [University / College Name]  
**Submitted to:** [Supervisor / Faculty Name]  
**Academic Session:** [Academic Year]

## Certificate

This is to certify that the project entitled **“Road Lane Detection Using Edge Detection”** is a work submitted by **[Student Name]**, bearing roll number **[Roll Number]**, in partial fulfilment of the requirements of the B.Tech Computer Science and Engineering programme at **[Institution Name]** during **[Academic Session]**.

Supervisor signature: ____________________  
Head of Department: ____________________  
Date: ____________________

## Declaration

I, **[Student Name]**, declare that this project report titled “Road Lane Detection Using Edge Detection” is my academic work carried out under the guidance of **[Supervisor Name]**. Sources and tools used have been acknowledged. The implementation observations and results reported here are based on the actual execution of the project.

Signature: ____________________  
Date: ____________________

## Acknowledgement

I express my sincere gratitude to **[Supervisor Name]**, **[Department Name]**, and **[Institution Name]** for their guidance and support. I also acknowledge the developers and maintainers of Python, OpenCV, NumPy, Streamlit and pytest, whose software made this implementation possible.

## Abstract

Road lane detection is a computer-vision task that estimates lane boundaries from road-scene images or video. This project implements a classical Digital Image Processing pipeline using Python and OpenCV. The input is converted to grayscale, smoothed with a Gaussian filter, processed using Canny edge detection, restricted to a trapezoidal Region of Interest (ROI), and analysed with the Probabilistic Hough Line Transform. Candidate segments are grouped by slope into left and right lane candidates; length-weighted fitting estimates representative straight boundaries. The estimated lines are drawn in green over the source frame. A Streamlit interface supports image and video uploads, parameter adjustment, intermediate-stage inspection and result downloads. The system reports whether both, one or no clear lane boundaries were detected. Actual performance depends on image quality, camera geometry, lighting and lane-marking visibility; quantitative accuracy is not claimed without a labelled evaluation dataset.

**Keywords:** Digital Image Processing, OpenCV, Canny Edge Detection, Region of Interest, Hough Transform, Lane Detection, Streamlit.

## Table of Contents

1. Introduction
2. Problem Statement
3. Aim and Objectives
4. Scope of the Project
5. Background and Related Concepts
6. Existing Approach
7. Proposed System
8. System Requirements
9. System Architecture
10. Methodology
11. Algorithms and Techniques
12. Implementation Details
13. User Interface
14. Testing Strategy
15. Results and Observations
16. Discussion
17. Limitations
18. Applications
19. Future Scope
20. Conclusion
21. References
22. Appendix A — Execution Instructions
23. Appendix B — Screenshots to Insert
24. Appendix C — Student and Project Details

## 1. Introduction

Lane detection is an important perception task in road-scene analysis. It involves identifying visible markings or boundaries that indicate the approximate path of a road lane. Digital image processing techniques can extract useful geometric information from camera images by analysing intensity changes and line structures.

This project demonstrates a classical approach. It is designed as an educational implementation of filtering, edge detection, masking and line detection rather than a production vehicle system.

## 2. Problem Statement

Given a road image or video frame, identify approximate left and right lane boundaries when visible. The system should reduce irrelevant image detail, focus on a likely road region, detect candidate line segments and provide a visual overlay. It should also communicate when only one or no lane boundary can be estimated rather than presenting an unsupported detection.

## 3. Aim and Objectives

**Aim:** To implement a road-lane detection demonstration using classical image-processing methods.

**Objectives:**
- Accept road images and videos.
- Convert images to grayscale.
- Reduce noise using Gaussian smoothing.
- Detect edges using Canny.
- Apply a trapezoidal Region of Interest.
- Extract candidate line segments using HoughLinesP.
- Classify and fit left/right lane candidates.
- Visualise detected lines and intermediate stages.
- Provide an interactive interface and downloadable output.
- Test important processing and validation behaviour.

## 4. Scope of the Project

The project covers straight-line lane-boundary estimation in images and frame-by-frame video processing. It includes a configurable interface and basic automated tests. It does not include vehicle control, obstacle detection, lane departure warnings, deep-learning inference, temporal tracking, road-safety certification or a measured accuracy guarantee.

## 5. Background and Related Concepts

Digital images are represented as arrays of pixel values. Colour images commonly contain blue, green and red channels. Grayscale conversion maps colour information to a single intensity channel, simplifying subsequent processing.

Gaussian filtering smooths local intensity variations. Edge detection identifies locations with strong intensity gradients. The Canny method combines gradient estimation, non-maximum suppression and threshold-based edge tracking. A Region of Interest mask suppresses pixels outside a selected polygon. The Hough transform maps image-space line evidence into parameter space, allowing line structures to be detected from edge pixels.

## 6. Existing Approach

A simple manual inspection of road images is subjective and does not provide repeatable processing. Basic edge detection alone can return edges from buildings, vehicles, trees and road texture. A geometric ROI and line-extraction stage can reduce some of this irrelevant evidence. The classical method remains sensitive to scene conditions and assumptions.

## 7. Proposed System

The proposed system uses a sequential image-processing pipeline. It receives an image, validates the input, produces intermediate stages, estimates lane boundaries and blends the detected lines into the original image. Video input is decoded into frames, processed using the same image function, and encoded as an MP4 output.

## 8. System Requirements

**Software:** Python 3.10 or later, OpenCV, NumPy, Streamlit and pytest.  
**Development environment:** [Operating system and version], [IDE/editor].  
**Hardware used:** [Processor], [RAM], [GPU if applicable].  
**Input formats:** JPG, JPEG, PNG, MP4, AVI and MOV (subject to installed OpenCV codec support).  
**Output:** Processed image and MP4 video.

Record the actual environment used; do not infer hardware details from this template.

## 9. System Architecture

The system consists of four logical parts:

1. **Input layer:** Streamlit file upload and parameter controls.
2. **Processing layer:** validation, grayscale, blur, Canny, ROI and Hough transform.
3. **Estimation layer:** slope filtering, left/right grouping, weighted fitting and extrapolation.
4. **Output layer:** green overlay, detection status, intermediate visualisations and downloads.

## 10. Methodology

### 10.1 Input validation

The processing function accepts uint8 grayscale, BGR or BGRA images. Invalid or empty inputs are rejected with a clear error.

### 10.2 Grayscale conversion

The BGR input is converted into a single-channel grayscale image. This reduces the amount of data used in edge analysis.

### 10.3 Gaussian smoothing

A Gaussian kernel is applied to reduce small noise and texture variations. The default kernel size is 5×5 and the interface allows other odd kernel sizes.

### 10.4 Canny edge detection

Canny edge detection is applied with default lower and upper thresholds of 50 and 150. These values are configurable.

### 10.5 Region of Interest

A trapezoidal mask covers a selected lower-central part of the image. Pixels outside the mask are removed from the edge image. The vertical location of the top of the trapezoid is configurable.

### 10.6 Probabilistic Hough Line Transform

The HoughLinesP method extracts line segments from the ROI edge image. The threshold, minimum line length and maximum gap can be adjusted.

### 10.7 Lane classification and fitting

Segments with near-horizontal or implausibly steep slopes are discarded. Negative-slope segments are treated as left-lane candidates and positive-slope segments as right-lane candidates. Candidate slopes and intercepts are averaged with segment length as the weight. The fitted lines are extrapolated through the selected vertical road region.

### 10.8 Overlay

The estimated boundaries are drawn in green on a separate image layer and blended with the original image. The result status indicates whether zero, one or two boundaries were estimated.

## 11. Algorithms and Techniques

**Gaussian filter:** A weighted neighbourhood average that smooths high-frequency image variation.

**Canny edge detection:** Detects strong intensity transitions through gradient estimation, non-maximum suppression and threshold-based edge linking.

**ROI masking:** A binary mask limits processing to a polygon selected to approximate the road area.

**Probabilistic Hough transform:** Detects finite line segments from edge pixels using votes in line-parameter space.

**Length-weighted fitting:** Gives longer candidate segments more influence when estimating a representative lane line. This is a heuristic and does not guarantee that all candidates belong to a true lane marking.

## 12. Implementation Details

The core implementation is in `lane_detection.py`. The `LaneConfig` data class stores processing parameters and validates them. `make_roi_mask` creates the trapezoidal mask. `process_image` returns intermediate images, fitted lane coordinates, lane count and status. `process_video` reads frames, applies `process_image` to each frame and writes the resulting video.

The Streamlit application is in `app.py`. It provides separate image and video workflows, parameter controls, intermediate-stage previews and download controls.

## 13. User Interface

The interface contains three sections: image detection, video detection and an explanation of the processing pipeline. The sidebar contains controls for Canny thresholds, Gaussian kernel, ROI position and Hough parameters.

**Insert actual application screenshots in Appendix B.**

## 14. Testing Strategy

Automated tests are provided in `tests/test_lane_detection.py`. They cover:
- Output and intermediate-stage dimensions.
- Grayscale input support.
- Invalid empty input.
- Invalid Canny threshold ordering.
- Invalid even Gaussian kernel.
- ROI mask dimensions and binary values.
- Detection status vocabulary and lane count range.

Run tests using `pytest -q`. Add the actual terminal output and date to the report. Unit tests do not replace evaluation on a representative labelled dataset.

## 15. Results and Observations

**This section must be completed after running the application.**

Test environment: [Operating system, Python version, OpenCV version, CPU/RAM]  
Test images/videos: [Describe the actual files and their source/licence]  
Test date: [Date]  
Command used: [Command]  
Test result: [Paste actual pytest output]

| Test case | Input | Observed output | Notes |
|---|---|---|---|
| Clear lane markings | [File name] | [Observation] | [Notes] |
| One visible boundary | [File name] | [Observation] | [Notes] |
| Poor lighting / shadows | [File name] | [Observation] | [Notes] |
| Video sample | [File name] | [Frames processed / observation] | [Notes] |

Do not add fabricated accuracy, precision, recall, processing speed or success rates. Such metrics require a defined dataset, ground-truth annotations and a documented evaluation procedure.

## 16. Discussion

The classical pipeline is understandable and exposes the contribution of each image-processing stage. The ROI can reduce irrelevant edges, while the Hough transform provides candidate straight segments. However, slope-based grouping and a fixed trapezoid make assumptions about camera position and road geometry. The output is therefore an estimate, not a semantic understanding of the road.

## 17. Limitations

- Curved lanes are not represented by the straight-line fitting model.
- Shadows, glare, rain, low light and worn lane markings can reduce edge quality.
- Road repairs and other linear objects can be mistaken for lane candidates.
- A fixed ROI may not fit every camera position.
- Frame-by-frame video processing has no temporal tracking.
- Codec availability can vary across systems.
- No benchmark accuracy or safety certification is provided.

## 18. Applications

The techniques demonstrated are relevant to introductory computer-vision education, image-processing laboratory exercises, road-scene analysis prototypes and demonstrations of edge and line detection. This project should not be used to control a vehicle.

## 19. Future Scope

Potential extensions include polynomial curve fitting, perspective transformation, adaptive ROI selection, temporal smoothing, lane tracking, illumination compensation and evaluation on a licensed annotated road-scene dataset.

## 20. Conclusion

The project demonstrates a complete classical image-processing workflow for approximate road-lane boundary detection. It combines grayscale conversion, Gaussian smoothing, Canny edge detection, ROI masking and the Probabilistic Hough Line Transform. A Streamlit interface makes the pipeline accessible for image and video experiments. The method is suitable as an educational prototype, while its assumptions and limitations mean that it is not suitable for safety-critical use.

## 21. References

1. OpenCV Documentation, Image Processing: https://docs.opencv.org/
2. OpenCV Documentation, Hough Line Transform: https://docs.opencv.org/4.x/d9/db0/tutorial_hough_lines.html
3. OpenCV Documentation, Canny Edge Detection: https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html
4. NumPy Documentation: https://numpy.org/doc/
5. Streamlit Documentation: https://docs.streamlit.io/
6. pytest Documentation: https://docs.pytest.org/

## 22. Appendix A — Execution Instructions

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Run automated tests:

```powershell
pytest -q
```

## 23. Appendix B — Screenshots to Insert

Add original screenshots captured from your own execution:
- B.1 Application home page.
- B.2 Image upload and original image.
- B.3 Grayscale and Gaussian blur stages.
- B.4 Canny edge and ROI mask stages.
- B.5 Final lane overlay with status.
- B.6 Video processing and output preview.
- B.7 Terminal showing actual test results.

Use captions that describe what is visible. Do not use illustrative screenshots as if they were measured results.

## 24. Appendix C — Student and Project Details

Student name: [Enter name]  
Roll number: [Enter roll number]  
Course / semester: [Enter details]  
Department: [Enter department]  
Institution: [Enter institution]  
Supervisor: [Enter supervisor]  
Academic session: [Enter session]  
Project repository: https://github.com/Asthabisht299/Road-Lane-Detection
