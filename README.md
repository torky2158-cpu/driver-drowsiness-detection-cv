Markdown# Driver Drowsiness Detection using Computer Vision

A real-time Computer Vision system that monitors a driver through a webcam or video file to detect eye closure, yawning, and fatigue patterns, displaying live status and metrics on screen and triggering a non-blocking audio alarm on Windows.

The system provides two operating modes: a pure Computer Vision mode (`main.py`) that requires no training and relies on MediaPipe Face Landmarker landmarks with geometric ratios, morphological/contour analysis, per-driver calibration, and temporal rules, and a hybrid mode (`main_cnn.py`) that integrates a `MobileNetV3-Small` classifier (`outputs/best_model.pt`) with per-driver score calibration over the first 4 seconds to mitigate posture bias.

## Problem Definition

- **Goal:** Detect driver drowsiness and fatigue early and alert the driver before a critical driving incident occurs.
- **Why It Matters:** Drowsiness slows reaction time and reduces situational awareness, making it a known cause of road accidents.
- **Input:** Live webcam feed (`--camera`) or a recorded video file (`--video`).
- **Output:** Real-time state classification (`ALERT`, `YAWNING`, `FATIGUE`, `DROWSY`) overlaid on the video frame with live measurements (`EAR`, `MAR`, mouth opening area, `PERCLOS`, yawn count) and an audible alarm when drowsiness or yawning is triggered.

## Features

- Eye closure detection with the Eye Aspect Ratio (`EAR`), calibrated for each driver
- Yawn detection with the Mouth Aspect Ratio (`MAR`) and the mouth opening area
- Fatigue tracking with `PERCLOS` and yawn frequency
- Automatic night mode (gamma correction and CLAHE)
- Glasses glare handling (masking and inpainting)
- Non-blocking audio alarm (Windows)

## How It Works

1. Measure the brightness and enhance the frame if it is dark.
2. Remove small reflections around the eyes.
3. Locate the facial landmarks (MediaPipe).
4. Build the Convex Hull of the eyes and the mouth.
5. Segment the mouth opening with thresholding, morphology and contours.
6. Compute `EAR`, `MAR` and the mouth opening area.
7. Apply the time rules and raise the alarm.

| Sign | Rule |
| :--- | :--- |
| **Drowsy** | Eyes closed for 1.5 s or more |
| **Yawn** | Mouth wide open for 1.2 s or more |
| **Fatigue** | 3 yawns in 2 minutes, or `PERCLOS` of 25% or more over the last minute |

During the first **4 seconds** (or upon pressing `c`), the system calibrates to the driver's open-eye baseline and sets the eye-closure limit to **75%** of the driver's typical open-eye `EAR` (and calibrates the CNN drowsiness score in `main_cnn.py` so normal posture is not mistaken for drowsiness).

## Computer Vision Techniques

| Technique | Where It Is Used | Affects Decision |
| :--- | :--- | :--- |
| Gamma correction and CLAHE | Night mode (`vision.py`) | Yes (better input) |
| HSV masking and inpainting | Removing glasses glare (`vision.py`) | Yes (cleaner eyes) |
| Facial landmarks | Eyes, mouth and face box | Yes |
| Convex Hull | Eye and mouth regions (`vision.py`) | Yes (region masks) |
| Otsu thresholding, morphology, contours | Mouth opening area (`vision.py`) | Yes (yawn check) |
| `EAR`, `MAR`, `PERCLOS` and time rules | Eye closure, yawning and fatigue logic | Yes |
| `MobileNetV3-Small` (`outputs/best_model.pt`) | Hybrid inference (`main_cnn.py`) | Yes (in `main_cnn.py`) |
| Otsu threshold on the eyes, Freeman chain code | Debug view (`d` key) | No (illustration only) |

## Data and Preprocessing

- **Dataset:** NTHU Driver Drowsiness Detection (NTHU-DDD), Computer Vision Lab, National Tsing Hua University. Prepared set of 18,000 samples (`train: 10025`, `val: 5939`, `test: 1825`), across subjects with and without glasses, covering yawning, slow blinking with nodding, and normal driving. (`main.py` runs directly without needing the dataset, while `train.py` prepares data and evaluates `MobileNetV3-Small` on unseen subjects.)
- **Subject-Wise Split:** Split by driver/subject (`Test subject: 006`) so the test subject is never seen during training.
- **Preprocessing:**
  - Brightness check, then gamma correction and CLAHE for dark images
  - Glare removal around the eyes
  - Face detection and cropping, resizing to 192x192 and then 160x160
  - Normalization
  - Augmentation (random crop, flip, rotation, perspective warp, color jitter, and blur), on training data only

## Results and Evaluation

Test subject: `006` (`1,825` test frames, unseen during training). Metrics are computed per frame and saved in `outputs/comparison.csv` along with thresholds in `outputs/thresholds.json`.

| Method | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| CV only | 0.671 | 0.599 | 0.433 | 0.502 |
| CNN only | 0.706 | 0.844 | 0.286 | 0.427 |
| CV + CNN | 0.724 | 0.703 | 0.487 | 0.576 |
| CV only (calibrated) | 0.702 | 0.593 | 0.710 | 0.646 |
| CNN only (calibrated) | 0.707 | 0.834 | 0.294 | 0.435 |
| **CV + CNN (calibrated)** | **0.765** | **0.760** | **0.569** | **0.650** |

### Confusion Matrices

Confusion matrix charts are saved under `outputs/` (for example, `confusion_CV_CNN_calibrated.png` for the best-performing calibrated hybrid mode).

## Discussion

### Strengths
- Needs no training in pure CV mode (`main.py`) and runs in real time on a CPU
- Calibrates to each driver, so it adapts to different faces, eye openness, and camera positions
- Handles dark cabins and glasses glare

### Weaknesses
- Depends on the quality of the facial landmarks
- Strong glare can hide the eyes completely
- Very dark cabins need an infrared camera
- Simulated drowsiness in NTHU-DDD and cross-subject domain shift keep standalone CNN recall conservative (`0.286`–`0.294`) on unseen subjects (`006`), though combining calibrated CV + CNN improves overall F1 to `0.650`

### Possible Improvements
- Add head pose estimation to detect nodding
- Use an infrared camera for night driving
- Train on a larger and more varied dataset
- Use a temporal model (for example an LSTM) over the `EAR` and `MAR` sequences

## Installation

```bash
git clone [https://github.com/torky2158-cpu/driver-drowsiness-detection-cv.git](https://github.com/torky2158-cpu/driver-drowsiness-detection-cv.git)
cd driver-drowsiness-detection-cv
pip install -r requirements.txt
UsageThe system runs in two modes:Pure Computer Vision (main.py): Uses MediaPipe landmarks, geometric ratios (EAR, MAR), mouth area/contours, PERCLOS, and 4-second per-driver calibration directly on CPU.Bashpython main.py
Hybrid CV + CNN (main_cnn.py): Combines the CV pipeline with the calibrated MobileNetV3-Small model (outputs/best_model.pt) over the initial 4-second calibration window (supports --cnn-threshold, e.g. python main_cnn.py --cnn-threshold 0.75).Bashpython main_cnn.py
The face landmark model is downloaded automatically on the first run. Look at the camera with your eyes open for the first 4 seconds to calibrate.KeyActionqQuitcRecalibratedDebug view (convex hulls, thresholds, chain code)Options: --camera 1 to choose another camera index, --video path.mp4 to run on a video file.Project StructurePlaintextmain.py                 live system (Computer Vision only) with decision rules and alarm
main_cnn.py             hybrid mode combining CV with calibrated MobileNetV3-Small
vision.py               shared Computer Vision techniques
train.py                data preparation, CNN training and evaluation
outputs/                best_model.pt, comparison.csv, thresholds.json, and confusion matrices
models/                 local model files (if present)
requirements.txt        runtime dependencies
requirements-train.txt  training dependencies
README.md               project documentation
LimitationsThis is an academic project, not a certified safety system.AcknowledgementsNTHU-DDD dataset by the Computer Vision Lab, National Tsing Hua University. Face landmarks by MediaPipe.
