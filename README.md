# Driver Drowsiness Detection using Computer Vision

A real-time Computer Vision system that monitors a driver through a webcam or video file to detect eye closure, yawning, and fatigue patterns, displaying live status and metrics on screen and triggering a non-blocking audio alarm on Windows.

The system provides two operating modes: a pure Computer Vision mode (`main.py`) that requires no training and relies on MediaPipe Face Landmarker landmarks with geometric ratios, morphological/contour analysis, per-driver calibration, and temporal rules, and a hybrid mode (`main_cnn.py`) that integrates a `MobileNetV3-Small` classifier (`outputs/best_model.pt`) trained via `train.py` with per-driver score calibration to mitigate posture bias.

## 1. Project Idea and Problem Definition (1 Mark)

- **Goal:** Detect driver drowsiness and fatigue early and alert the driver before a critical driving incident occurs.
- **Why It Matters:** Drowsiness slows reaction time and reduces situational awareness, making it a known cause of road accidents.
- **Input:** Live webcam feed (`--camera`) or a recorded video file (`--video`).
- **Output:** Real-time state classification (`ALERT`, `YAWNING`, `FATIGUE`, `DROWSY`) overlaid on the video frame with live measurements (`EAR`, `MAR`, mouth opening area, `PERCLOS`, yawn count) and an audible alarm when drowsiness or yawning is triggered.

## 2. Data Collection and Preprocessing (1.5 Marks)

- **Dataset Source:** NTHU Driver Drowsiness Detection (NTHU-DDD), Computer Vision Lab, National Tsing Hua University. The prepared pipeline processes 18,000 samples (`train: 10025`, `val: 5939`, `test: 1825`) across subjects with and without glasses, covering yawning, slow blinking with nodding, and normal driving. (`main.py` runs directly without needing the dataset, while `train.py` prepares the data, trains `MobileNetV3-Small`, and evaluates on unseen subjects.)
- **Subject-Wise Split:** Split by driver/subject (`Test subject: 006`) so the evaluated driver is unseen during training.
- **Preprocessing Pipeline:**
  - Frame brightness check followed by gamma correction and CLAHE for low-light frames
  - Eye-region glare masking and inpainting to reduce glasses reflections
  - Facial landmark extraction, face bounding-box cropping, resizing (`192x192` to `160x160`), and tensor normalization
  - Data augmentation applied to the training set only (random crop, horizontal flip, rotation, perspective warp, color jitter, and blur)

## 3. Implementation of Computer Vision Techniques (3 Marks)

### Pipeline Steps
1. Measure frame brightness and apply gamma correction and CLAHE in dark lighting.
2. Suppress small specular reflections/glare around the eyes using HSV masking and inpainting.
3. Extract facial landmarks using MediaPipe Face Landmarker.
4. Construct Convex Hulls for the eye and mouth regions.
5. Segment the mouth opening using thresholding, morphological operations, and contours.
6. Compute Eye Aspect Ratio (`EAR`), Mouth Aspect Ratio (`MAR`), mouth opening area, and `PERCLOS`.
7. Apply temporal decision rules, 4-second per-driver calibration, and audio/visual alerts.

### Decision Rules & Per-Driver Calibration
During the first **4 seconds** (or upon pressing `c`), the system calibrates to the driver's open-eye baseline and sets the eye-closure limit to **75%** of the driver's typical open-eye `EAR` (and calibrates the CNN drowsiness score in `main_cnn.py` so normal posture is not mistaken for drowsiness).

| State / Sign | Temporal Rule |
| :--- | :--- |
| **DROWSY** | Eyes closed (`EAR` below calibrated threshold) for **1.5 s** or more |
| **YAWNING** | Mouth wide open (`MAR` / mouth opening area) for **1.2 s** or more |
| **FATIGUE** | **3 yawns** within **2 minutes**, or **PERCLOS >= 25%** over the last **1 minute** |

### Techniques Summary

| Technique | Where It Is Used | Affects Decision |
| :--- | :--- | :--- |
| Gamma correction & CLAHE | Low-light enhancement (`vision.py`) | Yes (improved frame quality) |
| HSV masking & inpainting | Glasses glare removal around eyes (`vision.py`) | Yes (cleaner eye features) |
| MediaPipe Face Landmarker | Facial landmarks, eyes, mouth, face box | Yes |
| Convex Hull | Eye and mouth region masks (`vision.py`) | Yes |
| Otsu thresholding, morphology, contours | Mouth opening area & yawn check (`vision.py`) | Yes |
| `EAR`, `MAR`, `PERCLOS` & time rules | Eye closure, yawning, and fatigue logic | Yes |
| `MobileNetV3-Small` (`outputs/best_model.pt`) | Hybrid inference (`main_cnn.py`, trained via `train.py`) | Yes (in `main_cnn.py`) |
| Eye Otsu threshold & Freeman chain code | Debug view (`d` key) | No (visual inspection only) |

## 4. Results and Evaluation (1.5 Marks)

Evaluation was conducted per frame on unseen **Test subject `006`** (`1,825` test frames), comparing pure CV, standalone CNN, and hybrid CV + CNN with and without per-driver calibration. Full metrics are saved in `outputs/comparison.csv` and thresholds in `outputs/thresholds.json`.

| Method | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| CV only | 0.671 | 0.599 | 0.433 | 0.502 |
| CNN only | 0.706 | 0.844 | 0.286 | 0.427 |
| CV + CNN | 0.724 | 0.703 | 0.487 | 0.576 |
| CV only (calibrated) | 0.702 | 0.593 | 0.710 | 0.646 |
| CNN only (calibrated) | 0.707 | 0.834 | 0.294 | 0.435 |
| **CV + CNN (calibrated)** | **0.765** | **0.760** | **0.569** | **0.650** |

### Confusion Matrices
Generated in `outputs/`:
- `outputs/confusion_CVonly.png`
- `outputs/confusion_CVonly_calibrated.png`
- `outputs/confusion_CNNonly.png`
- `outputs/confusion_CNNonly_calibrated.png`
- `outputs/confusion_CV_CNN.png`
- `outputs/confusion_CV_CNN_calibrated.png`

### Discussion

#### Strengths
- Real-time CPU execution in the pure CV mode (`main.py`) with no training required.
- Per-driver calibration adapts to individual facial geometry, eye openness, and camera placement.
- Handles low-light conditions and glasses glare via brightness enhancement and inpainting.

#### Weaknesses
- Performance depends on reliable facial landmark detection; severe head tilt, occlusion, or strong glare can degrade landmarks.
- Extreme darkness without infrared illumination limits visible-light camera accuracy.
- Simulated drowsiness in NTHU-DDD and cross-subject domain shift keep standalone CNN recall conservative (`0.286`–`0.294`) on unseen subjects (`006`), though combining calibrated CV + CNN improves overall F1 to `0.650`.

#### Possible Improvements
- Add explicit 3D head pose estimation to track head nodding more accurately.
- Incorporate infrared (IR) camera support for pitch-dark driving environments.
- Train on larger, more diverse multi-subject driving datasets and explore temporal sequence models (such as LSTM/GRU) over `EAR`, `MAR`, and CNN embeddings.

## 5. Code Quality, Documentation, Report & Demo (Marks 5, 6, 7)

- **Code Quality & Documentation (1 Mark):** Modular structure separating shared CV logic (`vision.py`), CV-only runtime (`main.py`), hybrid CNN + CV runtime (`main_cnn.py`), and training/evaluation (`train.py`), with dependency files (`requirements.txt` and `requirements-train.txt`) and this `README.md`.
- **Written Report (1 Mark):** Accompanies this submission covering Introduction, Methodology, Results, and Conclusion.
- **Demo, Presentation & Discussion (1 Mark):** Live webcam/video demonstration using both modes (`python main.py` and `python main_cnn.py`, with `--cnn-threshold` configurable), with full walkthrough of the CV pipeline, calibration logic, and evaluation results.

## Installation

```bash
git clone [https://github.com/torky2158-cpu/driver-drowsiness-detection-cv.git](https://github.com/torky2158-cpu/driver-drowsiness-detection-cv.git)
cd driver-drowsiness-detection-cv
pip install -r requirements.txt
For training (train.py) and hybrid CNN inference (main_cnn.py):

Bash
pip install -r requirements-train.txt
Usage
Mode 1: Pure Computer Vision (main.py)
Bash
python main.py
Mode 2: Hybrid CV + CNN (main_cnn.py)
Training and evaluation pipeline (train.py) automatically uses a GPU when available (select a GPU runtime such as T4 GPU in Google Colab for faster training; otherwise it falls back to CPU). main_cnn.py runs live inference using outputs/best_model.pt and calibrates the CNN score over the initial 4-second window (or with --cnn-threshold, e.g., python main_cnn.py --cnn-threshold 0.75).

Bash
python train.py --data path/to/NTHU-DDD
python main_cnn.py
On first run, the MediaPipe Face Landmarker model is downloaded automatically. Keep your eyes open looking at the camera during the initial 4-second calibration phase.

Key	Action
q	Quit
c	Recalibrate
d	Toggle debug view (convex hulls, thresholds, chain code)
Options: --camera 1 to select another camera index, --video path/to/video.mp4 to run on a video file.

Project Structure
Plaintext
main.py                 live CV-only drowsiness detection mode with temporal rules and alarm
main_cnn.py             live hybrid CV + MobileNetV3-Small drowsiness detection mode
vision.py               shared Computer Vision preprocessing, landmarks, EAR/MAR/PERCLOS, and drawing
train.py                dataset preparation, MobileNetV3-Small training, calibration, and evaluation
outputs/                best_model.pt, comparison.csv, thresholds.json, and confusion matrix plots
models/                 local model files (if present)
requirements.txt        runtime dependencies
requirements-train.txt  training and deep learning dependencies
README.md               project documentation
Course Grading Rubric Mapping
Rubric Item	Marks	Covered In
1. Project idea and problem definition	1.0	Section 1 (Problem Definition)
2. Data collection and preprocessing	1.5	Section 2 (Data Collection and Preprocessing), train.py, vision.py
3. Implementation of Computer Vision technique(s)	3.0	Section 3 (Implementation of Computer Vision Techniques), vision.py, main.py, main_cnn.py
4. Results and evaluation	1.5	Section 4 (Results and Evaluation), outputs/
5. Code quality and documentation	1.0	Modular codebase, requirements*.txt, and this README.md
6. Written report	1.0	Submitted report (Introduction, Methodology, Results, Conclusion)
7. Demo, presentation, and discussion	1.0	Live demo (main.py / main_cnn.py) and Q&A
Total	10.0	—
Limitations
This project is developed for academic coursework and evaluation purposes and is not a certified automotive safety or ADAS product.

Acknowledgements
NTHU-DDD Dataset: Computer Vision Lab, National Tsing Hua University.

Facial Landmarks & Vision Libraries: MediaPipe, PyTorch / Torchvision, and OpenCV.
