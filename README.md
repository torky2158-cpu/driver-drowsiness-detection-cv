# Driver Drowsiness Detection using Computer Vision

A real-time Computer Vision system that monitors a driver through a webcam or video file to detect eye closure, yawning, and fatigue patterns, displaying live status and metrics on screen and triggering a non-blocking audio alarm on Windows.

The system provides two operating modes: a pure Computer Vision mode (`main.py`) that requires no training and relies on MediaPipe Face Landmarker landmarks with geometric ratios, morphological/contour analysis, per-driver calibration, and temporal rules, and a hybrid mode (`main_cnn.py`) that integrates a `MobileNetV3-Small` classifier (`outputs/best_model.pt`) trained via `train.py` with per-driver score calibration to mitigate posture bias.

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
| `MobileNetV3-Small` (`outputs/best_model.pt`) | Hybrid inference (`main_cnn.py`, trained via `train.py`) | Yes (in `main_cnn.py`) |
| Otsu threshold on the eyes, Freeman chain code | Debug view (`d` key) | No (illustration only) |

## Data and Preprocessing

- **Dataset:** NTHU Driver Drowsiness Detection (NTHU-DDD), Computer Vision Lab, National Tsing Hua University. Prepared set of 18,000 samples (`train: 10025`, `val: 5939`, `test: 1825`), across subjects with and without glasses, covering yawning, slow blinking with nodding, and normal driving. (`main.py` runs directly without needing the dataset, while `train.py` prepares the data, trains `MobileNetV3-Small`, and evaluates on unseen subjects.)
- **Subject-Wise Split:** Split by driver/subject (`Test subject: 006`) so the test subject is never seen during training.
- **Preprocessing:**
  - Brightness check, then gamma correction and CLAHE for dark images
  - Glare removal around the eyes
  - Face detection and cropping, resizing to 192x192 and then 160x160
  - Normalization
  - Augmentation (random crop, flip, rotation, perspective warp, color jitter, and blur), on training data only

## Operating Modes & Training

The system provides two operating modes:

- **Mode 1 — Pure Computer Vision (`main.py`):** Runs in real time on a CPU without training using MediaPipe landmarks and geometric/temporal rules.
- **Mode 2 — Hybrid CV + CNN (`main_cnn.py`):** Uses `MobileNetV3-Small` trained via `train.py` and loaded from `outputs/best_model.pt`, with per-driver calibration over the first 4 seconds so normal posture is not mistaken for drowsiness.

`train.py` automatically uses a GPU when available (select a GPU runtime such as T4 GPU in Google Colab for faster training; otherwise it falls back to CPU) and saves evaluation outputs and plots in `outputs/`.

```bash
pip install -r requirements-train.txt
python train.py --data path/to/NTHU-DDD
python main_cnn.py
