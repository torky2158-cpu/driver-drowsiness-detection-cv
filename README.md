# 🚗 Driver Drowsiness Detection Using Computer Vision

A real-time **Computer Vision system** that monitors a driver through a webcam or video file to detect eye closure, yawning, and fatigue patterns. It displays live status and measurements on screen and triggers a non-blocking audio alarm on Windows.

The project provides two operating modes:

- **Pure Computer Vision (`main.py`):** Requires no training. Uses MediaPipe Face Landmarker, geometric ratios, morphological and contour analysis, per-driver calibration, and temporal decision rules.
- **Hybrid Computer Vision + CNN (`main_cnn.py`):** Combines the CV pipeline with a trained MobileNetV3-Small classifier (`outputs/best_model.pt`), using per-driver score calibration to reduce posture-related bias.

---

## 🎯 Problem Definition

**Goal:** Detect driver drowsiness and fatigue early and alert the driver before a potentially critical driving incident occurs.

**Why It Matters:** Drowsiness reduces reaction time and situational awareness, making it a significant risk factor for road accidents.

**Input:**
- Live webcam feed (`--camera`).
- Recorded video file (`--video`).

**Output:**
- Real-time driver state classification:
  - `ALERT`
  - `YAWNING`
  - `FATIGUE`
  - `DROWSY`
- Live measurements:
  - Eye Aspect Ratio (EAR).
  - Mouth Aspect Ratio (MAR).
  - Mouth opening area.
  - PERCLOS.
  - Yawn count.
- Audible alarm when drowsiness or yawning is detected.

---

## ✨ Features

- **Eye Closure Detection:** Uses Eye Aspect Ratio (EAR) with individual driver calibration.
- **Yawn Detection:** Combines Mouth Aspect Ratio (MAR) and mouth opening area.
- **Fatigue Monitoring:** Tracks PERCLOS and yawn frequency over time.
- **Automatic Night Mode:** Uses gamma correction and CLAHE to improve visibility in dark environments.
- **Glasses Glare Handling:** Applies masking and inpainting to reduce reflections around the eyes.
- **Per-Driver Calibration:** Adapts detection thresholds to individual drivers.
- **Non-Blocking Audio Alarm:** Triggers audio alerts on Windows without interrupting video processing.
- **Two Detection Modes:** Supports both traditional CV and hybrid CV + CNN approaches.

---

## ⚙️ How It Works

The system follows these steps:

1. Measures frame brightness and enhances the image when lighting conditions are poor.
2. Reduces small reflections around the eyes.
3. Detects facial landmarks using MediaPipe.
4. Builds Convex Hulls for the eye and mouth regions.
5. Segments the mouth opening using thresholding, morphological operations, and contour analysis.
6. Calculates EAR, MAR, and mouth opening area.
7. Applies temporal rules to classify the driver's condition.
8. Triggers an audio alarm when necessary.

### Detection Rules

| Condition | Detection Rule |
|---|---|
| **Drowsy** | Eyes remain closed for 1.5 seconds or more. |
| **Yawn** | Mouth remains widely open for 1.2 seconds or more. |
| **Fatigue** | 3 yawns within 2 minutes, or PERCLOS ≥ 25% over the last minute. |

### Driver Calibration

During the first **4 seconds** of operation (or when pressing `c`), the system calibrates itself to the driver's normal open-eye baseline.

- The eye-closure threshold is set to 75% of the driver's typical open-eye EAR.
- In hybrid mode, the CNN drowsiness score is also calibrated to reduce false detections caused by normal posture differences.

---

## 🔬 Computer Vision Techniques

| Technique | Application | Role |
|---|---|---|
| Gamma Correction & CLAHE | Night mode (`vision.py`) | Improves image visibility. |
| HSV Masking & Inpainting | Glasses glare removal (`vision.py`) | Reduces eye reflections. |
| Facial
