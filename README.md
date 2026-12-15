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
| Facial Landmarks | Eye, mouth, and face detection | Identifies facial regions. |
| Convex Hull | Eye and mouth regions (`vision.py`) | Creates region masks. |
| Otsu Thresholding | Mouth segmentation (`vision.py`) | Separates mouth opening. |
| Morphological Operations | Image processing | Improves segmentation. |
| Contour Analysis | Mouth opening area | Supports yawn detection. |
| EAR, MAR & PERCLOS | Detection logic | Measures eye closure, yawning, and fatigue. |
| MobileNetV3-Small | Hybrid mode (`main_cnn.py`) | CNN-based classification. |
| Freeman Chain Code | Debug visualization (`d` key) | Illustrates eye contours. |

---

## 📊 Dataset & Preprocessing

### Dataset

The project uses the **NTHU Driver Drowsiness Detection (NTHU-DDD)** dataset, provided by the Computer Vision Lab at National Tsing Hua University.

The prepared dataset contains approximately 18,000 samples:

| Split | Samples |
|---|---:|
| Training | 10,025 |
| Validation | 5,939 |
| Testing | 1,825 |

The dataset covers multiple driving conditions, including:

- Drivers with and without glasses.
- Yawning.
- Slow blinking with head nodding.
- Normal driving behavior.

**Note:** The pure CV mode (`main.py`) runs without requiring the dataset. The dataset is used by `train.py` to prepare data and train/evaluate the MobileNetV3-Small model.

### Subject-Wise Split

The dataset is split by driver/subject to evaluate generalization to unseen individuals.

- Test subject: `006`
- The test subject is excluded from the training process.

### Preprocessing Pipeline

1. Brightness detection.
2. Gamma correction and CLAHE for dark images.
3. Glare reduction around the eyes.
4. Face detection and cropping.
5. Image resizing to 192×192 and then 160×160.
6. Image normalization.
7. Training-only data augmentation:
   - Random cropping.
   - Horizontal flipping.
   - Rotation.
   - Perspective transformation.
   - Color jitter.
   - Gaussian blur.

---

## 📈 Results & Evaluation

The models were evaluated on **1,825 test frames from unseen subject `006`**.

Evaluation metrics are calculated per frame and saved in:

- `outputs/comparison.csv`
- `outputs/thresholds.json`

### Performance Comparison

| Method | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| CV Only | 0.671 | 0.599 | 0.433 | 0.502 |
| CNN Only | 0.706 | 0.844 | 0.286 | 0.427 |
| CV + CNN | 0.724 | 0.703 | 0.487 | 0.576 |
| CV Only (Calibrated) | 0.702 | 0.593 | 0.710 | 0.646 |
| CNN Only (Calibrated) | 0.707 | 0.834 | 0.294 | 0.435 |
| **CV + CNN (Calibrated)** | **0.765** | **0.760** | **0.569** | **0.650** |

### Best Performing Model

The **Calibrated CV + CNN** approach achieved the best overall results:

- Accuracy: **76.5%**
- Precision: **76.0%**
- Recall: **56.9%**
- F1-Score: **0.650**

Calibration improved the combined model's ability to detect drowsiness while maintaining a balance between precision and recall.

### Confusion Matrices

Confusion matrix visualizations are saved in the `outputs/` directory.

Example:

`outputs/confusion_CV_CNN_calibrated.png`

---

## 💡 Discussion

### Strengths

- Pure CV mode requires no model training.
- Runs in real time on a CPU.
- Adapts to individual drivers through automatic calibration.
- Handles different facial features and camera positions.
- Includes image enhancement for dark environments.
- Reduces glasses glare around the eyes.
- Combines multiple detection signals instead of relying on a single measurement.

### Limitations

- Detection accuracy depends on facial landmark quality.
- Strong reflections may completely obscure the eyes.
- Very dark cabins may require an infrared camera.
- Simulated drowsiness in NTHU-DDD may differ from real-world fatigue.
- Cross-subject domain shift affects CNN performance. Standalone CNN recall remains relatively conservative (0.286–0.294) on unseen subject `006`.

Despite these limitations, combining calibrated CV and CNN techniques improves the overall F1-score to 0.650.

### Future Improvements

- Add head pose estimation to detect head nodding.
- Integrate an infrared camera for night driving.
- Train on a larger and more diverse dataset.
- Implement a temporal model such as LSTM to analyze EAR and MAR sequences over time.

---

## 🛠️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/torky2158-cpu/driver-drowsiness-detection-cv.git

cd driver-drowsiness-detection-cv
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

For training dependencies:

```bash
pip install -r requirements-train.txt
```

---

## ▶️ Usage

The system supports two operating modes.

### 1. Pure Computer Vision Mode

Run:

```bash
python main.py
```

This mode uses:

- MediaPipe Face Landmarker.
- EAR and MAR geometric measurements.
- Mouth area and contour analysis.
- PERCLOS tracking.
- Per-driver calibration.
- Temporal detection rules.

No CNN model or training dataset is required.

### 2. Hybrid CV + CNN Mode

Run:

```bash
python main_cnn.py
```

This mode combines the Computer Vision pipeline with the trained MobileNetV3-Small classifier.

You can adjust the CNN threshold:

```bash
python main_cnn.py --cnn-threshold 0.75
```

**Note:** The trained model must be available at:

`outputs/best_model.pt`

### Command-Line Options

| Argument | Description |
|---|---|
| `--camera 1` | Selects a different webcam index. |
| `--video path.mp4` | Processes a recorded video file. |
| `--cnn-threshold 0.75` | Adjusts the CNN detection threshold in hybrid mode. |

### Controls

| Key | Action |
|---|---|
| `q` | Quit the application. |
| `c` | Recalibrate the system. |
| `d` | Toggle the debug view. |

The debug view displays Convex Hulls, detection thresholds, and contour-related visualizations.

**First Run:** The MediaPipe Face Landmarker model is downloaded automatically. Look directly at the camera with your eyes open during the first 4 seconds to complete calibration.

---

## 📁 Project Structure

```text
driver-drowsiness-detection-cv/
│
├── main.py                  # Pure Computer Vision system
├── main_cnn.py              # Hybrid CV + CNN system
├── vision.py                # Shared Computer Vision techniques
├── train.py                 # Data preparation and CNN training
│
├── outputs/
│   ├── best_model.pt        # Trained MobileNetV3-Small model
│   ├── comparison.csv       # Evaluation results
│   ├── thresholds.json      # Detection thresholds
│   └── confusion_*.png      # Confusion matrices
│
├── models/                  # Local model files (if present)
│
├── requirements.txt         # Runtime dependencies
├── requirements-train.txt   # Training dependencies
└── README.md                # Project documentation
```

---

## ⚠️ Limitations & Disclaimer

This project was developed for **academic and educational purposes**.

It is not a certified automotive safety system and should not be used as a replacement for professional driver-monitoring or vehicle safety systems.

---

## 🙏 Acknowledgements

- **NTHU Driver Drowsiness Detection Dataset (NTHU-DDD):** Computer Vision Lab, National Tsing Hua University.
- **MediaPipe:** For real-time facial landmark detection.

---
