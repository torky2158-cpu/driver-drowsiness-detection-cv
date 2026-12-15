# Driver Drowsiness Detection Using Computer Vision

A real-time **Computer Vision system** designed to monitor drivers through a webcam or video file, detecting signs of drowsiness, yawning, and fatigue. The system displays live measurements and driver status while triggering audio alerts when necessary.

The project provides two detection modes:

- **Pure Computer Vision (`main.py`):** Uses MediaPipe Face Landmarker, geometric ratios, morphological operations, contour analysis, and temporal rules with automatic per-driver calibration. No model training is required.
- **Hybrid CV + CNN (`main_cnn.py`):** Combines the Computer Vision pipeline with a trained MobileNetV3-Small classifier to improve detection performance through calibrated predictions.

---

## Problem Definition

Driver drowsiness reduces reaction time and situational awareness, increasing the risk of road accidents.

The goal of this project is to detect early signs of driver fatigue and provide timely audio alerts.

**Input:**
- Live webcam feed.
- Recorded video files.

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
- Audio alerts when drowsiness or yawning is detected.

---

## Features

- **Eye Closure Detection:** Uses EAR with individual driver calibration.
- **Yawn Detection:** Combines MAR and mouth opening area.
- **Fatigue Monitoring:** Tracks PERCLOS and yawn frequency.
- **Automatic Night Mode:** Uses Gamma Correction and CLAHE to improve visibility in low-light conditions.
- **Glasses Glare Handling:** Uses masking and inpainting to reduce reflections around the eyes.
- **Per-Driver Calibration:** Adapts detection thresholds to individual drivers.
- **Real-Time Processing:** Runs the Computer Vision pipeline on CPU.
- **Audio Alerts:** Non-blocking sound notifications on Windows.
- **Hybrid Detection:** Combines traditional Computer Vision techniques with MobileNetV3-Small.

---

## How It Works

The system processes each frame through the following pipeline:

1. **Image Enhancement:** Measures brightness and applies Gamma Correction and CLAHE when needed.
2. **Glare Reduction:** Detects and reduces small reflections around the eyes.
3. **Facial Landmark Detection:** Extracts facial landmarks using MediaPipe.
4. **Region Extraction:** Builds Convex Hulls around the eyes and mouth.
5. **Mouth Segmentation:** Applies thresholding, morphological operations, and contour analysis.
6. **Feature Extraction:** Calculates EAR, MAR, and mouth opening area.
7. **Temporal Analysis:** Tracks eye closure duration, yawning frequency, and PERCLOS.
8. **Decision & Alert:** Classifies the driver's state and triggers an audio alert when necessary.

### Detection Rules

| Condition | Detection Rule |
|---|---|
| **Drowsy** | Eyes remain closed for 1.5 seconds or more. |
| **Yawn** | Mouth remains widely open for 1.2 seconds or more. |
| **Fatigue** | 3 yawns within 2 minutes, or PERCLOS ≥ 25% over the last minute. |

### Driver Calibration

During the first **4 seconds** of operation, the system establishes a baseline for the driver's normal open-eye EAR.

- The eye-closure threshold is set to 75% of the driver's typical open-eye EAR.
- In hybrid mode, the CNN drowsiness score is also calibrated to reduce false detections caused by normal posture differences.
- Pressing `c` allows the driver to recalibrate at any time.

---

## Computer Vision Techniques

| Technique | Application |
|---|---|
| Gamma Correction & CLAHE | Low-light image enhancement |
| HSV Masking & Inpainting | Glasses glare reduction |
| MediaPipe Face Landmarker | Facial landmark detection |
| Convex Hull | Eye and mouth region extraction |
| Otsu Thresholding | Mouth opening segmentation |
| Morphological Operations | Image segmentation refinement |
| Contour Analysis | Mouth opening area measurement |
| EAR, MAR & PERCLOS | Drowsiness and fatigue detection |
| MobileNetV3-Small | CNN-based classification |
| Freeman Chain Code | Debug visualization |

---

## Dataset & Preprocessing

### Dataset

The project uses the **NTHU Driver Drowsiness Detection (NTHU-DDD)** dataset from the Computer Vision Lab at National Tsing Hua University.

**Dataset Source:** [NTHU-DDD on Kaggle](https://www.kaggle.com/datasets/ikhlaselhamly/nthu-ddd/data)

The prepared dataset contains approximately 18,000 samples:

| Split | Samples |
|---|---:|
| Training | 10,025 |
| Validation | 5,939 |
| Testing | 1,825 |

The dataset includes:
- Drivers with and without glasses.
- Yawning.
- Slow blinking with head nodding.
- Normal driving behavior.

### Subject-Wise Split

To evaluate generalization to unseen drivers, the dataset is split by subject.

- Test subject: `006`.
- The test subject is excluded from training.

### Preprocessing Pipeline

- Brightness detection and low-light enhancement.
- Glasses glare reduction.
- Face detection and cropping.
- Image resizing to 192×192 and then 160×160.
- Image normalization.
- Training-only data augmentation:
  - Random cropping.
  - Horizontal flipping.
  - Rotation.
  - Perspective transformation.
  - Color jitter.
  - Gaussian blur.

---

## Results & Evaluation

The models were evaluated on **1,825 test frames from unseen subject `006`**.

### Performance Comparison

| Method | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| CV Only | 0.671 | 0.599 | 0.433 | 0.502 |
| CNN Only | 0.706 | 0.844 | 0.286 | 0.427 |
| CV + CNN | 0.724 | 0.703 | 0.487 | 0.576 |
| CV Only (Calibrated) | 0.702 | 0.593 | 0.710 | 0.646 |
| CNN Only (Calibrated) | 0.707 | 0.834 | 0.294 | 0.435 |
| **CV + CNN (Calibrated)** | **0.765** | **0.760** | **0.569** | **0.650** |

### Best Performing Approach

The **Calibrated CV + CNN** approach achieved the best overall performance:

| Metric | Score |
|---|---:|
| Accuracy | **76.5%** |
| Precision | **76.0%** |
| Recall | **56.9%** |
| F1-Score | **0.650** |

Calibration improved the combined model's overall performance, achieving a better balance between precision and recall.

### Confusion Matrices

Confusion matrix visualizations are available in the `outputs/` directory.

The best-performing model's confusion matrix:

`outputs/confusion_CV_CNN_calibrated.png`

---

## Discussion

### Strengths

- Pure Computer Vision mode requires no model training.
- Real-time processing on CPU.
- Automatic adaptation to individual drivers.
- Supports different facial features and camera positions.
- Low-light image enhancement.
- Glasses glare reduction.
- Combines multiple visual indicators for fatigue detection.

### Limitations

- Detection accuracy depends on facial landmark quality.
- Strong reflections may completely obscure the eyes.
- Very dark environments may require an infrared camera.
- Simulated drowsiness in NTHU-DDD may differ from real-world fatigue.
- Cross-subject domain shift affects standalone CNN recall, which remains relatively conservative (0.286–0.294) on unseen subject `006`.

### Future Improvements

- Integrate head pose estimation to detect head nodding.
- Support infrared cameras for night driving.
- Train on larger and more diverse datasets.
- Implement temporal models such as LSTM to analyze EAR and MAR sequences.

---

## Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/torky2158-cpu/driver-drowsiness-detection-cv.git
cd driver-drowsiness-detection-cv
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the System

**Pure Computer Vision Mode:**

```bash
python main.py
```

**Hybrid CV + CNN Mode:**

```bash
python main_cnn.py
```

The hybrid mode requires the trained model:

`outputs/best_model.pt`

The MediaPipe Face Landmarker model is downloaded automatically on the first run.

**Calibration:** Look directly at the camera with your eyes open during the first 4 seconds.

**Controls:**

| Key | Action |
|---|---|
| `q` | Quit |
| `c` | Recalibrate |
| `d` | Toggle debug view |

---

## Project Structure

```text
driver-drowsiness-detection-cv/
│
├── main.py
├── main_cnn.py
├── vision.py
├── train.py
│
├── outputs/
│   ├── best_model.pt
│   ├── comparison.csv
│   ├── thresholds.json
│   └── confusion_*.png
│
├── models/
│
├── requirements.txt
├── requirements-train.txt
└── README.md
```

---

## Acknowledgements

- **NTHU Driver Drowsiness Detection Dataset:** Computer Vision Lab, National Tsing Hua University.
- **MediaPipe:** For real-time facial landmark detection.
