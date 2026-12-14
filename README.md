# Driver Drowsiness Detection using Computer Vision

A real-time system that watches the driver through a webcam, detects eye closure, yawning and fatigue patterns, and sounds an alarm.

**The recommended mode is pure Computer Vision (`main.py`), with no training required.** Facial landmarks come from the pretrained MediaPipe Face Landmarker; the drowsiness decision is made with geometric measurements and time-based rules.

## Features

- Eye closure detection with the Eye Aspect Ratio (EAR), calibrated for each driver
- Yawn detection with the Mouth Aspect Ratio (MAR) and the mouth opening area
- Fatigue tracking with PERCLOS and yawn frequency
- Automatic night mode (gamma correction + CLAHE)
- Glasses glare handling (masking + inpainting)
- Audio alarm (Windows)

## How it works

1. Measure the brightness and enhance the frame if it is dark.
2. Remove small reflections around the eyes.
3. Locate the facial landmarks.
4. Build the Convex Hull of the eyes and mouth.
5. Segment the mouth opening with thresholding, morphology and contours.
6. Compute EAR, MAR and mouth area.
7. Apply the time rules and raise the alarm.

| Sign | Rule |
|---|---|
| Drowsy | Eyes closed for 1.5 s or more |
| Yawn | Mouth wide open for 1.2 s or more |
| Fatigue | 3 yawns in 2 minutes, or PERCLOS of 25% or more over the last minute |

Otsu thresholding of the eyes and the Freeman chain code of the mouth contour are shown in the debug view for illustration. They do not affect the decision.

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/driver-drowsiness-detection-cv.git
cd driver-drowsiness-detection-cv
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

The face landmark model is downloaded automatically on the first run. Look at the camera with your eyes open for the first 4 seconds to calibrate.

| Key | Action |
|---|---|
| `q` | Quit |
| `c` | Recalibrate |
| `d` | Debug view (convex hulls, thresholds, chain code) |

Options: `--camera 1` to choose another camera, `--video path.mp4` to run on a video file.

## Optional: CV + CNN experiment

`train.py` trains a MobileNetV3-Small classifier and compares three methods on a driver unseen during training: CV only, CNN only and CV + CNN. You only need it if you want to run this experiment. Using the project without it is recommended.

```bash
pip install -r requirements-train.txt
python train.py --data path/to/NTHU-DDD
python main.py --cnn
```

`--cnn` displays the CNN score on screen. It does not change the alarm decision.

## Dataset

The project uses images from the NTHU Driver Drowsiness Detection dataset (NTHU-DDD), created by the Computer Vision Lab at National Tsing Hua University. It is not needed to run `main.py`.

Download: [NTHU-DDD](https://www.kaggle.com/datasets/ikhlaselhamly/nthu-ddd)

## Project structure

```
main.py      camera loop, decision rules and alarm
vision.py    Computer Vision techniques
train.py     optional CNN training and comparison
```

## Limitations

- Very dark cabins need an infrared camera.
- Strong glare on glasses can hide the eyes, so eye closure cannot be detected then.
- This is an academic project, not a certified safety system.
