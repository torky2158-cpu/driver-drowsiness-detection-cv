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

The displayed PERCLOS estimate uses valid tracking time in a rolling 60-second
window. The display shows progress until 20 seconds of valid time are available.
Closures shorter than 0.30 seconds count toward valid time only. Longer closures
count from their start. Missing faces, unavailable eyes and gaps over 0.50 seconds
interrupt closure timing. The eye-based fatigue flag clears at 20% or below
or when there is insufficient history. Yawn counts and the continuous 1.5-second
closure alarm are independent. These thresholds are experimental settings.

Otsu thresholding of the eyes and the Freeman chain code of the mouth contour are shown in the debug view for illustration. They do not affect the decision.

## Installation

```bash
# Run from the directory containing main.py with Python 3.12
python -m pip install -r requirements.txt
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

## Project structure

Run everything through `main.py`. The implementation lives in `driver_monitor/`.

| Module | Responsibility |
| --- | --- |
| pipeline.py | Camera and video loop, keyboard controls |
| config.py | Paths, thresholds and durations |
| preprocessing.py | Light, night mode and glare correction |
| landmarks.py | Model download and face landmark detection |
| geometry.py | Landmark indices, regions, distances and face crops |
| eyes.py | EAR, eye segmentation and glare measurement |
| mouth.py | MAR, mouth segmentation, contour area and chain code |
| monitor.py | Calibration, PERCLOS, yawns and alarm decisions |
| alarm.py | Tone generation and audio playback |
| display.py | Overlays and debug images |
| debug_view.py | Press d to compare original regions, grayscale, filtered masks and boundaries. Yellow outlines show landmark hulls and mint outlines show segmented contours. |
| classifier.py | Optional CNN adapter. Training code and weights are absent, so leave --cnn disabled. |

## Tests

Run `python -m unittest discover -v` from this directory. The tests in
`tests/test_monitor.py` exercise the time rules without using a camera or sound.

## Dataset

No dataset is required for the live demo. [NTHU-DDD](https://www.kaggle.com/datasets/ikhlaselhamly/nthu-ddd)
is a possible evaluation source. This copy contains no dataset or benchmark results.

## Limitations

- Very dark cabins need an infrared camera.
- Strong glare on glasses can hide the eyes, so eye closure cannot be detected then.
- This is an academic project, not a certified safety system.
