# Real-Time Emotion Detection

Detect facial expressions from a webcam feed or a selected image using
[DeepFace](https://github.com/serengil/deepface) and OpenCV.

## Features

- Detect faces and display their dominant emotion and score in real time.
- Save the current annotated webcam frame as a JPG.
- Select a local image and view its detected emotion labels.
- Supports JPG, JPEG, PNG, BMP, and WebP images.

## Requirements

- Python with `pip`
- A webcam for live detection
- OpenCV 4.x with GUI support

## Install

From the project directory, install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

The requirements constrain OpenCV to version 4.x. Do not install an OpenCV
`headless` package; the application needs GUI support to show its windows.

## Run

```powershell
python realtime_emotion_detection.py
```

DeepFace may download its pretrained emotion model the first time the program
runs, so internet access may be required for initial setup.

## Controls

Focus the **Real-time Emotion Detection** window to use these keys:

| Key | Action |
| --- | --- |
| `s` | Save the current webcam frame, including emotion labels, to the `captures` folder. |
| `u` | Open a file picker to select an image for emotion analysis. |
| `q` | Quit the application. |

In the selected-image preview, press `Esc` to return to the webcam or `q` to
quit. Closing the preview window also returns to the webcam.

## Troubleshooting

If OpenCV reports that `imshow` or `destroyAllWindows` is not implemented, or
DeepFace reports that `CascadeClassifier` is unavailable, remove conflicting
OpenCV packages and reinstall the project dependencies in the same Python
environment used to run the script:

```powershell
python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
python -m pip install -r requirements.txt
```
