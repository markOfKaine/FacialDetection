# Home Camera Face & Motion Detection

This repository contains two Python scripts built with OpenCV that serve as building blocks for a future project focused on **motion and humanoid (face/body) detection** on home camera devices.

- `facialDetection.py` – real-time face detection with bounding boxes and optional annotated video output.
- `motionDetection.py` – motion-triggered recording based on face/body detection.

Both scripts are designed to run primarily on a webcam, but can be adapted to other video sources (e.g., IP cameras, RTSP streams, or video files) for home security setups.

---

## Features

### `facialDetection.py`

- Real-time face detection using OpenCV’s Haar cascades.
- Supports:
  - Webcam input (default camera index `0`).
  - Alternate camera indices (e.g., `--src 1`).
  - Video files as input sources.
- Draws bounding boxes around detected faces.
- Overlays:
  - Number of faces detected.
  - Smoothed FPS (frames per second).
- Optional recording of the annotated output to a video file.
- Simple keyboard control:
  - Press `q` to quit.

### Motion / Humanoid Detection Recorder (`motionDetection.py`)

- Uses Haar cascades to detect:
  - Faces
  - Full bodies
- Automatically starts recording when a face/body is detected.
- Continues recording for a configurable number of seconds after the last detection (`SECONDS_TO_RECORD_AFTER_DETECTION`).
- Saves recordings to timestamped `.mp4` files (e.g., `04-11-2025-14-30-12.mp4`).
- Uses the camera’s native resolution for output videos.
- Simple keyboard control:
  - Press `q` to exit cleanly.

---

## Project Context

These scripts are stepping stones toward a more complete **home surveillance system** that could:

- Run on low-power devices (e.g., Raspberry Pi or small home servers).
- Monitor IP or USB cameras for human presence.
- Capture event-based clips instead of continuously recording.
- Integrate with notifications and cloud/local storage in the future.

---

## Requirements

- Python 3.8+ (recommended)
- OpenCV for Python:

  ```bash
  pip install opencv-python
