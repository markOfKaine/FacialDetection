# facialDetection.py
# Detects faces and draws boxes around them (webcam by default).
# Usage:
#   python facialDetection.py                  # webcam (device 0)
#   python facialDetection.py --src 1          # different camera index
#   python facialDetection.py --src path/to/video.mp4
#   python facialDetection.py --out out.mp4    # save annotated output
#
# Quit: press 'q' in the preview window

import argparse
import time
from pathlib import Path
import cv2


def parse_args():
    p = argparse.ArgumentParser(description="Face detection with bounding boxes (OpenCV).")
    p.add_argument(
        "--src",
        default="0",
        help="Video source: camera index (e.g. 0, 1) or path to a video file. Default 0.",
    )
    p.add_argument(
        "--cascade",
        default=str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"),
        help="Path to Haar cascade XML. Default: OpenCV's built-in frontal face cascade.",
    )
    p.add_argument(
        "--scale-factor",
        type=float,
        default=1.2,
        help="Scale factor for detection (lower = more sensitive, slower). Default 1.2.",
    )
    p.add_argument(
        "--min-neighbors",
        type=int,
        default=5,
        help="Min neighbors for detection (higher = fewer false positives). Default 5.",
    )
    p.add_argument(
        "--min-size",
        type=int,
        default=40,
        help="Minimum face size (pixels). Default 40.",
    )
    p.add_argument(
        "--out",
        default="",
        help="Optional output video path (e.g., out.mp4). Container/codec chosen by extension.",
    )
    return p.parse_args()


def open_source(src: str):
    cam_index = None
    try:
        cam_index = int(src)
    except ValueError:
        pass

    cap = cv2.VideoCapture(cam_index if cam_index is not None else src)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {src!r}")

    return cap


def build_writer(cap, out_path: str):
    if not out_path:
        return None

        fourcc = None
    out_ext = Path(out_path).suffix.lower()
    if out_ext in (".mp4", ".m4v", ".mov"):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    else:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {out_path!r}")
    return writer


def main():
    args = parse_args()

    face_cascade = cv2.CascadeClassifier(args.cascade)
    if face_cascade.empty():
        raise RuntimeError(f"Failed to load cascade: {args.cascade}")

    cap = open_source(args.src)

    writer = build_writer(cap, args.out)

    prev_t = time.time()
    fps = 0.0

    # Colors
    box_color = (0, 255, 0)
    text_color = (255, 255, 255)
    bg_color = (0, 0, 0)

    window_name = "Face Detection (press 'q' to quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break  # end of stream or camera error

            # Compute FPS (simple exponential smoothing)
            now = time.time()
            dt = max(now - prev_t, 1e-6)
            prev_t = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

            # Detect faces
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=args.scale_factor,
                minNeighbors=args.min_neighbors,
                minSize=(args.min_size, args.min_size),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )

            # Draw boxes and labels
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)

            # Overlay FPS and count
            label = f"Faces: {len(faces)} | FPS: {fps:.1f}"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (10, 10 - th - 6), (10 + tw + 10, 10 + baseline + 6), bg_color, -1)
            cv2.putText(frame, label, (15, 10 + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2, cv2.LINE_AA)

            cv2.imshow(window_name, frame)
            if writer is not None:
                writer.write(frame)

            # Quit on 'q'
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
