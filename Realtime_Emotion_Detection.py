from datetime import datetime
from pathlib import Path

import cv2
from deepface import DeepFace


def annotate_emotions(frame):
    results = DeepFace.analyze(
        img_path=frame,
        actions=["emotion"],
        detector_backend="opencv",
        enforce_detection=False,
        silent=True,
    )
    if isinstance(results, dict):
        results = [results]

    visible_faces = 0
    for result in results:
        region = result.get("region", {})
        x = int(region.get("x", 0))
        y = int(region.get("y", 0))
        width = int(region.get("w", 0))
        height = int(region.get("h", 0))
        if width <= 0 or height <= 0:
            continue

        visible_faces += 1
        emotion = result.get("dominant_emotion", "unknown")
        score = result.get("emotion", {}).get(emotion, 0.0)
        label = f"{emotion}: {score:.1f}%"

        cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
        cv2.putText(
            frame,
            label,
            (x, max(y - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    if visible_faces == 0:
        cv2.putText(
            frame,
            "No face detected",
            (16, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return frame


def select_image_file() -> str:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        return filedialog.askopenfilename(
            title="Select an image for emotion detection",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )
    finally:
        root.destroy()


def show_uploaded_image(image_path: str) -> bool:
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    window_name = f"Emotion Detection - {Path(image_path).name}"
    cv2.imshow(window_name, annotate_emotions(image))
    try:
        while cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) >= 1:
            key = cv2.waitKey(100) & 0xFF
            if key == ord("q"):
                return False
            if key == 27:
                return True
        return True
    finally:
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) >= 1:
            cv2.destroyWindow(window_name)


def realtime_emotion_detection() -> None:
    capture_directory = Path(__file__).resolve().parent / "captures"
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open the webcam.")

    try:
        print("Press 's' to save the current frame, 'u' to select an image, or 'q' to quit.")
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the webcam.")

            frame = annotate_emotions(frame)
            cv2.imshow("Real-time Emotion Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                capture_directory.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                image_path = capture_directory / f"emotion_{timestamp}.jpg"
                if not cv2.imwrite(str(image_path), frame):
                    raise RuntimeError(f"Could not save captured image to {image_path}.")
                print(f"Saved image with emotion labels: {image_path}")
            elif key == ord("u"):
                image_path = select_image_file()
                if image_path and not show_uploaded_image(image_path):
                    break
            elif key == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    realtime_emotion_detection()


if __name__ == "__main__":
    main()
