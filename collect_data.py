import csv
import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Paths are relative to this script, so it works from any folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
CSV_PATH = os.path.join(BASE_DIR, "dataset", "hand_gestures.csv")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
CAMERA_INDEX = 0
WINDOW = "Hand Gesture Data Collection"


def download_model():
    if os.path.exists(MODEL_PATH):
        return
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    print("Downloading hand model (first run only)...")
    temp_path = MODEL_PATH + ".part"
    urllib.request.urlretrieve(MODEL_URL, temp_path)
    os.replace(temp_path, MODEL_PATH)


def open_camera():
    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(CAMERA_INDEX, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return cap
        cap.release()
    raise RuntimeError(
        "Could not open webcam. Close other apps using it, check Windows "
        "camera permissions, or set CAMERA_INDEX = 1."
    )


def extract_features(landmarks):
    points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    points -= points[0]                  # wrist becomes the origin
    scale = np.linalg.norm(points[9])    # wrist to middle-finger base
    if scale < 1e-6:
        return None
    return (points / scale).flatten()


def draw_text(frame, text, y, color):
    cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def main():
    gesture = input("Enter gesture name: ").strip()
    if not gesture:
        print("Gesture name cannot be empty.")
        return

    download_model()
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )

    cap = open_camera()
    saved = 0
    last_timestamp = -1

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker, \
                open(CSV_PATH, "a", newline="", encoding="utf-8") as file:

            writer = csv.writer(file)
            if os.path.getsize(CSV_PATH) == 0:
                writer.writerow(["label"] + [f"f{i}" for i in range(63)])

            print("\nClick the camera window, then press S to save or Q to quit.")

            while True:
                success, frame = cap.read()
                if not success:
                    print("Camera frame not received.")
                    break

                frame = cv2.flip(frame, 1)
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                )

                # Video mode needs timestamps that always increase
                timestamp = max(int(time.monotonic() * 1000), last_timestamp + 1)
                last_timestamp = timestamp
                result = landmarker.detect_for_video(image, timestamp)

                features = None
                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    features = extract_features(landmarks)
                    height, width = frame.shape[:2]
                    for lm in landmarks:
                        point = (int(lm.x * width), int(lm.y * height))
                        cv2.circle(frame, point, 4, (0, 255, 0), -1)

                status = "Hand detected" if features is not None else "No hand"
                draw_text(frame, f"Gesture: {gesture}", 30, (0, 255, 0))
                draw_text(frame, f"Samples: {saved}", 60, (255, 0, 0))
                draw_text(frame, status, 90, (0, 255, 255))
                draw_text(frame, "S = SAVE | Q = QUIT", 120, (255, 255, 255))
                cv2.imshow(WINDOW, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("s"), ord("S")):
                    if features is None:
                        print("No hand detected, sample not saved.")
                    else:
                        writer.writerow([gesture] + features.tolist())
                        file.flush()
                        saved += 1
                        print(f"Saved sample: {saved}")
                elif key in (ord("q"), ord("Q"), 27):
                    break

                # Stop if the window is closed with the X button
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"\nCollection completed: {saved} samples saved to {CSV_PATH}")


if __name__ == "__main__":
    main()
