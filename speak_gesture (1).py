import os
import time
import winsound

import cv2
import joblib
import mediapipe as mp
import numpy as np
import win32com.client
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from collect_data import download_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLASSIFIER_PATH = os.path.join(BASE_DIR, "hand_gesture_model.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
WINDOW = "Sign to Speech"

MIN_CONFIDENCE = 0.70   # ignore unsure predictions
HOLD_SECONDS = 0.8      # how long a sign must stay steady


def extract_features(landmarks):
    points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    points -= points[0]
    scale = np.linalg.norm(points[9])
    if scale < 1e-6:
        return None
    return (points / scale).flatten()


def main():
    download_model()
    classifier = joblib.load(CLASSIFIER_PATH)
    voice = win32com.client.Dispatch("SAPI.SpVoice")

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    candidate = None    # sign currently being held
    since = 0.0
    spoken = None       # last sign read out
    last_timestamp = -1

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = cap.read()
                if not success:
                    break

                frame = cv2.flip(frame, 1)
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                )
                timestamp = max(int(time.monotonic() * 1000), last_timestamp + 1)
                last_timestamp = timestamp
                result = landmarker.detect_for_video(image, timestamp)

                sign = None
                label = "No hand"

                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    height, width = frame.shape[:2]
                    for lm in landmarks:
                        point = (int(lm.x * width), int(lm.y * height))
                        cv2.circle(frame, point, 4, (0, 255, 0), -1)

                    features = extract_features(landmarks)
                    if features is not None:
                        # Same column names as the training data
                        row = features.reshape(1, -1)
                        if hasattr(classifier, "feature_names_in_"):
                            import pandas as pd
                            row = pd.DataFrame(row, columns=classifier.feature_names_in_)
                        probabilities = classifier.predict_proba(row)[0]
                        best = int(np.argmax(probabilities))
                        confidence = probabilities[best]
                        if confidence >= MIN_CONFIDENCE:
                            sign = str(classifier.classes_[best])
                            label = f"{sign} ({confidence:.0%})"
                        else:
                            label = "Not sure"

                now = time.monotonic()
                if sign != candidate:
                    candidate, since = sign, now
                elif now - since >= HOLD_SECONDS:
                    if sign is None:
                        spoken = None          # allows the same sign again
                    elif sign != spoken:
                        winsound.Beep(1000, 120)
                        voice.Speak(sign, 1)   # 1 = don't freeze the video
                        spoken = sign

                cv2.putText(frame, f"Gesture: {label}", (15, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow(WINDOW, frame)

                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
