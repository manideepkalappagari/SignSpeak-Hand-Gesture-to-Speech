# Sign Language to Speech

Recognises hand signs from a webcam and reads them aloud. MediaPipe finds 21 hand landmarks, a Random Forest classifies them, and Windows speech says the result.

## Requirements

- Windows (speech uses SAPI and `winsound`)
- A webcam
- Python

## Setup

```
git clone https://github.com/<your-username>/sign-language-to-speech.git
cd sign-language-to-speech
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Usage

```
python speak_gesture.py
```

Hold a sign steady until you hear the beep and the word. Remove your hand to repeat the same sign. Press `Q` or `Esc` to quit.

The MediaPipe hand model downloads automatically on the first run.

## Train your own signs

1. Run `python collect_data.py`, enter a sign name, and press `S` to save samples.
2. Repeat for at least two signs.
3. Run `python train_model.py`.

Training replaces the included model, so collect every sign you want it to know.

## How it works

Landmarks are shifted so the wrist is the origin and scaled by the wrist-to-middle-finger distance, giving 63 features. A prediction is spoken only when its confidence is at least 70% and it stays steady for 0.8 seconds.

## Files

| File | Purpose |
|---|---|
| `collect_data.py` | Record landmark samples to `dataset/hand_gestures.csv` |
| `train_model.py` | Train and evaluate the classifier |
| `speak_gesture.py` | Live recognition with speech |
| `hand_gesture_model.pkl` | Trained model (scikit-learn 1.9.1) |

Only load `.pkl` files from sources you trust.

## Limitations

- Only static, one-handed signs are recognised.
- The training data is not included.
- Any hand pose may be matched to one of the known signs.
- Accuracy may drop for other people, lighting or camera angles.

## Author

Kalappagari Manideep
