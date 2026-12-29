
import os

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ----------------------------------
# 1. Load dataset
# ----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(
    os.path.join(BASE_DIR, "dataset", "hand_gestures.csv")
)

print("Dataset loaded successfully!")

print("Dataset shape:", df.shape)

print("\nGesture distribution:")
print(df["label"].value_counts())


# ----------------------------------
# 2. Separate features and labels
# ----------------------------------

X = df.drop(columns=["label"])

y = df["label"]


# Check dataset
if y.nunique() < 2:
    raise ValueError(
        "Collect at least two different gestures"
    )

if X.isnull().any().any():
    raise ValueError(
        "Dataset contains missing values"
    )


# ----------------------------------
# 3. Split dataset
# ----------------------------------

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
)


# ----------------------------------
# 4. Create Random Forest model
# ----------------------------------

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    max_depth=20,
    class_weight="balanced"
)


# ----------------------------------
# 5. Train model
# ----------------------------------

print("\nTraining model...")

model.fit(
    X_train,
    y_train
)


# ----------------------------------
# 6. Make predictions
# ----------------------------------

y_pred = model.predict(X_test)


# ----------------------------------
# 7. Evaluate model
# ----------------------------------

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\nModel Accuracy:")
print(f"{accuracy * 100:.2f}%")


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)


print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


# ----------------------------------
# 8. Save trained model
# ----------------------------------

joblib.dump(
    model,
    os.path.join(BASE_DIR, "hand_gesture_model.pkl")
)

print("\nModel saved successfully!")

