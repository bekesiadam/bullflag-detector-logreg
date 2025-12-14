import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix


def extract_features(segment_file: Path) -> np.ndarray:
    """
    Very simple feature extractor:
    [mean_close, std_close, min_close, max_close, length]
    """
    df = pd.read_csv(segment_file)

    close = df["close"].values

    return np.array([
        close.mean(),
        close.std(),
        close.min(),
        close.max(),
        len(close)
    ])


def train_and_evaluate(train_segments, test_segments, processed_dir: Path):
    print("[TRAIN] Logistic Regression baseline")

    # --- Build train set ---
    X_train = []
    y_train = []

    for s in train_segments:
        seg_path = processed_dir / s["file"]
        X_train.append(extract_features(seg_path))
        y_train.append(s["label"])

    # --- Build test set ---
    X_test = []
    y_test = []

    for s in test_segments:
        seg_path = processed_dir / s["file"]
        X_test.append(extract_features(seg_path))
        y_test.append(s["label"])

    X_train = np.vstack(X_train)
    X_test = np.vstack(X_test)

    # --- Model pipeline ---
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            multi_class="auto"
        ))
    ])

    # --- Train ---
    model.fit(X_train, y_train)

    # --- Predict ---
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    labels = sorted(set(y_train) | set(y_test))
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    cm_dict = {
        label: {
            labels[j]: int(cm[i, j])
            for j in range(len(labels))
        }
        for i, label in enumerate(labels)
    }

    print(f"[TRAIN] Train samples: {len(y_train)}")
    print(f"[TRAIN] Test samples: {len(y_test)}")
    print(f"[TRAIN] Test accuracy (logreg): {acc:.4f}")

    return {
        "model": "logistic_regression",
        "train_size": len(y_train),
        "test_size": len(y_test),

        # --- evaluation needs these ---
        "y_test": y_test,
        "test_predictions": y_pred.tolist(),

        # --- optional but useful ---
        "test_accuracy": acc,
        "confusion_matrix": cm_dict
    }

