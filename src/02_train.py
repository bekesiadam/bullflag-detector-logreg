import json
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix


# -----------------------
# Utility
# -----------------------

def train_test_split(segments, test_ratio=0.3, seed=28):
    random.seed(seed)
    segments = segments.copy()
    random.shuffle(segments)

    n_test = int(len(segments) * test_ratio)
    test_segments = segments[:n_test]
    train_segments = segments[n_test:]

    return train_segments, test_segments


def extract_features(segment_file: Path) -> np.ndarray:
    """
    Very simple statistical features from a segment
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


# -----------------------
# Training
# -----------------------

def main():
    processed_dir = Path("/app/output/processed")
    meta_path = processed_dir / "meta.json"

    if not meta_path.exists():
        raise FileNotFoundError("meta.json not found – run preprocessing first")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    segments = meta.get("segments", [])
    if not segments:
        raise ValueError("No segments found")

    # attach filenames
    for i, s in enumerate(segments, start=1):
        s["file"] = f"segment_{i:03d}.csv"

    # split
    train_segments, test_segments = train_test_split(segments)

    y_train = [s["label"] for s in train_segments]
    y_test = [s["label"] for s in test_segments]

    print("[TRAIN] Train samples:", len(y_train))
    print("[TRAIN] Test samples:", len(y_test))
    print("[TRAIN] Train label distribution:", dict(Counter(y_train)))
    print("[TRAIN] Test label distribution:", dict(Counter(y_test)))

    # ==========================================================
    # BASELINE: majority class
    # ==========================================================
    label_counts = Counter(y_train)
    majority_label = label_counts.most_common(1)[0][0]

    baseline_preds = [majority_label] * len(y_test)
    baseline_acc = accuracy_score(y_test, baseline_preds)

    print("[TRAIN][BASELINE] Majority label:", majority_label)
    print(f"[TRAIN][BASELINE] Test accuracy: {baseline_acc:.4f}")

    # ==========================================================
    # LOGISTIC REGRESSION
    # ==========================================================
    X_train = np.vstack([
        extract_features(processed_dir / s["file"])
        for s in train_segments
    ])

    X_test = np.vstack([
        extract_features(processed_dir / s["file"])
        for s in test_segments
    ])

    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            multi_class="auto"
        ))
    ])

    logreg.fit(X_train, y_train)
    logreg_preds = logreg.predict(X_test)

    logreg_acc = accuracy_score(y_test, logreg_preds)
    labels = sorted(set(y_train) | set(y_test))
    cm = confusion_matrix(y_test, logreg_preds, labels=labels)

    cm_dict = {
        labels[i]: {labels[j]: int(cm[i, j]) for j in range(len(labels))}
        for i in range(len(labels))
    }

    print(f"[TRAIN][LOGREG] Test accuracy: {logreg_acc:.4f}")

    # ==========================================================
    # SAVE RESULTS
    # ==========================================================
    result = {
        "train_size": len(y_train),
        "test_size": len(y_test),

        "baseline": {
            "model": "majority_class",
            "majority_label": majority_label,
            "test_accuracy": baseline_acc
        },

        "logistic_regression": {
            "model": "logistic_regression",
            "test_accuracy": logreg_acc,
            "confusion_matrix": cm_dict
        }
    }

    out_path = Path("/app/output/train_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"[TRAIN] Results saved to {out_path}")


if __name__ == "__main__":
    main()
