from collections import Counter


def train_baseline(train_segments):
    """
    Majority-class baseline classifier.
    Always predicts the most frequent label in the TRAIN set.
    """

    labels = [s["label"] for s in train_segments]

    label_counts = Counter(labels)
    majority_label, majority_count = label_counts.most_common(1)[0]

    train_accuracy = majority_count / len(labels)

    print("[TRAIN] Baseline majority-class classifier")
    print(f"[TRAIN] Majority label (train): {majority_label}")
    print(f"[TRAIN] Train accuracy (baseline): {train_accuracy:.4f}")

    return {
        "model": "majority_class_baseline",
        "num_train_samples": len(labels),
        "label_distribution_train": dict(label_counts),
        "majority_label": majority_label,
        "train_accuracy": train_accuracy
    }
