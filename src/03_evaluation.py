import json
from pathlib import Path


def main():
    output_dir = Path("/app/output")
    train_result_path = output_dir / "train_result.json"
    eval_result_path = output_dir / "eval_result.json"

    if not train_result_path.exists():
        raise FileNotFoundError(
            "train_result.json not found – run training first"
        )

    # -------------------------
    # Load training results
    # -------------------------
    with open(train_result_path, "r", encoding="utf-8") as f:
        train_res = json.load(f)

    print("[EVAL] Starting evaluation")
    print(f"[EVAL] Train size: {train_res['train_size']}")
    print(f"[EVAL] Test size: {train_res['test_size']}")

    # -------------------------
    # Baseline evaluation
    # -------------------------
    baseline = train_res["baseline"]
    print("\n[EVAL] Baseline model")
    print(f"[EVAL] Majority label: {baseline['majority_label']}")
    print(f"[EVAL] Test accuracy: {baseline['test_accuracy']:.4f}")

    # -------------------------
    # Logistic regression evaluation
    # -------------------------
    logreg = train_res["logistic_regression"]
    print("\n[EVAL] Logistic Regression model")
    print(f"[EVAL] Test accuracy: {logreg['test_accuracy']:.4f}")
    print("[EVAL] Confusion matrix:")
    for true_label, row in logreg["confusion_matrix"].items():
        print(f"  {true_label}: {row}")

    # -------------------------
    # Save evaluation result
    # -------------------------
    eval_result = {
        "train_size": train_res["train_size"],
        "test_size": train_res["test_size"],

        "baseline": {
            "model": "majority_class",
            "majority_label": baseline["majority_label"],
            "test_accuracy": baseline["test_accuracy"]
        },

        "logistic_regression": {
            "model": "logistic_regression",
            "test_accuracy": logreg["test_accuracy"],
            "confusion_matrix": logreg["confusion_matrix"]
        }
    }

    with open(eval_result_path, "w", encoding="utf-8") as f:
        json.dump(eval_result, f, indent=2)

    print(f"\n[EVAL] Evaluation results saved to {eval_result_path}")
    print("[EVAL] Evaluation finished successfully")


if __name__ == "__main__":
    main()
