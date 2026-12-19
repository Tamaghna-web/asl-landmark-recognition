"""Evaluate the saved scikit-learn sign language model on the held-out test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_processed_dataset

DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "sign_language_model.joblib"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate sign language model on test set.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

    bundle = joblib.load(args.model_path)
    scaler = bundle["scaler"]
    model = bundle["model"]
    label_map = bundle["label_map"]

    _, _, _, _, X_test, y_test, _ = load_processed_dataset(args.processed_dir)
    X_test_2d = X_test.reshape(X_test.shape[0], -1).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_2d)

    y_pred = model.predict(X_test_scaled)
    test_acc = float(accuracy_score(y_test, y_pred))

    idx_to_label = {idx: name for name, idx in label_map.items()}
    target_names = [idx_to_label.get(i, str(i)) for i in sorted(np.unique(np.concatenate([y_test, y_pred])))]

    report_text = classification_report(y_test, y_pred, target_names=target_names, digits=4)
    cm = confusion_matrix(y_test, y_pred)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    with (args.results_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "test_accuracy": test_acc,
                "confusion_matrix": cm.tolist(),
                "label_map": label_map,
            },
            f,
            indent=2,
        )

    print(f"[OK] Test accuracy: {test_acc:.4f}")
    print("\nClassification Report:\n" + report_text)
    print("Confusion Matrix:\n", cm)


if __name__ == "__main__":
    main()
