"""Train a scikit-learn classifier for sign language recognition in VS Code."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_processed_dataset

DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"


def flatten_sequences(X: np.ndarray) -> np.ndarray:
    """Convert feature arrays into 2D features for scikit-learn."""
    return X.reshape(X.shape[0], -1).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train sign language classifier (scikit-learn).")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    X_train, y_train, X_val, y_val, _, _, label_map = load_processed_dataset(args.processed_dir)

    X_train_2d = flatten_sequences(X_train)
    X_val_2d = flatten_sequences(X_val)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_2d)
    X_val_scaled = scaler.transform(X_val_2d)

    clf = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        alpha=args.alpha,
        learning_rate_init=1e-3,
        max_iter=args.max_iter,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=10,
        random_state=args.seed,
        verbose=True,
    )

    clf.fit(X_train_scaled, y_train)

    train_acc = float(accuracy_score(y_train, clf.predict(X_train_scaled)))
    val_acc = float(accuracy_score(y_val, clf.predict(X_val_scaled)))

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    model_bundle_path = args.models_dir / "sign_language_model.joblib"
    joblib.dump(
        {
            "scaler": scaler,
            "model": clf,
            "label_map": label_map,
            "input_shape": tuple(X_train.shape[1:]),
        },
        model_bundle_path,
    )

    metrics = {
        "train_accuracy": train_acc,
        "val_accuracy": val_acc,
        "n_iter_": int(clf.n_iter_),
        "loss_curve_": [float(v) for v in clf.loss_curve_],
    }
    with (args.results_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[OK] Saved model bundle to {model_bundle_path}")
    print(f"[OK] Train accuracy: {train_acc:.4f} | Val accuracy: {val_acc:.4f}")


if __name__ == "__main__":
    main()
