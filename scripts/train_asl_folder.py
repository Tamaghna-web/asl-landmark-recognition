"""Train a scikit-learn classifier on a folder-based image dataset (e.g., ASL Alphabet)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "dataset" / "raw" / "asl_alphabet"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_class_root(data_dir: Path) -> Path:
    """Locate the directory containing class subfolders (handles nested train folders)."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    # Check if immediate subfolders already contain image files
    subdirs = [p for p in data_dir.iterdir() if p.is_dir()]
    for sub in subdirs:
        if any(f.suffix.lower() in IMAGE_EXTS for f in sub.iterdir() if f.is_file()):
            return data_dir

    # Otherwise check one level deeper (e.g., asl_alphabet_train/A, asl_alphabet_train/B, ...)
    for sub in subdirs:
        nested = [p for p in sub.iterdir() if p.is_dir()]
        for nsub in nested:
            if any(f.suffix.lower() in IMAGE_EXTS for f in nsub.iterdir() if f.is_file()):
                return sub

    raise FileNotFoundError(f"No class image folders found under {data_dir}")


def load_folder_dataset(
    data_dir: Path,
    img_size: int = 32,
    max_per_class: int = 600,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    class_root = find_class_root(data_dir)
    class_dirs = sorted([p for p in class_root.iterdir() if p.is_dir()], key=lambda p: p.name)
    if not class_dirs:
        raise ValueError(f"No class folders found in {class_root}")

    rng = np.random.default_rng(seed)
    label_map: Dict[str, int] = {d.name: idx for idx, d in enumerate(class_dirs)}

    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    print(f"[INFO] Loading classes from: {class_root}")
    for cdir in class_dirs:
        files = [f for f in cdir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
        if not files:
            continue
        if max_per_class > 0 and len(files) > max_per_class:
            chosen_idx = rng.choice(len(files), size=max_per_class, replace=False)
            files = [files[int(i)] for i in chosen_idx]

        label_id = label_map[cdir.name]
        loaded_count = 0
        for fpath in files:
            try:
                with Image.open(fpath) as im:
                    gray = ImageOps.grayscale(im.convert("RGB")).resize(
                        (img_size, img_size), Image.Resampling.BILINEAR
                    )
                    arr = (np.asarray(gray, dtype=np.float32) / 255.0).reshape(-1)
                    X_list.append(arr)
                    y_list.append(label_id)
                    loaded_count += 1
            except Exception:
                continue
        print(f"  - {cdir.name}: {loaded_count} images")

    if not X_list:
        raise RuntimeError("No valid images could be loaded.")

    return np.vstack(X_list), np.asarray(y_list, dtype=np.int64), label_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Train sign language classifier on folder dataset.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--img-size", type=int, default=32)
    parser.add_argument("--max-per-class", type=int, default=600)
    parser.add_argument("--max-iter", type=int, default=150)
    parser.add_argument("--alpha", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    X, y, label_map = load_folder_dataset(
        data_dir=args.data_dir,
        img_size=args.img_size,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=args.seed
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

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
    test_preds = clf.predict(X_test_scaled)
    test_acc = float(accuracy_score(y_test, test_preds))

    idx_to_label = {v: k for k, v in label_map.items()}
    target_names = [idx_to_label[i] for i in range(len(idx_to_label))]
    report_str = classification_report(y_test, test_preds, target_names=target_names, digits=4)
    print("\nClassification Report:\n" + report_str)

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    model_bundle_path = args.models_dir / "sign_language_model_v2.joblib"
    joblib.dump(
        {
            "scaler": scaler,
            "model": clf,
            "label_map": label_map,
            "img_size": args.img_size,
            "input_shape": (args.img_size, args.img_size),
        },
        model_bundle_path,
    )

    history_path = args.results_dir / "training_history_v2.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "data_dir": str(args.data_dir),
                "img_size": args.img_size,
                "max_per_class": args.max_per_class,
                "train_accuracy": train_acc,
                "test_accuracy": test_acc,
                "n_iter_": int(clf.n_iter_),
                "loss_curve_": [float(v) for v in clf.loss_curve_],
            },
            f,
            indent=2,
        )

    print(f"[OK] Saved model bundle to {model_bundle_path}")
    print(f"[OK] Train accuracy: {train_acc:.4f} | Test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
