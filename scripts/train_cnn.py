"""Train a CPU-friendly CNN on folder-based ASL images (e.g., asl_alphabet_train)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "dataset" / "raw" / "asl_alphabet"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_class_root(data_dir: Path) -> Path:
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    subdirs = [p for p in data_dir.iterdir() if p.is_dir()]
    for sub in subdirs:
        if any(f.suffix.lower() in IMAGE_EXTS for f in sub.iterdir() if f.is_file()):
            return data_dir

    for sub in subdirs:
        nested = [p for p in sub.iterdir() if p.is_dir()]
        for nsub in nested:
            if any(f.suffix.lower() in IMAGE_EXTS for f in nsub.iterdir() if f.is_file()):
                return sub

    raise FileNotFoundError(f"No class image folders found under {data_dir}")


def load_folder_dataset(
    data_dir: Path,
    img_size: int = 48,
    max_per_class: int = 500,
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
                    rgb = im.convert("RGB")
                    side = max(rgb.size)
                    sq = ImageOps.pad(rgb, (side, side), color=(255, 255, 255))
                    resized = sq.resize((img_size, img_size), Image.Resampling.BILINEAR)
                    arr = np.asarray(resized, dtype=np.float32) / 255.0
                    X_list.append(arr)
                    y_list.append(label_id)
                    loaded_count += 1
            except Exception:
                continue
        print(f"  - {cdir.name}: {loaded_count} images")

    if not X_list:
        raise RuntimeError("No valid images could be loaded.")

    return np.stack(X_list, axis=0), np.asarray(y_list, dtype=np.int64), label_map


def build_cnn(img_size: int, num_classes: int) -> keras.Model:
    augment = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.10),
        ],
        name="augmentation",
    )

    model = keras.Sequential(
        [
            layers.Input(shape=(img_size, img_size, 3)),
            augment,
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.30),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.20),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="asl_cnn_v1",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CNN on folder-based ASL images.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--img-size", type=int, default=48)
    parser.add_argument("--max-per-class", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)

    X, y, label_map = load_folder_dataset(
        data_dir=args.data_dir,
        img_size=args.img_size,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=args.seed
    )

    model = build_cnn(img_size=args.img_size, num_classes=len(label_map))

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.15,
        batch_size=args.batch_size,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    test_probs = model.predict(X_test, batch_size=args.batch_size, verbose=0)
    test_preds = np.argmax(test_probs, axis=1)
    test_acc = float(accuracy_score(y_test, test_preds))

    train_probs = model.predict(X_train, batch_size=args.batch_size, verbose=0)
    train_preds = np.argmax(train_probs, axis=1)
    train_acc = float(accuracy_score(y_train, train_preds))

    idx_to_label = {v: k for k, v in label_map.items()}
    target_names = [idx_to_label[i] for i in range(len(idx_to_label))]
    print("\nClassification Report:\n" + classification_report(y_test, test_preds, target_names=target_names, digits=4))

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    model_path = args.models_dir / "sign_language_cnn_v1.keras"
    model.save(model_path)

    labels_path = args.models_dir / "sign_language_cnn_v1_labels.json"
    with labels_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "label_map": label_map,
                "img_size": args.img_size,
                "channels": 3,
            },
            f,
            indent=2,
        )

    history_path = args.results_dir / "cnn_training_history_v1.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "data_dir": str(args.data_dir),
                "img_size": args.img_size,
                "max_per_class": args.max_per_class,
                "train_accuracy": train_acc,
                "test_accuracy": test_acc,
                "history": {k: [float(x) for x in v] for k, v in history.history.items()},
            },
            f,
            indent=2,
        )

    print(f"[OK] Saved CNN model to {model_path}")
    print(f"[OK] Saved labels to {labels_path}")
    print(f"[OK] Train accuracy: {train_acc:.4f} | Test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
