"""Utilities for loading processed sequence datasets or Sign Language MNIST CSVs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Standard Sign Language MNIST letter mapping (excluding 9=J and 25=Z)
MNIST_LABEL_NAMES: Dict[int, str] = {
    0: "A", 1: "B", 2: "C", 3: "D", 4: "E", 5: "F", 6: "G", 7: "H", 8: "I",
    10: "K", 11: "L", 12: "M", 13: "N", 14: "O", 15: "P", 16: "Q", 17: "R",
    18: "S", 19: "T", 20: "U", 21: "V", 22: "W", 23: "X", 24: "Y",
}


def _find_mnist_csvs(search_root: Path) -> Tuple[Path | None, Path | None]:
    train_csv = None
    test_csv = None
    if search_root.exists():
        for path in search_root.rglob("*.csv"):
            name_lower = path.name.lower()
            if "train" in name_lower and train_csv is None:
                train_csv = path
            elif "test" in name_lower and test_csv is None:
                test_csv = path
    return train_csv, test_csv


def _load_from_mnist_csv(
    train_csv: Path,
    test_csv: Path | None,
    val_split: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    train_df = pd.read_csv(train_csv)
    raw_train_labels = train_df["label"].to_numpy(dtype=np.int64)
    pixel_cols = [c for c in train_df.columns if c.startswith("pixel")]
    X_full = (train_df[pixel_cols].to_numpy(dtype=np.float32) / 255.0).reshape(-1, 28, 28)

    unique_raw = sorted(int(v) for v in np.unique(raw_train_labels))
    raw_to_idx = {raw_lbl: idx for idx, raw_lbl in enumerate(unique_raw)}
    label_map = {
        MNIST_LABEL_NAMES.get(raw_lbl, str(raw_lbl)): idx
        for raw_lbl, idx in raw_to_idx.items()
    }
    y_full = np.array([raw_to_idx[int(v)] for v in raw_train_labels], dtype=np.int64)

    X_train, X_val, y_train, y_val = train_test_split(
        X_full,
        y_full,
        test_size=val_split,
        random_state=seed,
        stratify=y_full,
    )

    if test_csv is not None and test_csv.exists():
        test_df = pd.read_csv(test_csv)
        raw_test_labels = test_df["label"].to_numpy(dtype=np.int64)
        test_pixel_cols = [c for c in test_df.columns if c.startswith("pixel")]
        X_test = (test_df[test_pixel_cols].to_numpy(dtype=np.float32) / 255.0).reshape(-1, 28, 28)
        y_test = np.array([raw_to_idx.get(int(v), 0) for v in raw_test_labels], dtype=np.int64)
    else:
        X_test, y_test = X_val.copy(), y_val.copy()

    return X_train, y_train, X_val, y_val, X_test, y_test, label_map


def load_processed_dataset(
    processed_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Load preprocessed `.npz` sequences if present; otherwise fall back to raw MNIST CSVs."""
    npz_path = processed_dir / "dataset_sequences.npz"
    label_map_path = processed_dir / "label_map.json"

    if npz_path.exists():
        data = np.load(npz_path)
        if label_map_path.exists():
            with label_map_path.open("r", encoding="utf-8") as f:
                label_map = json.load(f)
        else:
            unique_classes = sorted(int(v) for v in np.unique(data["y_train"]))
            label_map = {f"class_{c}": idx for idx, c in enumerate(unique_classes)}

        return (
            data["X_train"],
            data["y_train"],
            data["X_val"],
            data["y_val"],
            data["X_test"],
            data["y_test"],
            label_map,
        )

    raw_dir = processed_dir.parent / "raw"
    train_csv, test_csv = _find_mnist_csvs(raw_dir)
    if train_csv is not None:
        return _load_from_mnist_csv(train_csv, test_csv)

    raise FileNotFoundError(
        f"No processed dataset at '{npz_path}' and no training CSV found under '{raw_dir}'."
    )
