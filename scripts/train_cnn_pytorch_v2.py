"""Improved PyTorch CNN trainer (v2) with LR scheduler and higher resolution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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
    img_size: int = 64,
    max_per_class: int = 1000,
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

    print(f"[INFO] Loading classes from: {class_root}", flush=True)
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
                    arr = np.transpose(np.asarray(resized, dtype=np.float32) / 255.0, (2, 0, 1))
                    X_list.append(arr)
                    y_list.append(label_id)
                    loaded_count += 1
            except Exception:
                continue
        print(f"  - {cdir.name}: {loaded_count} images", flush=True)

    if not X_list:
        raise RuntimeError("No valid images could be loaded.")

    return np.stack(X_list, axis=0), np.asarray(y_list, dtype=np.int64), label_map


class SignCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def predict_classes(model: nn.Module, X: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    preds: List[np.ndarray] = []
    tensor_x = torch.from_numpy(X)
    loader = DataLoader(TensorDataset(tensor_x), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (bx,) in loader:
            bx = bx.to(device)
            out = model(bx)
            preds.append(torch.argmax(out, dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SignCNN v2 with CosineAnnealingLR.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--max-per-class", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}", flush=True)

    X, y, label_map = load_folder_dataset(
        data_dir=args.data_dir,
        img_size=args.img_size,
        max_per_class=args.max_per_class,
        seed=args.seed,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=args.seed
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=args.seed
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=args.batch_size,
        shuffle=True,
    )

    model = SignCNN(num_classes=len(label_map)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = -1.0
    best_state = None
    history = {"train_loss": [], "val_accuracy": [], "lr": []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * bx.size(0)
            total_samples += bx.size(0)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        train_loss = running_loss / max(1, total_samples)
        val_preds = predict_classes(model, X_val, args.batch_size, device)
        val_acc = float(accuracy_score(y_val, val_preds))

        history["train_loss"].append(float(train_loss))
        history["val_accuracy"].append(val_acc)
        history["lr"].append(float(current_lr))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} - lr: {current_lr:.6f} - loss: {train_loss:.4f} - val_accuracy: {val_acc:.4f}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    train_preds = predict_classes(model, X_train, args.batch_size, device)
    test_preds = predict_classes(model, X_test, args.batch_size, device)
    train_acc = float(accuracy_score(y_train, train_preds))
    test_acc = float(accuracy_score(y_test, test_preds))

    idx_to_label = {v: k for k, v in label_map.items()}
    target_names = [idx_to_label[i] for i in range(len(idx_to_label))]
    print("\nClassification Report:\n" + classification_report(y_test, test_preds, target_names=target_names, digits=4))

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    model_path = args.models_dir / "sign_language_cnn_pytorch_v2.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "label_map": label_map,
            "img_size": args.img_size,
            "num_classes": len(label_map),
        },
        model_path,
    )

    history_path = args.results_dir / "cnn_pytorch_history_v2.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "data_dir": str(args.data_dir),
                "img_size": args.img_size,
                "max_per_class": args.max_per_class,
                "epochs": args.epochs,
                "train_accuracy": train_acc,
                "test_accuracy": test_acc,
                "best_val_accuracy": best_val_acc,
                "history": history,
            },
            f,
            indent=2,
        )

    print(f"[OK] Saved PyTorch CNN v2 model to {model_path}")
    print(f"[OK] Train accuracy: {train_acc:.4f} | Test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
