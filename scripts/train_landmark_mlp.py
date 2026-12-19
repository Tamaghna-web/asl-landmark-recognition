"""Train an augmented LandmarkMLP with geometric distance features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Key landmark pairs (wrist=0, thumb_tip=4, index_tip=8, middle_tip=12, ring_tip=16, pinky_tip=20)
DIST_PAIRS = [
    (4, 8), (8, 12), (12, 16), (16, 20),  # fingertip gaps (crucial for U vs R vs F)
    (4, 12), (4, 16), (4, 20),            # thumb-to-finger distances
    (8, 5), (12, 9), (16, 13), (20, 17),  # finger curl (tip to MCP)
    (8, 0), (12, 0), (16, 0), (20, 0),    # finger extension (tip to wrist)
]


def add_geometric_features(X_flat: np.ndarray) -> np.ndarray:
    """Append pairwise Euclidean distances to wrist-normalized (N, 63) landmarks."""
    pts = X_flat.reshape(-1, 21, 3)
    dists = [np.linalg.norm(pts[:, i, :] - pts[:, j, :], axis=1, keepdims=True) for i, j in DIST_PAIRS]
    # Index-tip vs middle-tip X gap helps distinguish crossed (R) vs uncrossed (U)
    return np.concatenate([X_flat] + dists, axis=1).astype(np.float32)


def augment_landmarks(X_flat: np.ndarray, y: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Mirror hands (x -> -x), add slight 2D rotation and Gaussian jitter."""
    rng = np.random.default_rng(seed)
    pts = X_flat.reshape(-1, 21, 3)
    aug_X = [pts]
    aug_y = [y]

    # Left/right mirror copy
    mirrored = pts.copy()
    mirrored[:, :, 0] *= -1.0
    aug_X.append(mirrored)
    aug_y.append(y)

    # Small random rotation + jitter copy (helps stock photos at tilted angles)
    angles = rng.uniform(-0.22, 0.22, size=len(pts))
    cos_a, sin_a = np.cos(angles)[:, None], np.sin(angles)[:, None]
    rot = pts.copy()
    x0, y0 = rot[:, :, 0].copy(), rot[:, :, 1].copy()
    rot[:, :, 0] = x0 * cos_a - y0 * sin_a
    rot[:, :, 1] = x0 * sin_a + y0 * cos_a
    rot += rng.normal(0.0, 0.015, size=rot.shape)
    aug_X.append(rot)
    aug_y.append(y)

    return np.concatenate(aug_X, axis=0).reshape(-1, 63).astype(np.float32), np.concatenate(aug_y, axis=0)


class LandmarkMLP(nn.Module):
    def __init__(self, in_features: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "dataset" / "processed" / "asl_landmarks.npz")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models" / "asl_landmark_mlp.pt")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    bundle = np.load(args.data)
    X_raw = bundle["X"].astype(np.float32)
    y_raw = bundle["y"]

    classes = sorted(set(y_raw.tolist()))
    label_map = {c: i for i, c in enumerate(classes)}
    y = np.array([label_map[c] for c in y_raw], dtype=np.int64)

    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_aug, y_train_aug = augment_landmarks(X_train_raw, y_train)
    X_train = add_geometric_features(X_train_aug)
    X_val = add_geometric_features(X_val_raw)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train_aug)),
        batch_size=args.batch_size,
        shuffle=True,
    )

    device = torch.device("cpu")
    model = LandmarkMLP(in_features=X_train.shape[1], num_classes=len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            preds = model(torch.from_numpy(X_val).to(device)).argmax(dim=1).cpu().numpy()
        acc = accuracy_score(y_val, preds)
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs:02d} - val_acc: {acc * 100:.2f}%", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "in_features": int(X_train.shape[1]),
            "label_map": label_map,
            "best_val_acc": float(best_acc),
            "use_geo_features": True,
        },
        args.output,
    )
    print(f"[OK] Saved {args.output} (in_features={X_train.shape[1]}, best val_acc={best_acc * 100:.2f}%)")


if __name__ == "__main__":
    main()
