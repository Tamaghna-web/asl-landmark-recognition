"""Run inference on image files or folders using sign_language_cnn_pytorch_v1.pt."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageOps
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_cnn_pytorch import IMAGE_EXTS, SignCNN

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "sign_language_cnn_pytorch_v1.pt"


def preprocess_image(image_path: Path, img_size: int) -> torch.Tensor:
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        side = max(rgb.size)
        sq = ImageOps.pad(rgb, (side, side), color=(255, 255, 255))
        resized = sq.resize((img_size, img_size), Image.Resampling.BILINEAR)
        arr = np.transpose(np.asarray(resized, dtype=np.float32) / 255.0, (2, 0, 1))
    return torch.from_numpy(arr).unsqueeze(0)


def collect_images(target: Path) -> List[Path]:
    if not target.exists():
        raise FileNotFoundError(f"Path not found: {target}")
    if target.is_file():
        return [target]
    files = sorted(
        [p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: str(p),
    )
    if not files:
        raise FileNotFoundError(f"No images found under {target}")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict ASL class from image(s) using PyTorch CNN.")
    parser.add_argument("input_path", type=Path, help="Path to an image file or folder of images.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.model_path, map_location=device)

    img_size = int(ckpt.get("img_size", 48))
    label_map = ckpt["label_map"]
    idx_to_label = {int(v): k for k, v in label_map.items()}

    model = SignCNN(num_classes=len(label_map)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    images = collect_images(args.input_path)
    with torch.no_grad():
        for img_path in images:
            x = preprocess_image(img_path, img_size).to(device)
            probs = torch.softmax(model(x), dim=1).squeeze(0).cpu()
            k = min(max(1, args.top_k), probs.numel())
            top_probs, top_idxs = torch.topk(probs, k=k)
            formatted: List[str] = [
                f"{idx_to_label[int(idx)]} ({float(prob) * 100:.2f}%)"
                for prob, idx in zip(top_probs, top_idxs)
            ]
            print(f"{img_path.name}: " + ", ".join(formatted))


if __name__ == "__main__":
    main()
