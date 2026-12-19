"""Extract wrist-normalized 21-point MediaPipe Tasks hand landmarks."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASK = PROJECT_ROOT / "models" / "hand_landmarker.task"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_landmarks(hand_landmarks) -> np.ndarray:
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)
    wrist = coords[0].copy()
    coords -= wrist
    scale = float(np.linalg.norm(coords[9]))  # wrist-to-middle-MCP distance
    if scale > 1e-6:
        coords /= scale
    return coords.reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MediaPipe Tasks hand landmarks.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--task-model", type=Path, default=DEFAULT_TASK)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "dataset" / "processed" / "asl_landmarks.npz")
    parser.add_argument("--max-per-class", type=int, default=300)
    args = parser.parse_args()

    if not args.task_model.exists():
        raise FileNotFoundError(f"Missing task bundle: {args.task_model}")

    base_options = mp_python.BaseOptions(model_asset_path=str(args.task_model))
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )

    class_dirs = sorted([p for p in args.data_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
    X: List[np.ndarray] = []
    y: List[str] = []

    with mp_vision.HandLandmarker.create_from_options(options) as detector:
        for cdir in class_dirs:
            files = [f for f in cdir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS][: args.max_per_class]
            kept = 0
            for fpath in files:
                bgr = cv2.imread(str(fpath))
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = detector.detect(mp_img)
                if not res.hand_landmarks:
                    continue
                X.append(normalize_landmarks(res.hand_landmarks[0]))
                y.append(cdir.name)
                kept += 1
            print(f"  - {cdir.name}: {kept}/{len(files)} hands detected", flush=True)

    if not X:
        raise RuntimeError("No hand landmarks detected. Check --data-dir and --task-model.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, X=np.stack(X, axis=0), y=np.array(y))
    print(f"[OK] Saved {len(y)} landmark samples to {args.output}")


if __name__ == "__main__":
    main()
