"""Streamlit UI for ASL recognition: MediaPipe Landmark MLP (uploads) + SignCNN v2 (benchmark)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CNN_PATH = PROJECT_ROOT / "models" / "sign_language_cnn_pytorch_v2.pt"
DEFAULT_MLP_PATH = PROJECT_ROOT / "models" / "asl_landmark_mlp.pt"
DEFAULT_TASK_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
DEFAULT_TEST_DIR = PROJECT_ROOT / "dataset" / "raw" / "asl_alphabet" / "asl_alphabet_test"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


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


@st.cache_resource
def load_mlp_bundle(mlp_path_str: str):
    ckpt = torch.load(Path(mlp_path_str), map_location="cpu")
    label_map: Dict[str, int] = ckpt["label_map"]
    idx_to_label = {int(v): k for k, v in label_map.items()}
    model = LandmarkMLP(int(ckpt["in_features"]), len(label_map))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, idx_to_label


@st.cache_resource
def load_cnn_bundle(cnn_path_str: str):
    ckpt = torch.load(Path(cnn_path_str), map_location="cpu")
    img_size = int(ckpt.get("img_size", 64))
    label_map: Dict[str, int] = ckpt["label_map"]
    idx_to_label = {int(v): k for k, v in label_map.items()}
    model = SignCNN(num_classes=len(label_map))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, idx_to_label, img_size


def extract_and_draw_landmarks(image: Image.Image, task_path: Path) -> Tuple[Optional[np.ndarray], Image.Image]:
    rgb = np.asarray(image.convert("RGB"))
    annotated = rgb.copy()
    base_options = mp_python.BaseOptions(model_asset_path=str(task_path))
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    with mp_vision.HandLandmarker.create_from_options(options) as detector:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = detector.detect(mp_img)
        if not res.hand_landmarks:
            return None, image.convert("RGB")
        lms = res.hand_landmarks[0]
        h, w = annotated.shape[:2]
        for lm in lms:
            cv2.circle(annotated, (int(lm.x * w), int(lm.y * h)), max(3, min(w, h) // 120), (0, 255, 120), -1)
        coords = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
        coords -= coords[0].copy()
        scale = float(np.linalg.norm(coords[9]))
        if scale > 1e-6:
            coords /= scale
        return coords.reshape(-1), Image.fromarray(annotated)


DIST_PAIRS = [
    (4, 8), (8, 12), (12, 16), (16, 20),
    (4, 12), (4, 16), (4, 20),
    (8, 5), (12, 9), (16, 13), (20, 17),
    (8, 0), (12, 0), (16, 0), (20, 0),
]

def predict_mlp(features: np.ndarray, model: nn.Module, idx_to_label: Dict[int, str], top_k: int = 5) -> List[Tuple[str, float]]:
    pts = features.reshape(21, 3)
    dists = np.array([float(np.linalg.norm(pts[i] - pts[j])) for i, j in DIST_PAIRS], dtype=np.float32)
    feat_vec = np.concatenate([features, dists], axis=0)
    x = torch.from_numpy(feat_vec).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).squeeze(0).cpu().numpy()
    order = np.argsort(probs)[::-1][: max(1, min(top_k, len(probs)))]
    return [(idx_to_label[int(i)], float(probs[int(i)])) for i in order]


def predict_cnn(image: Image.Image, model: nn.Module, idx_to_label: Dict[int, str], img_size: int, top_k: int = 5) -> List[Tuple[str, float]]:
    rgb = image.convert("RGB")
    side = max(rgb.size)
    sq = ImageOps.pad(rgb, (side, side), color=(255, 255, 255))
    resized = sq.resize((img_size, img_size), Image.Resampling.BILINEAR)
    arr = np.transpose(np.asarray(resized, dtype=np.float32) / 255.0, (2, 0, 1))
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(arr).unsqueeze(0)), dim=1).squeeze(0).cpu().numpy()
    order = np.argsort(probs)[::-1][: max(1, min(top_k, len(probs)))]
    return [(idx_to_label[int(i)], float(probs[int(i)])) for i in order]


def main() -> None:
    st.set_page_config(page_title="ASL Sign Studio", page_icon="✋", layout="wide")
    st.title("ASL Sign Language Studio")
    st.caption("Uses MediaPipe 21-point landmarks + MLP for real-world uploads, and SignCNN v2 for the Kaggle test benchmark.")

    with st.sidebar:
        mode = st.radio("Mode", ["Upload Photo (Landmark MLP)", "asl_alphabet_test (CNN v2)"])
        top_k = st.slider("Top-K", 1, 10, 5)
        min_conf = st.slider("Min Top-1 Confidence (%)", 40, 99, 70) / 100.0

    if mode == "Upload Photo (Landmark MLP)":
        if not DEFAULT_MLP_PATH.exists():
            st.error(f"Missing `{DEFAULT_MLP_PATH}`. Run `python scripts/train_landmark_mlp.py` first.")
            return
        uploaded = st.file_uploader("Upload a hand sign photo", type=["jpg", "jpeg", "png", "bmp", "webp"])
        if uploaded is None:
            st.info("Upload any hand sign photo to run MediaPipe landmark recognition.")
            return

        pil_image = ImageOps.exif_transpose(Image.open(uploaded))
        features, annotated = extract_and_draw_landmarks(pil_image, DEFAULT_TASK_PATH)

        c1, c2 = st.columns([1, 1.2], gap="large")
        with c1:
            st.subheader("Detected Hand Landmarks")
            st.image(annotated, caption=uploaded.name, use_container_width=True)

        with c2:
            st.subheader("Prediction")
            if features is None:
                st.warning("No hand skeleton detected. Try a clearer, well-lit hand photo.")
                return
            model, idx_to_label = load_mlp_bundle(str(DEFAULT_MLP_PATH))
            results = predict_mlp(features, model, idx_to_label, top_k=top_k)
            best_label, best_prob = results[0]
            if best_prob >= min_conf:
                st.success(f"Predicted Sign: **{best_label}** ({best_prob * 100:.2f}%)")
            else:
                st.warning(f"Low confidence (closest: **{best_label}** at {best_prob * 100:.2f}%)")
            st.bar_chart({k: round(v * 100, 2) for k, v in results}, height=220)
            st.dataframe(
                [{"Class": k, "Confidence (%)": round(v * 100, 2)} for k, v in results],
                use_container_width=True,
                hide_index=True,
            )
    else:
        if not DEFAULT_TEST_DIR.exists():
            st.warning(f"Folder not found: `{DEFAULT_TEST_DIR}`")
            return
        files = sorted([p for p in DEFAULT_TEST_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS])
        chosen = st.selectbox("Select test image", [p.name for p in files])
        pil_image = ImageOps.exif_transpose(Image.open(DEFAULT_TEST_DIR / chosen))
        model, idx_to_label, img_size = load_cnn_bundle(str(DEFAULT_CNN_PATH))
        results = predict_cnn(pil_image, model, idx_to_label, img_size, top_k=top_k)
        best_label, best_prob = results[0]

        c1, c2 = st.columns([1, 1.2], gap="large")
        with c1:
            st.image(pil_image, caption=chosen, use_container_width=True)
        with c2:
            st.success(f"Predicted Sign: **{best_label}** ({best_prob * 100:.2f}%)")
            st.bar_chart({k: round(v * 100, 2) for k, v in results}, height=220)
            st.dataframe(
                [{"Class": k, "Confidence (%)": round(v * 100, 2)} for k, v in results],
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()
