"""Streamlit inference app for Sign Language Recognition (scikit-learn)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
V2_MODEL_PATH = PROJECT_ROOT / "models" / "sign_language_model_v2.joblib"
V1_MODEL_PATH = PROJECT_ROOT / "models" / "sign_language_model.joblib"
RAW_DATASET_DIR = PROJECT_ROOT / "dataset" / "raw"


@st.cache_resource
def load_bundle(model_path: Path):
    return joblib.load(model_path)


def auto_crop_hand(img: Image.Image, margin_ratio: float = 0.18) -> Tuple[Image.Image, str]:
    """Automatically crop around the hand using YCbCr skin-tone detection with center fallback."""
    rgb = img.convert("RGB")
    w, h = rgb.size

    max_side = 512
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        small = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
    else:
        small = rgb

    ycbcr = np.asarray(small.convert("YCbCr"), dtype=np.int16)
    _, cb, cr = ycbcr[:, :, 0], ycbcr[:, :, 1], ycbcr[:, :, 2]

    skin_mask = (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)
    ys, xs = np.where(skin_mask)

    min_pixels = max(100, int(0.01 * small.width * small.height))
    if len(xs) >= min_pixels:
        x0, x1 = int(xs.min() / scale), int(xs.max() / scale)
        y0, y1 = int(ys.min() / scale), int(ys.max() / scale)

        box_w = max(1, x1 - x0)
        box_h = max(1, y1 - y0)
        pad_x = int(box_w * margin_ratio)
        pad_y = int(box_h * margin_ratio)

        left = max(0, x0 - pad_x)
        top = max(0, y0 - pad_y)
        right = min(w, x1 + pad_x)
        bottom = min(h, y1 + pad_y)

        if right - left >= 20 and bottom - top >= 20:
            return rgb.crop((left, top, right, bottom)), "Auto-cropped (hand region detected)"

    fw, fh = int(w * 0.65), int(h * 0.65)
    left = max(0, (w - fw) // 2)
    top = max(0, (h - fh) // 2)
    return rgb.crop((left, top, left + fw, top + fh)), "Auto-cropped (center fallback)"


def preprocess_pil_image(
    img: Image.Image,
    img_size: int = 32,
    pad_square: bool = True,
    auto_contrast: bool = True,
) -> np.ndarray:
    rgb = img.convert("RGB")
    if pad_square:
        side = max(rgb.size)
        rgb = ImageOps.pad(rgb, (side, side), color=(255, 255, 255))
    gray = ImageOps.grayscale(rgb)
    if auto_contrast:
        gray = ImageOps.autocontrast(gray)
    resized = gray.resize((img_size, img_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return arr.reshape(1, -1)


def predict_with_diagnostics(
    img: Image.Image,
    bundle: Dict,
    pad_square: bool = True,
    auto_contrast: bool = True,
) -> Tuple[str, float, float, np.ndarray]:
    scaler = bundle["scaler"]
    model = bundle["model"]
    label_map = bundle["label_map"]
    img_size = int(bundle.get("img_size", 28))
    idx_to_label = {int(v): k for k, v in label_map.items()}

    feat = scaler.transform(
        preprocess_pil_image(img, img_size=img_size, pad_square=pad_square, auto_contrast=auto_contrast)
    )
    probs = model.predict_proba(feat)[0]
    sorted_idx = np.argsort(probs)[::-1]
    best_idx = int(sorted_idx[0])
    second_idx = int(sorted_idx[1]) if len(sorted_idx) > 1 else best_idx

    best_prob = float(probs[best_idx])
    margin = float(probs[best_idx] - probs[second_idx])
    return idx_to_label.get(best_idx, str(best_idx)), best_prob, margin, probs


def main() -> None:
    st.set_page_config(page_title="Sign Language Recognition", layout="centered")
    st.title("Sign Language Recognition")

    model_path = V2_MODEL_PATH if V2_MODEL_PATH.exists() else V1_MODEL_PATH
    if not model_path.exists():
        st.error(f"No model bundle found at `{V2_MODEL_PATH}` or `{V1_MODEL_PATH}`.")
        return

    bundle = load_bundle(model_path)
    img_size = int(bundle.get("img_size", 28))
    num_classes = len(bundle["label_map"])
    idx_to_label = {int(v): k for k, v in bundle["label_map"].items()}

    st.caption(
        f"Loaded `{model_path.name}` ({num_classes} classes, input size {img_size}x{img_size})."
    )

    auto_crop = st.checkbox("Auto-crop hand region", value=True)
    pad_square = st.checkbox(f"Preserve aspect ratio (pad to square before {img_size}x{img_size} resize)", value=True)
    auto_contrast = st.checkbox("Apply auto-contrast normalization", value=True)

    tab_upload, tab_samples = st.tabs(["Upload Image", "Sample Reference Images"])

    with tab_upload:
        uploaded = st.file_uploader("Upload a hand sign image of any resolution (PNG/JPG)", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            raw_img = Image.open(uploaded)
            w, h = raw_img.size

            if auto_crop:
                target_img, crop_status = auto_crop_hand(raw_img)
            else:
                target_img, crop_status = raw_img.convert("RGB"), "Full image (auto-crop off)"

            c1, c2 = st.columns(2)
            with c1:
                st.image(raw_img, caption=f"Original ({w}x{h} px)", width=220)
            with c2:
                st.image(
                    target_img,
                    caption=f"{crop_status} ({target_img.size[0]}x{target_img.size[1]} px)",
                    width=220,
                )

            pred_label, conf, margin, probs = predict_with_diagnostics(
                target_img, bundle, pad_square=pad_square, auto_contrast=auto_contrast
            )

            st.success(f"Predicted Label: **{pred_label}** (Confidence: {conf:.2%} | Margin over #2: {margin:.2%})")

            if conf < 0.65 or margin < 0.35:
                st.warning(
                    "Low confidence or close runner-up — check lighting, hand framing, or whether the sign matches the trained classes."
                )

            top_k = np.argsort(probs)[::-1][:5]
            st.write("Top 5 predictions:")
            for i in top_k:
                st.write(f"- **{idx_to_label.get(int(i), str(i))}**: {probs[int(i)]:.2%}")

    with tab_samples:
        sample_imgs = sorted(RAW_DATASET_DIR.rglob("*.png")) + sorted(RAW_DATASET_DIR.rglob("*.PNG"))
        if not sample_imgs:
            st.info("No PNG reference images found under `dataset\\raw`.")
        else:
            chosen = st.selectbox("Pick a sample image", sample_imgs, format_func=lambda p: p.name)
            image = Image.open(chosen)
            st.image(image, caption=chosen.name, width=260)
            if st.button("Predict Selected Image"):
                pred_label, conf, margin, _ = predict_with_diagnostics(
                    image, bundle, pad_square=pad_square, auto_contrast=auto_contrast
                )
                st.success(f"Predicted Label: **{pred_label}** (Confidence: {conf:.2%} | Margin over #2: {margin:.2%})")


if __name__ == "__main__":
    main()
