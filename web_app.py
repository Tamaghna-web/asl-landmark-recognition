import io
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

app = FastAPI(title="ASL Recognition Web App")

MODEL_PATH = Path("models/asl_landmark_mlp.pt")
TASK_MODEL_PATH = Path("models/hand_landmarker.task")

checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
classes = list(checkpoint["classes"])

class LandmarkMLP(nn.Module):
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)

in_features = checkpoint.get("in_features", 78)
model = LandmarkMLP(in_features=in_features, num_classes=len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

base_options = mp_python.BaseOptions(model_asset_path=str(TASK_MODEL_PATH))
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
)
detector = vision.HandLandmarker.create_from_options(options)

def extract_78_features(landmarks) -> np.ndarray:
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    wrist = pts[0]
    rel = pts - wrist
    scale = np.max(np.linalg.norm(rel, axis=1)) + 1e-6
    norm = rel / scale
    flat63 = norm.flatten()

    key_idx = [0, 4, 8, 12, 16, 20]
    dists = []
    for i in range(len(key_idx)):
        for j in range(i + 1, len(key_idx)):
            dists.append(np.linalg.norm(norm[key_idx[i]] - norm[key_idx[j]]))
    return np.concatenate([flat63, np.array(dists, dtype=np.float32)])

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    rgb = np.array(img)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_img)

    if not result.hand_landmarks:
        return JSONResponse({"detected": False, "message": "No hand detected in image."})

    lms = result.hand_landmarks[0]
    feats = extract_78_features(lms)
    if in_features == 63:
        feats = feats[:63]

    with torch.no_grad():
        logits = model(torch.tensor(feats).unsqueeze(0))
        probs = torch.softmax(logits, dim=1)[0].numpy()

    top_idx = np.argsort(probs)[::-1][:5]
    top5 = [{"label": classes[i], "confidence": round(float(probs[i]) * 100, 2)} for i in top_idx]

    top1_label = top5[0]["label"]
    top1_conf = top5[0]["confidence"] / 100.0
    top2_conf = top5[1]["confidence"] / 100.0 if len(top5) > 1 else 0.0

    if top1_label.lower() == "other":
        status = "non_asl"
    elif top1_conf >= 0.85 and (top1_conf - top2_conf) >= 0.25:
        status = "confident"
    else:
        status = "uncertain"

    return JSONResponse({
        "detected": True,
        "status": status,
        "prediction": top1_label,
        "confidence": top5[0]["confidence"],
        "top5": top5,
        "landmarks": [{"x": lm.x, "y": lm.y} for lm in lms],
    })
