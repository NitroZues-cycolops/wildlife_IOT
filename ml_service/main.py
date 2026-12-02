"""Local FastAPI ML inference service for animal image classification."""

import io
import json
import os
from contextlib import asynccontextmanager

# Force CPU-only inference
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from config import (
    ALLOWED_CONTENT_TYPES,
    ALLOWED_EXTENSIONS,
    CLASS_NAMES_PATH,
    CONFIDENCE_THRESHOLD,
    MAX_IMAGE_BYTES,
    MODEL_PATH,
)

_model = None
_class_names: list[str] = []


def load_artifacts() -> None:
    """Load the Keras model and class names once at startup."""
    global _model, _class_names
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        _class_names = json.load(f)
    if not isinstance(_class_names, list) or not _class_names:
        raise RuntimeError("Invalid class names configuration.")
    _model = tf.keras.models.load_model(MODEL_PATH)


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Decode bytes with Pillow, convert to RGB, resize to 224x224, return raw 0-255 float32 (1, 224, 224, 3)."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or corrupted image file.") from exc
    return np.expand_dims(arr, axis=0)


def predict_from_array(arr: np.ndarray, threshold: float | None = None) -> dict:
    """Run model inference and format top-3 predictions with unknown-threshold handling."""
    if _model is None or not _class_names:
        raise RuntimeError("Model is not loaded.")

    thresh = CONFIDENCE_THRESHOLD if threshold is None else threshold
    probs = _model.predict(arr, verbose=0)[0]
    sorted_indices = np.argsort(probs)[::-1]

    top_predictions = [
        {
            "label": _class_names[int(idx)],
            "confidence": round(float(probs[int(idx)]), 4),
        }
        for idx in sorted_indices[:3]
    ]

    top_idx = int(sorted_indices[0])
    top_conf = round(float(probs[top_idx]), 4)
    is_unknown = top_conf < thresh
    label = "Unknown animal" if is_unknown else _class_names[top_idx]

    return {
        "label": label,
        "confidence": top_conf,
        "is_unknown": is_unknown,
        "top_predictions": top_predictions,
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(title="Animal Classifier ML Service", lifespan=lifespan)


@app.get("/health")
async def health():
    if _model is None or not _class_names:
        raise HTTPException(status_code=503, detail="Model service is not ready.")
    return {"status": "ok", "classes_count": len(_class_names)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    content_type = (file.content_type or "").lower()
    if ext not in ALLOWED_EXTENSIONS and content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a JPG or PNG image.",
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image file is too large. Maximum allowed size is 10 MB.",
        )

    try:
        arr = preprocess_image(contents)
        return predict_from_array(arr)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Classification failed. Please try another image.",
        ) from exc
