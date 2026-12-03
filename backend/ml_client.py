"""HTTP client for calling the local ML inference service, with lightweight embedded fallback for PythonAnywhere Free."""

import io
import json
import os
import threading

import httpx
import numpy as np
from PIL import Image, UnidentifiedImageError

from config import (
    CLASS_NAMES_PATH,
    CONFIDENCE_THRESHOLD,
    ML_MODE,
    ML_SERVICE_URL,
    ML_TIMEOUT_SECONDS,
    MODEL_PATH,
    TFLITE_MODEL_PATH,
)

_embedded_lock = threading.Lock()
_embedded_model = None
_embedded_interpreter = None
_embedded_input_idx = None
_embedded_output_idx = None
_embedded_classes: list[str] = []


class MLServiceError(Exception):
    """Friendly error raised when the ML inference service fails or is unreachable."""

    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        self.message = message
        super().__init__(message)


def _get_tflite_interpreter(model_path: str):
    """Load TFLite Interpreter using ai-edge-litert, tflite-runtime, or tensorflow.lite."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter

    interp = Interpreter(model_path=model_path)
    interp.allocate_tensors()
    return interp


def _load_embedded_artifacts() -> None:
    """Load TFLite (preferred on PythonAnywhere Free) or Keras model once in-process."""
    global _embedded_model, _embedded_interpreter, _embedded_input_idx, _embedded_output_idx, _embedded_classes
    if (_embedded_interpreter is not None or _embedded_model is not None) and _embedded_classes:
        return
    with _embedded_lock:
        if (_embedded_interpreter is not None or _embedded_model is not None) and _embedded_classes:
            return

        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            _embedded_classes = json.load(f)

        if os.path.exists(TFLITE_MODEL_PATH):
            interp = _get_tflite_interpreter(TFLITE_MODEL_PATH)
            _embedded_input_idx = interp.get_input_details()[0]["index"]
            _embedded_output_idx = interp.get_output_details()[0]["index"]
            _embedded_interpreter = interp
        else:
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
            import tensorflow as tf
            _embedded_model = tf.keras.models.load_model(MODEL_PATH)


def _predict_embedded_sync(image_bytes: bytes) -> dict:
    """Run CPU-only inference in-process using TFLite or Keras with identical preprocessing."""
    _load_embedded_artifacts()
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32)
    except (UnidentifiedImageError, OSError) as exc:
        raise MLServiceError(400, "Invalid or corrupted image file.") from exc

    batch = np.expand_dims(arr, axis=0)

    if _embedded_interpreter is not None:
        with _embedded_lock:
            _embedded_interpreter.set_tensor(_embedded_input_idx, batch)
            _embedded_interpreter.invoke()
            probs = _embedded_interpreter.get_tensor(_embedded_output_idx)[0]
    else:
        probs = _embedded_model.predict(batch, verbose=0)[0]

    sorted_indices = np.argsort(probs)[::-1]

    top_predictions = [
        {
            "label": _embedded_classes[int(idx)],
            "confidence": round(float(probs[int(idx)]), 4),
        }
        for idx in sorted_indices[:3]
    ]
    top_idx = int(sorted_indices[0])
    top_conf = round(float(probs[top_idx]), 4)
    is_unknown = top_conf < CONFIDENCE_THRESHOLD
    label = "Unknown animal" if is_unknown else _embedded_classes[top_idx]

    return {
        "label": label,
        "confidence": top_conf,
        "is_unknown": is_unknown,
        "top_predictions": top_predictions,
    }


async def predict_image(image_bytes: bytes, filename: str, content_type: str | None = None) -> dict:
    """Predict animal species via HTTP ML service (local) or embedded inference (PythonAnywhere)."""
    if ML_MODE == "embedded":
        try:
            return _predict_embedded_sync(image_bytes)
        except MLServiceError:
            raise
        except Exception as exc:
            raise MLServiceError(500, "Classification failed. Please try another image.") from exc

    url = f"{ML_SERVICE_URL}/predict"
    files = {
        "file": (
            filename or "capture.jpg",
            image_bytes,
            content_type or "image/jpeg",
        )
    }

    try:
        async with httpx.AsyncClient(timeout=ML_TIMEOUT_SECONDS) as client:
            response = await client.post(url, files=files)
    except httpx.TimeoutException as exc:
        raise MLServiceError(504, "Classification service timed out. Please try again.") from exc
    except httpx.RequestError as exc:
        raise MLServiceError(
            503,
            "Classification service is unavailable. Please ensure the ML service is running.",
        ) from exc

    if response.status_code >= 400:
        detail = "Classification failed. Please try another image."
        try:
            payload = response.json()
            if isinstance(payload, dict) and isinstance(payload.get("detail"), str):
                detail = payload["detail"]
        except ValueError:
            pass
        status = response.status_code if response.status_code in (400, 413) else 502
        raise MLServiceError(status, detail)

    try:
        data = response.json()
    except ValueError as exc:
        raise MLServiceError(502, "Received an invalid response from the classification service.") from exc

    return {
        "label": data["label"],
        "confidence": float(data["confidence"]),
        "is_unknown": bool(data["is_unknown"]),
        "top_predictions": data.get("top_predictions", []),
    }


async def check_ml_health() -> bool:
    """Return True if the ML backend (HTTP service or embedded model) is ready."""
    if ML_MODE == "embedded":
        has_model = os.path.exists(TFLITE_MODEL_PATH) or os.path.exists(MODEL_PATH)
        return has_model and os.path.exists(CLASS_NAMES_PATH)

    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{ML_SERVICE_URL}/health")
            return resp.status_code == 200
    except httpx.RequestError:
        return False
