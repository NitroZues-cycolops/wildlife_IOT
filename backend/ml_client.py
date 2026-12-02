"""HTTP client for calling the local ML inference service."""

import httpx

from config import ML_SERVICE_URL, ML_TIMEOUT_SECONDS


class MLServiceError(Exception):
    """Friendly error raised when the ML inference service fails or is unreachable."""

    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        self.message = message
        super().__init__(message)


async def predict_image(image_bytes: bytes, filename: str, content_type: str | None = None) -> dict:
    """Send an image to the local ML service /predict endpoint and return its JSON result."""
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
    """Return True if the local ML service /health endpoint responds with 200 OK."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{ML_SERVICE_URL}/health")
            return resp.status_code == 200
    except httpx.RequestError:
        return False
