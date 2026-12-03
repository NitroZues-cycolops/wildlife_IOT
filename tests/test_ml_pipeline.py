"""Tests for the ML inference service and main backend upload/classification pipeline."""

import io
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ML_DIR = ROOT / "ml_service"
BACKEND_DIR = ROOT / "backend"


def _make_jpeg_bytes(color=(120, 140, 100), size=(224, 224)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_ml_service_normal_non_image_too_large_and_low_confidence():
    sys.path.insert(0, str(ML_DIR))
    try:
        import main as ml_main
        import config as ml_config

        with TestClient(ml_main.app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"
            assert health.json()["classes_count"] == 15

            # 1. Normal image
            sample_path = BACKEND_DIR / "uploads" / "20261202_045746_195599_1.jpeg"
            img_bytes = sample_path.read_bytes() if sample_path.exists() else _make_jpeg_bytes()
            resp = client.post(
                "/predict",
                files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert "label" in body
            assert 0.0 <= body["confidence"] <= 1.0
            assert isinstance(body["is_unknown"], bool)
            assert len(body["top_predictions"]) == 3

            # 2. Non-image file
            bad_resp = client.post(
                "/predict",
                files={"file": ("notes.txt", b"not an image", "text/plain")},
            )
            assert bad_resp.status_code == 400

            # 3. Too-large file
            orig_max = ml_main.MAX_IMAGE_BYTES
            ml_main.MAX_IMAGE_BYTES = 100
            try:
                large_resp = client.post(
                    "/predict",
                    files={"file": ("big.jpg", b"x" * 200, "image/jpeg")},
                )
                assert large_resp.status_code == 413
            finally:
                ml_main.MAX_IMAGE_BYTES = orig_max

            # 4. Low-confidence image -> Unknown animal
            arr = ml_main.preprocess_image(_make_jpeg_bytes())
            low_conf_result = ml_main.predict_from_array(arr, threshold=0.9999)
            assert low_conf_result["is_unknown"] is True
            assert low_conf_result["label"] == "Unknown animal"
    finally:
        if str(ML_DIR) in sys.path:
            sys.path.remove(str(ML_DIR))


def test_backend_upload_validation_and_forwarding():
    # Clear cached module names so backend imports cleanly
    for mod in list(sys.modules):
        if mod in {"main", "config", "model_service", "ml_client"}:
            del sys.modules[mod]

    sys.path.insert(0, str(BACKEND_DIR))
    try:
        import main as backend_main

        with TestClient(backend_main.app) as client:
            # Non-image rejected
            r_bad = client.post(
                "/api/upload",
                files={"file": ("readme.txt", b"hello", "text/plain")},
            )
            assert r_bad.status_code == 400

            # Too-large rejected
            orig_max = backend_main.MAX_UPLOAD_BYTES
            backend_main.MAX_UPLOAD_BYTES = 50
            try:
                r_big = client.post(
                    "/api/upload",
                    files={"file": ("large.jpg", b"a" * 100, "image/jpeg")},
                )
                assert r_big.status_code == 413
            finally:
                backend_main.MAX_UPLOAD_BYTES = orig_max

            # Low-confidence mocked ML response stored and returned cleanly
            mock_low = {
                "label": "Unknown animal",
                "confidence": 0.42,
                "is_unknown": True,
                "top_predictions": [
                    {"label": "Tiger", "confidence": 0.42},
                    {"label": "Lion", "confidence": 0.31},
                    {"label": "Cat", "confidence": 0.15},
                ],
            }
            with patch("main.predict_image", new=AsyncMock(return_value=mock_low)):
                r_ok = client.post(
                    "/api/upload",
                    files={"file": ("test_low.jpg", _make_jpeg_bytes(), "image/jpeg")},
                )
            assert r_ok.status_code == 200
            data = r_ok.json()
            assert data["label"] == "Unknown animal"
            assert data["is_unknown"] is True
            assert data["confidence"] == 0.42
            assert len(data["top_predictions"]) == 3

            # Reset clears detections and uploaded images
            r_reset = client.delete("/api/detections")
            assert r_reset.status_code == 200
            assert r_reset.json()["status"] == "ok"

            r_list = client.get("/api/detections")
            assert r_list.status_code == 200
            assert r_list.json()["detections"] == []
    finally:
        if str(BACKEND_DIR) in sys.path:
            sys.path.remove(str(BACKEND_DIR))


def test_motion_endpoint_and_capture_folder_watcher(tmp_path):
    """Verify ESP8266 POST /motion state and autonomous captures/ folder uploader."""
    for mod in list(sys.modules):
        if mod in {"main", "config", "model_service", "ml_client", "capture"}:
            del sys.modules[mod]

    sys.path.insert(0, str(BACKEND_DIR))
    sys.path.insert(0, str(ROOT))
    try:
        import httpx
        import main as backend_main
        import capture as capture_mod

        with TestClient(backend_main.app) as client:
            # Armed -> /motion sets webcam_pending and increments motion_seq
            r_arm = client.post("/api/arm", json={"armed": True})
            assert r_arm.status_code == 200
            seq_before = r_arm.json()["motion_seq"]

            r_motion = client.post("/motion", json={"event": "motion"})
            assert r_motion.status_code == 200
            assert r_motion.json()["capture"] is True

            r_status = client.get("/api/status")
            assert r_status.status_code == 200
            assert r_status.json()["webcam_pending"] is True
            assert r_status.json()["motion_seq"] == seq_before + 1

            # Disarmed -> /motion refuses capture
            client.post("/api/arm", json={"armed": False})
            r_disarmed = client.post("/motion", json={"event": "motion"})
            assert r_disarmed.status_code == 200
            assert r_disarmed.json()["capture"] is False
            client.post("/api/arm", json={"armed": True})

            # Autonomous captures/ folder watcher uploads new image once via /api/upload
            cap_dir = tmp_path / "captures"
            cap_dir.mkdir()
            img_file = cap_dir / "test_capture.jpg"
            img_file.write_bytes(_make_jpeg_bytes())
            manifest_path = str(cap_dir / capture_mod.MANIFEST_FILENAME)

            mock_pred = {
                "label": "Deer",
                "confidence": 0.91,
                "is_unknown": False,
                "top_predictions": [
                    {"label": "Deer", "confidence": 0.91},
                    {"label": "Horse", "confidence": 0.05},
                    {"label": "Cow", "confidence": 0.02},
                ],
            }
            with patch("main.predict_image", new=AsyncMock(return_value=mock_pred)):
                count_first = capture_mod.process_captures_once(
                    str(cap_dir),
                    "",
                    manifest_path,
                    client,
                    settle_seconds=0.0,
                )
                count_second = capture_mod.process_captures_once(
                    str(cap_dir),
                    "",
                    manifest_path,
                    client,
                    settle_seconds=0.0,
                )

            assert count_first == 1
            assert count_second == 0  # Deduplicated by manifest

            r_list = client.get("/api/detections")
            assert r_list.status_code == 200
            detections = r_list.json()["detections"]
            assert len(detections) == 1
            assert detections[0]["predicted_class"] == "Deer"
            assert client.get("/api/status").json()["webcam_pending"] is False

            client.delete("/api/detections")
    finally:
        for p in (str(BACKEND_DIR), str(ROOT)):
            if p in sys.path:
                sys.path.remove(p)
