"""Configuration for the main Wildlife Camera Trap backend."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ML_SERVICE_URL = os.getenv("ML_SERVICE_URL", "http://127.0.0.1:8001").rstrip("/")
ML_TIMEOUT_SECONDS = float(os.getenv("ML_TIMEOUT_SECONDS", "15.0"))
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}
CLASS_NAMES_PATH = os.getenv(
    "CLASS_NAMES_PATH",
    os.path.abspath(os.path.join(BASE_DIR, "..", "ml_service", "models", "class_names.json")),
)
