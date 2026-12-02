"""Configuration for the local ML inference service."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    os.path.join(BASE_DIR, "models", "animal_model.keras"),
)
CLASS_NAMES_PATH = os.getenv(
    "CLASS_NAMES_PATH",
    os.path.join(BASE_DIR, "models", "class_names.json"),
)
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.60"))
MAX_IMAGE_MB = float(os.getenv("MAX_IMAGE_MB", "10"))
MAX_IMAGE_BYTES = int(MAX_IMAGE_MB * 1024 * 1024)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}
