"""
Convert ml_service/models/animal_model.keras to a lightweight TFLite model
(ml_service/models/animal_model.tflite) for PythonAnywhere Free Tier (512 MB disk limit).

Run locally once before pushing to GitHub:
    python ml_service/convert_to_tflite.py
"""

import os
import tensorflow as tf

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
KERAS_PATH = os.path.join(MODELS_DIR, "animal_model.keras")
TFLITE_PATH = os.path.join(MODELS_DIR, "animal_model.tflite")


def _to_float32_config(obj):
    """Recursively replace mixed_float16 DTypePolicy entries with float32 for standard TFLite conversion."""
    if isinstance(obj, dict):
        if obj.get("class_name") == "DTypePolicy" and obj.get("config", {}).get("name") == "mixed_float16":
            return {
                "module": "keras",
                "class_name": "DTypePolicy",
                "config": {"name": "float32"},
                "registered_name": None,
            }
        return {k: _to_float32_config(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_float32_config(v) for v in obj]
    return obj


def main() -> None:
    if not os.path.exists(KERAS_PATH):
        raise FileNotFoundError(f"Keras model not found at {KERAS_PATH}")

    print(f"Loading {KERAS_PATH} ...")
    model = tf.keras.models.load_model(KERAS_PATH)

    print("Converting mixed_float16 graph to float32 for standard TFLite ops ...")
    cfg = _to_float32_config(model.get_config())
    f32_model = type(model).from_config(cfg)
    f32_model.set_weights(model.get_weights())

    converter = tf.lite.TFLiteConverter.from_keras_model(f32_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()

    with open(TFLITE_PATH, "wb") as f:
        f.write(tflite_bytes)

    size_mb = os.path.getsize(TFLITE_PATH) / (1024 * 1024)
    print(f"Saved {TFLITE_PATH} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
