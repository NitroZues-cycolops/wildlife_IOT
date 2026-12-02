"""
Model & Species Info Service for Wildlife Camera Trap.

Provides:
- ANIMAL_PROFILES: Local dictionary of Indian forest wildlife species metadata.
- detect_lighting_condition(image_path): Estimates Daylight vs Low-Light / Night IR.
- predict_animal(image_path): Classifies wildlife images with a 70% confidence threshold.
  Includes a working mock predictor for immediate local testing and clear
  placeholders for loading a trained TensorFlow/Keras (.h5 or .keras) CNN model.
"""

import hashlib
import os
from typing import Dict, Any
import numpy as np
from PIL import Image

CONFIDENCE_THRESHOLD = 70.0

ANIMAL_CLASSES = [
    "Tiger",
    "Leopard",
    "Spotted Deer",
    "Wild Boar",
    "Indian Elephant",
    "Peacock",
    "Sloth Bear",
    "Gaur",
]

ANIMAL_PROFILES: Dict[str, Dict[str, str]] = {
    "Tiger": {
        "scientific_name": "Panthera tigris tigris",
        "diet": "Carnivore",
        "activity_pattern": "Crepuscular / Nocturnal",
        "conservation_status": "Endangered",
        "habitat": "Dense tropical forests, grasslands, and mangrove swamps",
        "description": (
            "The Bengal tiger is an apex predator recognizable by its dark vertical stripes on orange-brown fur. "
            "It is solitary and territorial, relying on stealth and dense cover to ambush large ungulate prey."
        ),
    },
    "Leopard": {
        "scientific_name": "Panthera pardus fusca",
        "diet": "Carnivore",
        "activity_pattern": "Nocturnal",
        "conservation_status": "Vulnerable",
        "habitat": "Deciduous forests, scrublands, and rocky hillocks",
        "description": (
            "The Indian leopard is an adaptable big cat known for its rosette-patterned coat and exceptional climbing ability. "
            "It frequently hauls prey into trees to keep it safe from larger scavengers and rival predators."
        ),
    },
    "Spotted Deer": {
        "scientific_name": "Axis axis",
        "diet": "Herbivore",
        "activity_pattern": "Diurnal / Crepuscular",
        "conservation_status": "Least Concern",
        "habitat": "Open grasslands, forest edges, and riverine woodlands",
        "description": (
            "Also known as the chital, this medium-sized deer has a reddish-fawn coat marked with distinct white spots. "
            "They travel in large herds and often forage near langur monkeys to gain early warnings of approaching predators."
        ),
    },
    "Wild Boar": {
        "scientific_name": "Sus scrofa cristatus",
        "diet": "Omnivore",
        "activity_pattern": "Crepuscular / Nocturnal",
        "conservation_status": "Least Concern",
        "habitat": "Forests, grasslands, and agricultural borderlands",
        "description": (
            "The Indian wild boar is a stocky, coarse-haired mammal with a prominent dorsal crest and curved lower tusks. "
            "It plays a vital ecological role by turning over forest soil while rooting for tubers, insects, and fallen fruit."
        ),
    },
    "Indian Elephant": {
        "scientific_name": "Elephas maximus indicus",
        "diet": "Herbivore",
        "activity_pattern": "Diurnal / Crepuscular",
        "conservation_status": "Endangered",
        "habitat": "Moist and dry deciduous forests, bamboo thickets, and grasslands",
        "description": (
            "The Indian elephant is a keystone megaherbivore that shapes forest structure by clearing paths and dispersing seeds. "
            "Matriarchal herds migrate across wide corridors in search of fresh browse, grasses, and reliable water sources."
        ),
    },
    "Peacock": {
        "scientific_name": "Pavo cristatus",
        "diet": "Omnivore",
        "activity_pattern": "Diurnal",
        "conservation_status": "Least Concern",
        "habitat": "Open deciduous forests, scrubland, and cultivated edges",
        "description": (
            "The Indian peafowl is a large ground-dwelling bird famous for the male's iridescent blue plumage and ornate tail train. "
            "It forages on seeds, insects, and small reptiles during the day and roosts high in tall trees at night."
        ),
    },
    "Sloth Bear": {
        "scientific_name": "Melursus ursinus",
        "diet": "Omnivore",
        "activity_pattern": "Nocturnal",
        "conservation_status": "Vulnerable",
        "habitat": "Dry deciduous forests, rocky outcrops, and tall grasslands",
        "description": (
            "The sloth bear has a shaggy black coat, a pale muzzle, and long curved claws adapted for digging into termite mounds. "
            "It uses its specialized snout like a vacuum to extract ants and termites, supplemented by seasonal forest fruits."
        ),
    },
    "Gaur": {
        "scientific_name": "Bos gaurus",
        "diet": "Herbivore",
        "activity_pattern": "Diurnal / Crepuscular",
        "conservation_status": "Vulnerable",
        "habitat": "Evergreen, semi-evergreen, and moist deciduous hill forests",
        "description": (
            "The gaur, or Indian bison, is the largest extant wild bovine, characterized by massive muscular shoulders and pale lower legs. "
            "Small herds graze in forest clearings during cooler hours and retreat into dense hill cover at midday."
        ),
    },
}


# ---------------------------------------------------------------------------
# REAL KERAS / TENSORFLOW MODEL PLACEHOLDER
# ---------------------------------------------------------------------------
# To plug in your trained MobileNetV2 (or custom CNN) model:
# 1. Install tensorflow: `pip install tensorflow`
# 2. Place your model file at `backend/models/wildlife_mobilenetv2.h5` (or .keras)
# 3. Uncomment the loader below:
#
# import tensorflow as tf
# MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "wildlife_mobilenetv2.h5")
# _model = tf.keras.models.load_model(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
#
# def _predict_with_keras(image_path: str) -> tuple[str, float]:
#     img = Image.open(image_path).convert("RGB").resize((224, 224))
#     arr = np.asarray(img, dtype=np.float32) / 255.0
#     arr = np.expand_dims(arr, axis=0)
#     preds = _model.predict(arr, verbose=0)[0]
#     idx = int(np.argmax(preds))
#     confidence = float(preds[idx]) * 100.0
#     return ANIMAL_CLASSES[idx], round(confidence, 1)
# ---------------------------------------------------------------------------


def detect_lighting_condition(image_path: str) -> str:
    """
    Estimate whether a camera-trap capture was taken in Daylight or Low-Light / Night IR
    by computing the mean grayscale brightness using Pillow.
    """
    with Image.open(image_path) as img:
        gray = img.convert("L")
        pixels = np.asarray(gray, dtype=np.float32)
        mean_brightness = float(np.mean(pixels))

    if mean_brightness < 75.0:
        return "Low-Light / Night IR"
    return "Daylight"


def predict_animal(image_path: str) -> Dict[str, Any]:
    """
    Classify the animal in the given image.
    Applies CONFIDENCE_THRESHOLD = 70.0; predictions below threshold are flagged
    as 'Unknown animal' with is_unknown=True.
    """
    # If using a real Keras model, call _predict_with_keras(image_path) here.
    # For immediate local testing without a .h5 file, we use a deterministic
    # mock predictor seeded by the image file's bytes and filename.
    filename = os.path.basename(image_path).lower()

    # Allow test filenames to hint a class (e.g. "tiger_test.jpg") for easy demos
    matched_class = None
    for cls in ANIMAL_CLASSES:
        if cls.lower().replace(" ", "_") in filename or cls.lower().replace(" ", "") in filename:
            matched_class = cls
            break

    with open(image_path, "rb") as f:
        digest = hashlib.sha256(f.read(4096)).digest()

    if matched_class is None:
        matched_class = ANIMAL_CLASSES[digest[0] % len(ANIMAL_CLASSES)]

    # Generate a realistic confidence score between 52.0% and 97.5%
    # Roughly ~25% of arbitrary test images will fall below 70% to exercise the Unknown workflow.
    raw_score = 52.0 + (digest[1] / 255.0) * 45.5
    confidence = round(raw_score, 1)

    if "unknown" in filename:
        confidence = round(48.0 + (digest[1] / 255.0) * 18.0, 1)

    is_unknown = confidence < CONFIDENCE_THRESHOLD
    predicted_class = "Unknown animal" if is_unknown else matched_class

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "is_unknown": is_unknown,
        "profile": None if is_unknown else ANIMAL_PROFILES.get(predicted_class),
    }


def get_profile(species_name: str | None) -> Dict[str, str] | None:
    """Return species profile metadata if available."""
    if not species_name:
        return None
    return ANIMAL_PROFILES.get(species_name)
