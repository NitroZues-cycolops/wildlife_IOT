"""
Species metadata and lighting condition utilities for the Wildlife Camera Trap backend.

Class names are loaded dynamically from class_names.json (the single source of truth).
"""

import json
from typing import Dict

import numpy as np
from PIL import Image

from config import CLASS_NAMES_PATH


def load_class_names() -> list[str]:
    """Load the ordered list of animal classes from class_names.json."""
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        names = json.load(f)
    if not isinstance(names, list) or not names:
        raise RuntimeError("class_names.json must contain a non-empty JSON list.")
    return names


ANIMAL_CLASSES: list[str] = load_class_names()

ANIMAL_PROFILES: Dict[str, Dict[str, str]] = {
    "Bear": {
        "scientific_name": "Ursidae",
        "diet": "Omnivore",
        "activity_pattern": "Diurnal / Crepuscular",
        "conservation_status": "Varies by species",
        "habitat": "Temperate, boreal, and mountain forests",
        "description": (
            "Bears are large, heavy-bodied mammals with keen olfaction and strong forelimbs adapted for foraging. "
            "Most species consume a seasonal mix of berries, roots, insects, and small vertebrates."
        ),
    },
    "Bird": {
        "scientific_name": "Aves",
        "diet": "Omnivore",
        "activity_pattern": "Diurnal",
        "conservation_status": "Varies by species",
        "habitat": "Woodlands, wetlands, grasslands, and coastal zones",
        "description": (
            "Wild birds occupy nearly every terrestrial and aquatic niche, playing key roles in seed dispersal and insect control. "
            "Camera traps commonly record ground-foraging species near forest clearings and waterholes."
        ),
    },
    "Cat": {
        "scientific_name": "Felis catus",
        "diet": "Carnivore",
        "activity_pattern": "Crepuscular / Nocturnal",
        "conservation_status": "Least Concern",
        "habitat": "Forest edges, scrubland, and peri-urban corridors",
        "description": (
            "Small felids are agile, solitary hunters equipped with retractile claws and acute low-light vision. "
            "Free-ranging cats frequently patrol trail edges during dusk and night hours."
        ),
    },
    "Cow": {
        "scientific_name": "Bos taurus",
        "diet": "Herbivore",
        "activity_pattern": "Diurnal",
        "conservation_status": "Domesticated",
        "habitat": "Pastures, open grasslands, and forest buffer zones",
        "description": (
            "Domestic and free-grazing cattle are large ruminant herbivores that travel in small herds. "
            "Camera traps near reserve boundaries often detect them moving along grazing trails."
        ),
    },
    "Deer": {
        "scientific_name": "Cervidae",
        "diet": "Herbivore",
        "activity_pattern": "Crepuscular / Diurnal",
        "conservation_status": "Least Concern",
        "habitat": "Forest edges, meadows, and riverine woodlands",
        "description": (
            "Deer are slender, hoofed ruminants known for their alertness and seasonal antlers in males. "
            "They graze and browse along forest clearings, especially around dawn and dusk."
        ),
    },
    "Dog": {
        "scientific_name": "Canis lupus familiaris",
        "diet": "Omnivore",
        "activity_pattern": "Diurnal / Crepuscular",
        "conservation_status": "Domesticated",
        "habitat": "Human settlements, agricultural edges, and forest trails",
        "description": (
            "Canids rely on strong endurance, social coordination, and scent tracking to navigate large territories. "
            "Free-roaming dogs are frequently captured on wildlife trails bordering rural habitats."
        ),
    },
    "Dolphin": {
        "scientific_name": "Delphinidae",
        "diet": "Carnivore",
        "activity_pattern": "Diurnal / Nocturnal",
        "conservation_status": "Varies by species",
        "habitat": "Coastal waters, estuaries, and open oceans",
        "description": (
            "Dolphins are highly social marine mammals that navigate and hunt using biological echolocation. "
            "They travel in coordinated pods and surface regularly to breathe."
        ),
    },
    "Elephant": {
        "scientific_name": "Elephantidae",
        "diet": "Herbivore",
        "activity_pattern": "Diurnal / Crepuscular",
        "conservation_status": "Endangered",
        "habitat": "Deciduous forests, savannas, and river valleys",
        "description": (
            "Elephants are keystone megaherbivores that shape forest and savanna ecosystems by clearing paths and dispersing seeds. "
            "Matriarchal herds migrate across wide corridors in search of browse, grasses, and water."
        ),
    },
    "Giraffe": {
        "scientific_name": "Giraffa camelopardalis",
        "diet": "Herbivore",
        "activity_pattern": "Diurnal",
        "conservation_status": "Vulnerable",
        "habitat": "Open savannas, dry woodlands, and acacia shrublands",
        "description": (
            "Giraffes are the tallest terrestrial mammals, using their long necks and prehensile tongues to browse high tree canopies. "
            "Their spotted coat pattern provides effective camouflage against dappled woodland light."
        ),
    },
    "Horse": {
        "scientific_name": "Equus ferus caballus",
        "diet": "Herbivore",
        "activity_pattern": "Diurnal",
        "conservation_status": "Domesticated",
        "habitat": "Grasslands, steppes, and open meadows",
        "description": (
            "Horses are fast-running, herd-living ungulates adapted to open grazing landscapes. "
            "They rely on keen hearing and panoramic vision to detect approaching predators."
        ),
    },
    "Kangaroo": {
        "scientific_name": "Macropodidae",
        "diet": "Herbivore",
        "activity_pattern": "Crepuscular / Nocturnal",
        "conservation_status": "Least Concern",
        "habitat": "Open woodlands, scrublands, and grassy plains",
        "description": (
            "Kangaroos are large marsupials specialized for bipedal hopping using powerful hind limbs and a balancing tail. "
            "They rest in shade during midday heat and graze actively from dusk through early morning."
        ),
    },
    "Lion": {
        "scientific_name": "Panthera leo",
        "diet": "Carnivore",
        "activity_pattern": "Nocturnal / Crepuscular",
        "conservation_status": "Vulnerable",
        "habitat": "Savannas, dry deciduous forests, and open grasslands",
        "description": (
            "Lions are apex felids that live in structured social groups known as prides. "
            "They conserve energy during the day and conduct most cooperative hunting under low-light conditions."
        ),
    },
    "Panda": {
        "scientific_name": "Ailuropoda melanoleuca",
        "diet": "Herbivore",
        "activity_pattern": "Diurnal / Crepuscular",
        "conservation_status": "Vulnerable",
        "habitat": "Temperate montane bamboo forests",
        "description": (
            "The giant panda is a distinctive black-and-white bear whose diet consists almost entirely of bamboo shoots and leaves. "
            "It spends much of the day foraging slowly through cool, misty mountain forests."
        ),
    },
    "Tiger": {
        "scientific_name": "Panthera tigris",
        "diet": "Carnivore",
        "activity_pattern": "Crepuscular / Nocturnal",
        "conservation_status": "Endangered",
        "habitat": "Dense tropical forests, grasslands, and mangrove swamps",
        "description": (
            "The tiger is a solitary apex predator recognizable by dark vertical stripes on orange-brown fur. "
            "It relies on stealth and dense cover to ambush large ungulate prey."
        ),
    },
    "Zebra": {
        "scientific_name": "Equus quagga",
        "diet": "Herbivore",
        "activity_pattern": "Diurnal",
        "conservation_status": "Near Threatened",
        "habitat": "Savannas, treeless grasslands, and open woodlands",
        "description": (
            "Zebras are wild equids distinguished by unique black-and-white stripe patterns on each individual. "
            "They graze in herds and often associate with other herbivores for shared predator vigilance."
        ),
    },
}


def detect_lighting_condition(image_path: str) -> str:
    """Estimate Daylight vs Low-Light / Night IR from mean grayscale brightness."""
    with Image.open(image_path) as img:
        gray = img.convert("L")
        pixels = np.asarray(gray, dtype=np.float32)
        mean_brightness = float(np.mean(pixels))

    if mean_brightness < 75.0:
        return "Low-Light / Night IR"
    return "Daylight"


def get_profile(species_name: str | None) -> Dict[str, str] | None:
    """Return species profile metadata if available."""
    if not species_name:
        return None
    return ANIMAL_PROFILES.get(species_name)
