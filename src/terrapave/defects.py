"""
Canonical road-defect taxonomy shared by the detector, the quality score and the renderer.

The class names below are the labels TerraPave models are trained with. RDD2022 codes are
mapped onto them by ``scripts/prepare_rdd2022.py``.
"""

from typing import Optional

from .types import Color

# RDD2022 damage code -> TerraPave class name
RDD2022_CLASS_MAP: dict[str, str] = {
    "D00": "longitudinal_crack",
    "D10": "transverse_crack",
    "D20": "alligator_crack",
    "D40": "pothole",
}

# Order defines the YOLO class index used for training.
DEFECT_CLASSES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]

# Per-class severity weight w_i used by the Pavement Quality Index.
# These are heuristic weights (not calibrated against PCI/ASTM D6433 surveys).
SEVERITY_WEIGHTS: dict[str, float] = {
    "pothole": 0.45,
    "manhole_subsidence": 0.35,
    "alligator_crack": 0.30,
    "transverse_crack": 0.20,
    "longitudinal_crack": 0.15,
    "crack": 0.20,
    "debris": 0.15,
}

DEFAULT_SEVERITY_WEIGHT = 0.10

# BGR colours for rendering.
CLASS_COLORS: dict[str, Color] = {
    "pothole": (0, 0, 240),
    "manhole_subsidence": (0, 75, 255),
    "alligator_crack": (0, 140, 255),
    "transverse_crack": (0, 200, 255),
    "longitudinal_crack": (0, 225, 255),
    "crack": (0, 180, 255),
    "debris": (0, 220, 100),
}
NON_DEFECT_COLOR: Color = (160, 160, 160)


def match_defect(class_name: str) -> Optional[str]:
    """Return the canonical defect key that ``class_name`` refers to, or None if it is not a defect."""
    name = class_name.lower()
    # Longest key first so "alligator_crack" wins over the generic "crack".
    for key in sorted(SEVERITY_WEIGHTS, key=len, reverse=True):
        if key in name:
            return key
    return None


def severity_weight(class_name: str) -> float:
    key = match_defect(class_name)
    return SEVERITY_WEIGHTS[key] if key else DEFAULT_SEVERITY_WEIGHT


def class_color(class_name: str, is_defect: bool = True) -> Color:
    if not is_defect:
        return NON_DEFECT_COLOR
    key = match_defect(class_name)
    return CLASS_COLORS.get(key, (255, 255, 255)) if key else (255, 255, 255)
