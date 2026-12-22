"""Turn a crack mask into measurements and a severity level."""
import cv2
import numpy as np
from skimage.morphology import skeletonize


# Types of infrastructure the app understands, and the parts (elements) of each.
STRUCTURES = {
    "Building": ["Wall", "Column", "Beam", "Slab / ceiling", "Plaster", "Foundation / plinth"],
    "Road / pavement": ["Asphalt surface", "Concrete surface", "Footpath", "Kerb / divider"],
    "Bridge / flyover": ["Deck", "Pier", "Girder / beam", "Abutment", "Railing / parapet"],
    "Water structure (tank, dam, canal)": ["Tank wall", "Dam face", "Canal lining", "Spillway"],
    "Tunnel / culvert": ["Lining wall", "Crown (roof)", "Floor"],
    "Retaining wall": ["Wall face", "Top (coping)"],
    "Heritage / masonry": ["Stone wall", "Brick wall", "Arch / dome"],
    "Other": ["Other"],
}
# Failure here would hurt many people or be costly to fix, so grading is one level stricter.
CRITICAL = {"Bridge / flyover", "Water structure (tank, dam, canal)", "Tunnel / culvert"}
LEVELS = ["Low", "Medium", "High"]


def measure_cracks(mask, mm_per_px=None, structure="Building"):
    """mask: 2-D array, crack pixels > 0. mm_per_px: optional scale (e.g. from a ruler in the photo).
    structure: one of STRUCTURES, used to adjust the severity."""
    mask = (mask > 0).astype(np.uint8)
    h, w = mask.shape
    crack_px = int(mask.sum())

    # number of separate cracks
    n_labels, _ = cv2.connectedComponents(mask)
    count = n_labels - 1

    # length = number of pixels on the crack's centre line
    length_px = int(skeletonize(mask.astype(bool)).sum())

    # max width = 2 x largest distance from a crack pixel to the edge of the crack
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    max_width_px = float(dist.max() * 2)

    result = {
        "crack_count": count,
        "area_percent": round(100 * crack_px / (h * w), 2),
        "length_px": length_px,
        "max_width_px": round(max_width_px, 1),
    }
    if mm_per_px:
        result["length_mm"] = round(length_px * mm_per_px, 1)
        result["max_width_mm"] = round(max_width_px * mm_per_px, 2)
    result["severity"], result["action"] = grade(result, structure)
    return result


def grade(m, structure="Building"):
    """Simple project rules (not an official standard). Uses width in mm if known, else area %.
    Critical structures are raised one level, because the consequence of failure is higher."""
    if m["crack_count"] == 0:
        return "None", "No crack found. No action needed."
    if "max_width_mm" in m:
        w = m["max_width_mm"]
        level = "Low" if w < 1 else "Medium" if w <= 3 else "High"
    else:
        a = m["area_percent"]
        level = "Low" if a < 1 else "Medium" if a <= 5 else "High"
    if structure in CRITICAL:
        level = LEVELS[min(LEVELS.index(level) + 1, 2)]
    actions = {
        "Low": "Hairline crack. Monitor; re-inspect in 6 months.",
        "Medium": "Visible crack. Seal or repair within 1 to 3 months.",
        "High": "Wide or extensive cracking. Urgent inspection by a structural engineer.",
    }
    action = actions[level]
    if structure in CRITICAL:
        action += " Critical structure: report it to the authority that maintains it."
    return level, action
