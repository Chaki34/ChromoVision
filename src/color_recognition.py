"""
ChromoVision - Color Recognition Engine
Implements a 68-color reference database and 4 recognition methods:
RGB nearest-neighbor, Circular HSV, CIELAB Delta E (CIEDE2000), and Combined.
"""

import math
import cv2
import numpy as np
from skimage.color import rgb2lab, deltaE_ciede2000


# Curated 68-Color Database: (Color Name, (R, G, B), Color Family)
RAW_COLOR_DATABASE = [
    # --- Red & Red Shades ---
    ("Red", (220, 20, 20), "Red"),
    ("Crimson", (200, 30, 50), "Red"),
    ("Scarlet", (240, 45, 25), "Red"),
    ("Dark Red", (139, 0, 0), "Red"),
    ("Maroon", (128, 0, 32), "Red"),
    ("Burgundy", (115, 20, 45), "Red"),
    ("Brick Red", (178, 58, 52), "Red"),
    ("Coral", (255, 115, 85), "Red"),
    ("Salmon", (245, 130, 118), "Red"),
    ("Tomato", (245, 85, 60), "Red"),

    # --- Blue & Blue Shades ---
    ("Blue", (25, 65, 225), "Blue"),
    ("Royal Blue", (65, 105, 225), "Blue"),
    ("Cobalt Blue", (25, 85, 195), "Blue"),
    ("Navy Blue", (15, 30, 115), "Blue"),
    ("Midnight Blue", (25, 25, 95), "Blue"),
    ("Sky Blue", (115, 195, 240), "Blue"),
    ("Baby Blue", (155, 210, 245), "Blue"),
    ("Dodger Blue", (30, 144, 255), "Blue"),
    ("Steel Blue", (70, 130, 180), "Blue"),
    ("Indigo", (75, 0, 130), "Blue"),
    ("Slate Blue", (105, 90, 205), "Blue"),
    ("Denim Blue", (45, 90, 145), "Blue"),

    # --- Green & Green Shades ---
    ("Green", (35, 155, 55), "Green"),
    ("Emerald", (45, 175, 85), "Green"),
    ("Lime Green", (125, 215, 45), "Green"),
    ("Chartreuse", (170, 235, 35), "Green"),
    ("Forest Green", (34, 115, 42), "Green"),
    ("Dark Green", (12, 75, 25), "Green"),
    ("Olive Green", (115, 125, 40), "Green"),
    ("Mint Green", (145, 235, 175), "Green"),
    ("Sea Green", (55, 155, 115), "Green"),
    ("Sage Green", (140, 165, 130), "Green"),
    ("Teal", (0, 128, 128), "Green"),

    # --- Yellow & Orange ---
    ("Yellow", (245, 225, 30), "Yellow"),
    ("Lemon Yellow", (250, 240, 90), "Yellow"),
    ("Gold", (235, 190, 35), "Yellow"),
    ("Amber", (245, 175, 20), "Yellow"),
    ("Mustard", (205, 165, 45), "Yellow"),
    ("Orange", (245, 130, 25), "Orange"),
    ("Dark Orange", (225, 95, 10), "Orange"),
    ("Tangerine", (250, 145, 50), "Orange"),
    ("Peach", (250, 195, 155), "Orange"),
    ("Apricot", (245, 175, 120), "Orange"),

    # --- Purple & Pink ---
    ("Purple", (135, 40, 165), "Purple"),
    ("Violet", (160, 75, 210), "Purple"),
    ("Lavender", (195, 175, 235), "Purple"),
    ("Plum", (130, 60, 125), "Purple"),
    ("Mauve", (180, 130, 165), "Purple"),
    ("Pink", (245, 165, 195), "Pink"),
    ("Hot Pink", (245, 65, 155), "Pink"),
    ("Rose", (225, 95, 135), "Pink"),
    ("Blush Pink", (245, 200, 205), "Pink"),

    # --- Brown & Beige ---
    ("Brown", (135, 75, 40), "Brown"),
    ("Dark Brown", (80, 45, 25), "Brown"),
    ("Chocolate", (165, 90, 40), "Brown"),
    ("Sienna", (160, 82, 45), "Brown"),
    ("Tan", (205, 170, 125), "Brown"),
    ("Khaki", (195, 180, 125), "Brown"),
    ("Beige", (230, 215, 185), "Beige"),
    ("Cream", (248, 240, 215), "Beige"),
    ("Ivory", (250, 248, 232), "Beige"),

    # --- Black, White & Grey ---
    ("Black", (20, 20, 22), "Achromatic"),
    ("Charcoal", (58, 60, 65), "Achromatic"),
    ("Dark Grey", (95, 98, 102), "Achromatic"),
    ("Grey", (140, 142, 146), "Achromatic"),
    ("Silver", (192, 195, 200), "Achromatic"),
    ("Light Grey", (218, 220, 224), "Achromatic"),
    ("White", (246, 246, 246), "Achromatic"),

    # --- Cyan & Magenta ---
    ("Cyan", (25, 215, 230), "Cyan"),
    ("Aqua", (75, 235, 220), "Cyan"),
    ("Turquoise", (55, 205, 190), "Cyan"),
    ("Magenta", (225, 35, 175), "Magenta"),
    ("Fuchsia", (240, 45, 205), "Magenta"),
]


def _rgb_to_standard_hsv(rgb):
    """Convert (R, G, B) [0-255] to standard HSV: H [0-360], S [0-100], V [0-100]."""
    px = np.uint8([[[rgb[2], rgb[1], rgb[0]]]])
    hsv_cv = cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0, 0]
    return (
        round(float(hsv_cv[0]) * 2.0, 1),
        round(float(hsv_cv[1]) / 255.0 * 100.0, 1),
        round(float(hsv_cv[2]) / 255.0 * 100.0, 1),
    )


def _rgb_to_cie_lab(rgb):
    """Convert (R, G, B) [0-255] to accurate float CIELAB (L* [0-100], a*, b*)."""
    rgb_norm = np.array([[[rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0]]], dtype=np.float64)
    lab = rgb2lab(rgb_norm)[0, 0]
    return (round(float(lab[0]), 2), round(float(lab[1]), 2), round(float(lab[2]), 2))


def build_color_database():
    """Precompute multi-space representations for all named reference colors."""
    entries = []
    for name, rgb, family in RAW_COLOR_DATABASE:
        r, g, b = [int(v) for v in rgb]
        entries.append({
            "name": name,
            "family": family,
            "rgb": (r, g, b),
            "hsv": _rgb_to_standard_hsv((r, g, b)),
            "lab": _rgb_to_cie_lab((r, g, b)),
            "hex": f"#{r:02X}{g:02X}{b:02X}",
        })
    return entries


COLOR_DATABASE = build_color_database()
_DB_RGB = np.array([c["rgb"] for c in COLOR_DATABASE], dtype=np.float64)
_DB_HSV = np.array([c["hsv"] for c in COLOR_DATABASE], dtype=np.float64)
_DB_LAB = np.array([c["lab"] for c in COLOR_DATABASE], dtype=np.float64)


def _compute_rgb_distances(query_rgb):
    q = np.array(query_rgb, dtype=np.float64)
    return np.linalg.norm(_DB_RGB - q, axis=1)


def _compute_hsv_distances(query_hsv):
    """
    Compute perceptually balanced distance in cylindrical HSV space.
    Hue difference is weighted by minimum saturation so low-saturation greys/whites/blacks
    are matched accurately by Saturation & Value without Hue wrap noise.
    """
    qh, qs, qv = query_hsv
    dh_raw = np.abs(_DB_HSV[:, 0] - qh)
    dh = np.minimum(dh_raw, 360.0 - dh_raw) / 180.0  # Normalized [0, 1]

    ds = np.abs(_DB_HSV[:, 1] - qs) / 100.0
    dv = np.abs(_DB_HSV[:, 2] - qv) / 100.0

    # Weight hue importance by effective chromatic saturation
    sat_weight = np.minimum(_DB_HSV[:, 1], qs) / 100.0
    dist = np.sqrt((1.6 * sat_weight * dh) ** 2 + (0.9 * ds) ** 2 + (1.0 * dv) ** 2) * 100.0
    return dist


def _compute_lab_delta_e(query_lab):
    """Compute CIEDE2000 perceptual Delta E distance across all database colors."""
    q = np.tile(np.array(query_lab, dtype=np.float64), (len(COLOR_DATABASE), 1))
    return deltaE_ciede2000(q, _DB_LAB)


def _distance_to_similarity(distance, scale):
    """
    Convert a geometric color distance into an intuitive 0-100% similarity index.
    Note: This is a deterministic geometric similarity metric, not a calibrated AI probability.
    """
    sim = 100.0 * math.exp(-float(distance) / float(scale))
    return round(float(np.clip(sim, 0.0, 100.0)), 1)


def recognize_color(
    rgb,
    method="combined",
    uncertainty_threshold=None,
    top_k=3,
):
    """
    Recognize the closest named color for a given (R, G, B) tuple [0-255].
    Methods:
      - 'rgb'      : Euclidean distance in RGB space
      - 'hsv'      : Cylindrical HSV distance
      - 'lab'      : CIELAB CIEDE2000 perceptual Delta E
      - 'combined' : Weighted fusion of LAB Delta E (55%), HSV (25%), and RGB (20%)
    """
    r, g, b = [int(np.clip(round(v), 0, 255)) for v in rgb]
    query_rgb = (r, g, b)
    query_hsv = _rgb_to_standard_hsv(query_rgb)
    query_lab = _rgb_to_cie_lab(query_rgb)
    query_hex = f"#{r:02X}{g:02X}{b:02X}"

    d_rgb = _compute_rgb_distances(query_rgb)
    d_hsv = _compute_hsv_distances(query_hsv)
    d_lab = _compute_lab_delta_e(query_lab)

    # Normalized [0..1] scale for combined fusion
    d_combined = (
        0.55 * (d_lab / 50.0)
        + 0.25 * (d_hsv / 75.0)
        + 0.20 * (d_rgb / 150.0)
    ) * 50.0  # Scaled to Delta-E-like magnitude

    method_clean = method.lower().strip()
    if method_clean == "rgb":
        distances = d_rgb
        sim_scale = 85.0
        default_uncert = 115.0
    elif method_clean == "hsv":
        distances = d_hsv
        sim_scale = 45.0
        default_uncert = 68.0
    elif method_clean == "lab":
        distances = d_lab
        sim_scale = 18.0
        default_uncert = 28.0
    elif method_clean == "combined":
        distances = d_combined
        sim_scale = 18.0
        default_uncert = 28.0
    else:
        raise ValueError(f"Unsupported recognition method: '{method}'. Choose rgb, hsv, lab, or combined.")

    thresh = default_uncert if uncertainty_threshold is None else float(uncertainty_threshold)

    order = np.argsort(distances)
    best_idx = int(order[0])
    best_entry = COLOR_DATABASE[best_idx]
    best_dist = float(distances[best_idx])
    similarity = _distance_to_similarity(best_dist, sim_scale)

    is_uncertain = (best_dist > thresh) or (similarity < 32.0)
    final_name = "Unknown / Uncertain" if is_uncertain else best_entry["name"]

    top_matches = []
    for idx in order[:max(1, int(top_k))]:
        entry = COLOR_DATABASE[int(idx)]
        dist_val = float(distances[int(idx)])
        top_matches.append({
            "name": entry["name"],
            "family": entry["family"],
            "rgb": entry["rgb"],
            "hex": entry["hex"],
            "distance": round(dist_val, 2),
            "similarity_score": _distance_to_similarity(dist_val, sim_scale),
        })

    return {
        "color_name": final_name,
        "closest_matching_color": best_entry["name"],
        "color_family": best_entry["family"] if not is_uncertain else "Uncertain",
        "closest_reference_rgb": best_entry["rgb"],
        "closest_reference_hex": best_entry["hex"],
        "is_uncertain": bool(is_uncertain),
        "method": method_clean,
        "rgb": query_rgb,
        "hsv": query_hsv,
        "lab": query_lab,
        "hex": query_hex,
        "color_distance": round(best_dist, 2),
        "delta_e_2000": round(float(d_lab[best_idx]), 2),
        "rgb_distance": round(float(d_rgb[best_idx]), 2),
        "hsv_distance": round(float(d_hsv[best_idx]), 2),
        "similarity_score": similarity,
        "score_note": "Geometric color-space similarity index (not calibrated AI probability).",
        "top_matches": top_matches,
    }


def get_color_database():
    """Return the full list of reference color dictionaries."""
    return list(COLOR_DATABASE)
