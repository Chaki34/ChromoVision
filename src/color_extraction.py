"""
ChromoVision - Color Extraction Module
Extracts dominant card color from the central ROI with boundary removal
and shadow/highlight resistance.
"""

import cv2
import numpy as np


def extract_central_roi(roi_bgr, border_ratio=0.20):
    """
    Remove outer boundary pixels by cropping the central region of the card ROI.
    Returns (central_roi_bgr, (x1, y1, x2, y2)).
    """
    if roi_bgr is None or roi_bgr.size == 0:
        raise ValueError("ROI image is empty.")

    h, w = roi_bgr.shape[:2]
    border_ratio = float(np.clip(border_ratio, 0.0, 0.42))

    dx = int(round(w * border_ratio))
    dy = int(round(h * border_ratio))

    # Ensure at least a 5x5 core remains
    x1 = min(dx, max(0, (w - 5) // 2))
    y1 = min(dy, max(0, (h - 5) // 2))
    x2 = max(x1 + 5, w - dx)
    y2 = max(y1 + 5, h - dy)
    x2 = min(x2, w)
    y2 = min(y2, h)

    central = roi_bgr[y1:y2, x1:x2]
    return central, (x1, y1, x2, y2)


def filter_shadows_and_highlights(
    central_roi_bgr,
    low_pct=15.0,
    high_pct=85.0,
    glare_l_thresh=235,
    glare_s_ratio=0.45,
):
    """
    Filter localized shadows and specular highlights inside the central ROI.
    Uses adaptive CIELAB L* trimming when illumination variance is non-trivial,
    plus specular glare detection (very high L* paired with washed-out saturation).
    Returns (filtered_pixels_bgr, keep_mask_2d, stats_dict).
    """
    h, w = central_roi_bgr.shape[:2]
    lab = cv2.cvtColor(central_roi_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(central_roi_bgr, cv2.COLOR_BGR2HSV)

    L = lab[:, :, 0].astype(np.float32)
    S = hsv[:, :, 1].astype(np.float32)

    keep_mask = np.ones((h, w), dtype=bool)
    l_std = float(np.std(L))
    l_p15, l_p50, l_p85 = np.percentile(L, [low_pct, 50.0, high_pct])
    s_med = float(np.median(S))

    # 1. Trim shadow/highlight tails only if lighting varies noticeably across the card
    shadow_mask = np.zeros((h, w), dtype=bool)
    highlight_mask = np.zeros((h, w), dtype=bool)

    if l_std > 8.0 or (l_p85 - l_p15) > 18.0:
        shadow_mask = L < l_p15
        highlight_mask = L > l_p85
        keep_mask &= (~shadow_mask) & (~highlight_mask)

    # 2. Detect localized specular glare on saturated cards
    if s_med > 45.0:
        glare_mask = (L > glare_l_thresh) & (S < s_med * glare_s_ratio)
        highlight_mask |= glare_mask
        keep_mask &= (~glare_mask)

    total_pixels = h * w
    kept_count = int(np.count_nonzero(keep_mask))

    # Safety fallback: if filtering was too aggressive, revert to middle 50% L*
    if kept_count < max(25, int(0.25 * total_pixels)):
        p25, p75 = np.percentile(L, [25.0, 75.0])
        keep_mask = (L >= p25) & (L <= p75)
        if np.count_nonzero(keep_mask) < 10:
            keep_mask = np.ones((h, w), dtype=bool)

    filtered_bgr = central_roi_bgr[keep_mask]
    stats = {
        "total_pixels": int(total_pixels),
        "kept_pixels": int(np.count_nonzero(keep_mask)),
        "shadow_rejected_pct": round(100.0 * float(np.count_nonzero(shadow_mask)) / total_pixels, 1),
        "highlight_rejected_pct": round(100.0 * float(np.count_nonzero(highlight_mask)) / total_pixels, 1),
        "lightness_std": round(l_std, 2),
    }
    return filtered_bgr, keep_mask, stats


def compute_kmeans_dominant_bgr(pixels_bgr, k=3, max_samples=2500):
    """
    Find the dominant color center in BGR space using fast OpenCV K-Means clustering.
    """
    if len(pixels_bgr) == 0:
        raise ValueError("No pixels provided for K-Means.")

    if len(pixels_bgr) > max_samples:
        idx = np.linspace(0, len(pixels_bgr) - 1, max_samples, dtype=np.int32)
        sample = pixels_bgr[idx]
    else:
        sample = pixels_bgr

    k = max(1, min(int(k), len(sample)))
    data = np.float32(sample)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        data, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS
    )

    counts = np.bincount(labels.flatten(), minlength=k)
    dominant_idx = int(np.argmax(counts))
    dominant_bgr = np.clip(np.round(centers[dominant_idx]), 0, 255).astype(np.uint8)
    return tuple(int(v) for v in dominant_bgr), {
        "clusters_bgr": [tuple(int(v) for v in np.clip(np.round(c), 0, 255)) for c in centers],
        "cluster_weights": [round(float(c) / float(len(labels)), 3) for c in counts],
    }


def bgr_tuple_to_color_spaces(bgr_tuple):
    """
    Convert a single (B, G, R) 0-255 tuple into RGB, standard HSV, OpenCV HSV,
    standard CIELAB, OpenCV CIELAB, and HEX string.
    """
    b, g, r = [int(np.clip(c, 0, 255)) for c in bgr_tuple]
    pixel_bgr = np.uint8([[[b, g, r]]])

    hsv_cv = cv2.cvtColor(pixel_bgr, cv2.COLOR_BGR2HSV)[0, 0]
    lab_cv = cv2.cvtColor(pixel_bgr, cv2.COLOR_BGR2LAB)[0, 0]

    # Standard human-readable HSV: H [0..360], S [0..100], V [0..100]
    h_deg = round(float(hsv_cv[0]) * 2.0, 1)
    s_pct = round(float(hsv_cv[1]) / 255.0 * 100.0, 1)
    v_pct = round(float(hsv_cv[2]) / 255.0 * 100.0, 1)

    # Standard CIELAB: L* [0..100], a* [-128..127], b* [-128..127]
    L_std = round(float(lab_cv[0]) * (100.0 / 255.0), 2)
    a_std = round(float(lab_cv[1]) - 128.0, 2)
    b_std = round(float(lab_cv[2]) - 128.0, 2)

    hex_code = f"#{r:02X}{g:02X}{b:02X}"

    return {
        "rgb": (r, g, b),
        "bgr": (b, g, r),
        "hsv": (h_deg, s_pct, v_pct),
        "hsv_cv": (int(hsv_cv[0]), int(hsv_cv[1]), int(hsv_cv[2])),
        "lab": (L_std, a_std, b_std),
        "lab_cv": (int(lab_cv[0]), int(lab_cv[1]), int(lab_cv[2])),
        "hex": hex_code,
    }


def extract_dominant_color(
    roi_bgr,
    border_ratio=0.20,
    method="robust_median",
    k_clusters=3,
    use_illumination_filter=True,
):
    """
    Extract color representations from a card ROI.
    Supported methods:
      - 'mean'          : Mean RGB of central ROI
      - 'median'        : Median RGB of central ROI
      - 'robust_median' : Shadow/highlight-filtered Median RGB (recommended default)
      - 'kmeans'        : Shadow/highlight-filtered K-Means dominant cluster center
    """
    central_bgr, crop_box = extract_central_roi(roi_bgr, border_ratio=border_ratio)
    all_pixels_bgr = central_bgr.reshape(-1, 3)

    mean_raw_bgr = tuple(int(round(v)) for v in np.mean(all_pixels_bgr, axis=0))
    median_raw_bgr = tuple(int(round(v)) for v in np.median(all_pixels_bgr, axis=0))

    if use_illumination_filter:
        filtered_bgr, keep_mask, filter_stats = filter_shadows_and_highlights(central_bgr)
    else:
        filtered_bgr = all_pixels_bgr
        keep_mask = np.ones(central_bgr.shape[:2], dtype=bool)
        filter_stats = {
            "total_pixels": int(len(all_pixels_bgr)),
            "kept_pixels": int(len(all_pixels_bgr)),
            "shadow_rejected_pct": 0.0,
            "highlight_rejected_pct": 0.0,
            "lightness_std": round(float(np.std(cv2.cvtColor(central_bgr, cv2.COLOR_BGR2LAB)[:, :, 0])), 2),
        }

    robust_median_bgr = tuple(int(round(v)) for v in np.median(filtered_bgr, axis=0))
    robust_mean_bgr = tuple(int(round(v)) for v in np.mean(filtered_bgr, axis=0))

    kmeans_info = None
    method_clean = method.lower().strip()
    if method_clean == "mean":
        chosen_bgr = mean_raw_bgr
    elif method_clean == "median":
        chosen_bgr = median_raw_bgr
    elif method_clean == "robust_median":
        chosen_bgr = robust_median_bgr
    elif method_clean == "kmeans":
        chosen_bgr, kmeans_info = compute_kmeans_dominant_bgr(filtered_bgr, k=k_clusters)
    else:
        raise ValueError(f"Unsupported extraction method: {method}")

    spaces = bgr_tuple_to_color_spaces(chosen_bgr)

    return {
        **spaces,
        "method": method_clean,
        "mean_rgb": (mean_raw_bgr[2], mean_raw_bgr[1], mean_raw_bgr[0]),
        "median_rgb": (median_raw_bgr[2], median_raw_bgr[1], median_raw_bgr[0]),
        "robust_median_rgb": (robust_median_bgr[2], robust_median_bgr[1], robust_median_bgr[0]),
        "robust_mean_rgb": (robust_mean_bgr[2], robust_mean_bgr[1], robust_mean_bgr[0]),
        "kmeans_info": kmeans_info,
        "central_roi_bgr": central_bgr,
        "crop_box": crop_box,
        "keep_mask": keep_mask,
        "filter_stats": filter_stats,
    }
