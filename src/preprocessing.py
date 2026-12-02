"""
ChromoVision - Image Preprocessing Module
Provides resizing, color space conversions, noise reduction, and normalization.
"""

import cv2
import numpy as np


def _ensure_odd_kernel(k):
    """Ensure kernel dimension is an odd integer >= 3."""
    k = max(3, int(k))
    return k if k % 2 == 1 else k + 1


def validate_image(image):
    """Validate input image as a non-empty 3-channel uint8 BGR array."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy ndarray.")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {image.shape}.")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def resize_image(image_bgr, max_width=640, max_height=480):
    """
    Resize image while preserving aspect ratio so dimensions fit within (max_width, max_height).
    Returns (resized_image, scale_factor).
    """
    img = validate_image(image_bgr)
    h, w = img.shape[:2]
    scale = min(max_width / float(w), max_height / float(h))
    if scale >= 1.0:
        # Upscale only if very small; otherwise keep native resolution up to target bounds
        if w < 320 and h < 240:
            new_w, new_h = int(round(w * scale)), int(round(h * scale))
            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            return resized, scale
        return img.copy(), 1.0

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def bgr_to_rgb(image_bgr):
    """Convert BGR image to RGB."""
    return cv2.cvtColor(validate_image(image_bgr), cv2.COLOR_BGR2RGB)


def rgb_to_hsv(image_rgb):
    """Convert RGB image to OpenCV HSV (H: 0-179, S: 0-255, V: 0-255)."""
    return cv2.cvtColor(validate_image(image_rgb), cv2.COLOR_RGB2HSV)


def rgb_to_lab(image_rgb):
    """Convert RGB image to OpenCV CIELAB (L: 0-255, a: 0-255, b: 0-255)."""
    return cv2.cvtColor(validate_image(image_rgb), cv2.COLOR_RGB2LAB)


def convert_color_spaces(image_bgr):
    """Convert a BGR image into RGB, HSV, and CIELAB representations."""
    bgr = validate_image(image_bgr)
    rgb = bgr_to_rgb(bgr)
    hsv = rgb_to_hsv(rgb)
    lab = rgb_to_lab(rgb)
    return {
        "bgr": bgr,
        "rgb": rgb,
        "hsv": hsv,
        "lab": lab,
    }


def apply_gaussian_blur(image, kernel_size=5, sigma=0):
    """Apply Gaussian smoothing to suppress high-frequency Gaussian noise."""
    k = _ensure_odd_kernel(kernel_size)
    return cv2.GaussianBlur(validate_image(image), (k, k), sigmaX=sigma)


def apply_median_filter(image, kernel_size=5):
    """Apply median filtering to remove salt-and-pepper / impulse noise."""
    k = _ensure_odd_kernel(kernel_size)
    return cv2.medianBlur(validate_image(image), k)


def reduce_noise(image_bgr, method="bilateral", kernel_size=5):
    """
    Noise reduction pipeline supporting:
      - 'gaussian'  : fast Gaussian smoothing
      - 'median'    : impulse-noise removal
      - 'bilateral' : edge-preserving smoothing (best for card boundary retention)
      - 'combined'  : light median + bilateral filtering
    """
    img = validate_image(image_bgr)
    method = method.lower().strip()

    if method == "gaussian":
        return apply_gaussian_blur(img, kernel_size=kernel_size)
    elif method == "median":
        return apply_median_filter(img, kernel_size=kernel_size)
    elif method == "bilateral":
        return cv2.bilateralFilter(img, d=7, sigmaColor=50, sigmaSpace=50)
    elif method == "combined":
        med = apply_median_filter(img, kernel_size=3)
        return cv2.bilateralFilter(med, d=7, sigmaColor=45, sigmaSpace=45)
    else:
        raise ValueError(f"Unsupported noise reduction method: {method}")


def normalize_image(image, mode="float01"):
    """
    Normalize image intensities:
      - 'float01': scale uint8 [0, 255] to float32 [0.0, 1.0]
      - 'minmax_uint8': per-image min-max stretch to uint8 [0, 255]
    """
    img = validate_image(image)
    if mode == "float01":
        return img.astype(np.float32) / 255.0
    elif mode == "minmax_uint8":
        norm = cv2.normalize(img, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        return norm.astype(np.uint8)
    else:
        raise ValueError(f"Unsupported normalization mode: {mode}")


def preprocess_pipeline(
    image_bgr,
    max_width=640,
    max_height=480,
    denoise_method="bilateral",
    kernel_size=5,
):
    """
    Execute the complete ChromoVision preprocessing pipeline.
    Returns a dictionary with resized, filtered, normalized, and multi-color-space images.
    """
    resized_bgr, scale = resize_image(image_bgr, max_width=max_width, max_height=max_height)
    gaussian_bgr = apply_gaussian_blur(resized_bgr, kernel_size=kernel_size)
    median_bgr = apply_median_filter(resized_bgr, kernel_size=kernel_size)
    denoised_bgr = reduce_noise(resized_bgr, method=denoise_method, kernel_size=kernel_size)

    norm_float = normalize_image(denoised_bgr, mode="float01")
    norm_uint8 = normalize_image(denoised_bgr, mode="minmax_uint8")

    spaces = convert_color_spaces(denoised_bgr)

    return {
        "original_shape": image_bgr.shape,
        "scale": scale,
        "resized_bgr": resized_bgr,
        "gaussian_bgr": gaussian_bgr,
        "median_bgr": median_bgr,
        "denoised_bgr": denoised_bgr,
        "normalized_float": norm_float,
        "normalized_uint8": norm_uint8,
        "rgb": spaces["rgb"],
        "hsv": spaces["hsv"],
        "lab": spaces["lab"],
    }
