"""
ChromoVision - Physical Color Card Detection Module
Detects rectangular physical color cards, extracts ROIs, and applies perspective correction.
"""

import cv2
import numpy as np


def order_points(pts):
    """
    Order 4 corner coordinates deterministically as:
    [top-left, top-right, bottom-right, bottom-left].
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # Top-left has smallest x+y
    rect[2] = pts[np.argmax(s)]   # Bottom-right has largest x+y

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # Top-right has smallest y-x
    rect[3] = pts[np.argmax(diff)]  # Bottom-left has largest y-x
    return rect


def four_point_perspective_transform(image, pts, max_warp_dim=320):
    """
    Warp a tilted 4-corner card region into a flat, top-down rectangular ROI.
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(1, int(round(max(width_a, width_b))))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(1, int(round(max(height_a, height_b))))

    # Cap warped ROI dimensions for fast downstream processing while keeping aspect ratio
    scale = min(1.0, max_warp_dim / float(max(max_width, max_height)))
    out_w = max(20, int(round(max_width * scale)))
    out_h = max(20, int(round(max_height * scale)))

    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, (out_w, out_h), flags=cv2.INTER_LINEAR)
    return warped


def _auto_canny(channel, sensitivity=0.5):
    """
    Compute Canny edges using image median statistics and user sensitivity [0.1, 1.0].
    Higher sensitivity lowers thresholds to detect subtler card edges.
    """
    sensitivity = float(np.clip(sensitivity, 0.1, 1.0))
    v = float(np.median(channel))
    sigma = 0.33 * (1.4 - sensitivity)
    lower = int(max(5, (1.0 - sigma) * v))
    upper = int(min(255, max(lower + 25, (1.0 + sigma) * v)))
    return cv2.Canny(channel, lower, upper)


def compute_edge_map(image_bgr, sensitivity=0.5, use_chroma_edges=True):
    """
    Convert to grayscale and compute a clean edge map combining luminance
    and optional CIELAB chromaticity channels for reliable color-card boundaries.
    """
    blurred = cv2.bilateralFilter(image_bgr, d=7, sigmaColor=50, sigmaSpace=50)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    edges = _auto_canny(gray, sensitivity=sensitivity)

    if use_chroma_edges:
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
        edges_a = _auto_canny(lab[:, :, 1], sensitivity=sensitivity)
        edges_b = _auto_canny(lab[:, :, 2], sensitivity=sensitivity)
        edges = cv2.bitwise_or(edges, cv2.bitwise_or(edges_a, edges_b))

    # Close minor edge gaps along card borders
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    return gray, closed_edges


def _bbox_iou(box_a, box_b):
    """Compute Intersection-over-Union between two (x, y, w, h) bounding boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / float(union) if union > 0 else 0.0


def evaluate_card_contour(
    contour,
    image_shape,
    min_area=3000,
    max_area_ratio=0.85,
    min_aspect=0.35,
    max_aspect=2.85,
    min_rectangularity=0.72,
    min_solidity=0.85,
):
    """
    Validate whether a contour represents a rectangular physical color card.
    Returns a metadata dict if valid, otherwise None.
    """
    img_h, img_w = image_shape[:2]
    frame_area = float(img_h * img_w)

    area = cv2.contourArea(contour)
    if area < min_area or area > max_area_ratio * frame_area:
        return None

    peri = cv2.arcLength(contour, True)
    if peri <= 0:
        return None

    approx = cv2.approxPolyDP(contour, 0.025 * peri, True)
    num_vertices = len(approx)

    # Reject non-quadrilateral / highly irregular shapes (e.g., circles, hands, clutter)
    if num_vertices < 4 or num_vertices > 6:
        return None

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area <= 0:
        return None
    solidity = area / hull_area
    if solidity < min_solidity:
        return None

    min_rect = cv2.minAreaRect(contour)
    (cx, cy), (rw, rh), angle = min_rect
    if rw < 15 or rh < 15:
        return None

    rect_area = rw * rh
    rectangularity = area / rect_area if rect_area > 0 else 0.0
    if rectangularity < min_rectangularity:
        return None

    # Aspect ratio normalized as >= 1.0 (major / minor axis) and also check bounds
    aspect = max(rw, rh) / max(1.0, min(rw, rh))
    if aspect > max_aspect or (1.0 / aspect) < min_aspect:
        return None

    # Use crisp 4-point approx if available and convex; otherwise use oriented minAreaRect box
    if num_vertices == 4 and cv2.isContourConvex(approx):
        quad_points = order_points(approx.reshape(4, 2))
    else:
        quad_points = order_points(cv2.boxPoints(min_rect))

    # Ensure corner coordinates stay within image bounds
    quad_points[:, 0] = np.clip(quad_points[:, 0], 0, img_w - 1)
    quad_points[:, 1] = np.clip(quad_points[:, 1], 0, img_h - 1)

    bbox = cv2.boundingRect(quad_points.astype(np.int32))
    # Reject degenerate bounding box spanning nearly the entire frame border
    if bbox[2] >= 0.96 * img_w and bbox[3] >= 0.96 * img_h:
        return None

    return {
        "contour": contour,
        "quad_points": quad_points,
        "bbox": bbox,  # (x, y, w, h)
        "center": (int(round(cx)), int(round(cy))),
        "area": float(area),
        "rect_size": (float(rw), float(rh)),
        "angle": float(angle),
        "aspect_ratio": float(aspect),
        "rectangularity": float(rectangularity),
        "solidity": float(solidity),
        "vertices": int(num_vertices),
    }


def detect_color_cards(
    image_bgr,
    min_area=3000,
    sensitivity=0.5,
    max_cards=5,
    use_chroma_edges=True,
):
    """
    Detect physical rectangular color cards in a BGR image and extract perspective-corrected ROIs.
    Returns a dictionary containing detected cards, intermediate edge/gray maps, and annotated preview.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty.")

    gray, edges = compute_edge_map(
        image_bgr, sensitivity=sensitivity, use_chroma_edges=use_chroma_edges
    )

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        card_meta = evaluate_card_contour(cnt, image_bgr.shape, min_area=min_area)
        if card_meta is not None:
            candidates.append(card_meta)

    # Sort largest area first and suppress nested/duplicate detections via IoU
    candidates.sort(key=lambda c: c["area"], reverse=True)
    accepted = []
    for cand in candidates:
        is_duplicate = any(_bbox_iou(cand["bbox"], prev["bbox"]) > 0.65 for prev in accepted)
        if not is_duplicate:
            warped_roi = four_point_perspective_transform(image_bgr, cand["quad_points"])
            cand["warped_roi_bgr"] = warped_roi
            cand["card_id"] = len(accepted) + 1
            accepted.append(cand)
        if len(accepted) >= max_cards:
            break

    annotated = draw_detected_cards(image_bgr, accepted, show_boxes=True, show_labels=True)

    return {
        "cards": accepted,
        "num_cards": len(accepted),
        "all_contours_count": len(contours),
        "gray": gray,
        "edges": edges,
        "annotated_bgr": annotated,
    }


def draw_detected_cards(image_bgr, cards, show_boxes=True, show_labels=True):
    """Draw oriented card boundaries, corner markers, and IDs on a copy of the image."""
    canvas = image_bgr.copy()
    if not show_boxes or not cards:
        return canvas

    for idx, card in enumerate(cards):
        pts = card["quad_points"].astype(np.int32)
        color = (0, 255, 140) if idx == 0 else (255, 190, 0)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=3)

        for pt in pts:
            cv2.circle(canvas, tuple(pt), 5, (0, 120, 255), -1)

        if show_labels:
            x, y, w, h = card["bbox"]
            label = card.get("label", f"Card #{card.get('card_id', idx + 1)} ({int(card['area'])}px)")
            ty = max(24, y - 8)
            cv2.putText(
                canvas, label, (x, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 23, 42), 4, cv2.LINE_AA
            )
            cv2.putText(
                canvas, label, (x, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
            )

    return canvas
