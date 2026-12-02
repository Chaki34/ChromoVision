"""
ChromoVision - Standalone Flask Web Application
Provides REST API endpoints and renders the 6-page dark-themed dashboard.
"""

import base64
import csv
import datetime
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

# Ensure ChromoVision root is importable
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.preprocessing import preprocess_pipeline
from src.card_detection import detect_color_cards, draw_detected_cards
from src.color_extraction import extract_dominant_color
from src.color_recognition import get_color_database, recognize_color

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # 12 MB upload limit

SAMPLES_DIR = BASE_DIR / "data" / "sample_images"
HISTORY_DIR = BASE_DIR / "outputs" / "history"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
HISTORY_DIR.mkdir(parents=True, exist_ok=True)

# In-memory session detection log (persisted optionally to outputs/history/web_history.json)
HISTORY_LOG = []
MAX_HISTORY = 250


def _encode_bgr_base64(img_bgr, quality=86):
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("Failed to encode image.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _decode_request_image():
    """Decode image from either multipart file upload or JSON base64 payload."""
    if "image" in request.files:
        file_obj = request.files["image"]
        raw = file_obj.read()
        if not raw:
            raise ValueError("Uploaded file is empty.")
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Unsupported or corrupted image file.")
        return img, f"upload:{file_obj.filename or 'image'}"

    payload = request.get_json(silent=True) or {}
    if "sample_name" in payload and payload["sample_name"]:
        sample_path = SAMPLES_DIR / Path(payload["sample_name"]).name
        if not sample_path.exists():
            raise FileNotFoundError(f"Sample image not found: {sample_path.name}")
        img = cv2.imread(str(sample_path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to read sample image.")
        return img, f"sample:{sample_path.name}"

    data_url = payload.get("image_base64", "")
    if not data_url:
        raise ValueError("No image provided.")
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    raw = base64.b64decode(encoded)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid base64 image payload.")
    return img, payload.get("source", "webcam")


def _parse_bool(val, default=True):
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    return str(val).strip().lower() in {"true", "1", "yes", "on"}


# -------------------- Page Routes (6 Pages) --------------------
@app.route("/")
def page_home():
    return render_template("index.html", active_page="home")


@app.route("/detection")
def page_detection():
    return render_template("detection.html", active_page="detection")


@app.route("/upload")
def page_upload():
    samples = sorted([p.name for p in SAMPLES_DIR.glob("*.png")]) if SAMPLES_DIR.exists() else []
    return render_template("upload.html", active_page="upload", samples=samples)


@app.route("/explorer")
def page_explorer():
    return render_template("explorer.html", active_page="explorer")


@app.route("/history")
def page_history():
    return render_template("history.html", active_page="history")


@app.route("/about")
def page_about():
    eval_summary = {}
    summary_path = REPORTS_DIR / "evaluation_summary.json"
    if summary_path.exists():
        try:
            eval_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            eval_summary = {}
    return render_template("about.html", active_page="about", eval_summary=eval_summary)


# -------------------- REST API Endpoints --------------------
@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    try:
        img_bgr, source_label = _decode_request_image()
        params = request.get_json(silent=True) if request.is_json else request.form

        mode = str(params.get("mode", "automatic")).lower()
        method = str(params.get("method", "combined")).lower()
        extraction = str(params.get("extraction", "robust_median")).lower()
        sensitivity = float(params.get("sensitivity", 0.55))
        min_area = int(float(params.get("min_area", 3000)))
        show_boxes = _parse_bool(params.get("show_boxes", True), True)
        show_info = _parse_bool(params.get("show_info", True), True)
        log_history = _parse_bool(params.get("log_history", True), True)

        t0 = time.perf_counter()
        prep = preprocess_pipeline(img_bgr, max_width=640, max_height=480, denoise_method="bilateral")
        frame_bgr = prep["resized_bgr"]
        fh, fw = frame_bgr.shape[:2]

        detected_items = []
        annotated = frame_bgr.copy()
        warped_preview_b64 = None

        if mode == "manual":
            rx = float(params.get("roi_x", 0.30))
            ry = float(params.get("roi_y", 0.30))
            rw_f = float(params.get("roi_w", 0.40))
            rh_f = float(params.get("roi_h", 0.40))

            x1 = int(np.clip(round(rx * fw), 0, fw - 20))
            y1 = int(np.clip(round(ry * fh), 0, fh - 20))
            rw = int(np.clip(round(rw_f * fw), 20, fw - x1))
            rh = int(np.clip(round(rh_f * fh), 20, fh - y1))
            roi_bgr = frame_bgr[y1:y1 + rh, x1:x1 + rw]

            ext = extract_dominant_color(roi_bgr, border_ratio=0.10, method=extraction)
            rec = recognize_color(ext["rgb"], method=method)

            if show_boxes:
                cv2.rectangle(annotated, (x1, y1), (x1 + rw, y1 + rh), (56, 189, 248), 3)
                if show_info:
                    lbl = f"Manual ROI: {rec['color_name']} ({rec['similarity_score']}%)"
                    cv2.putText(annotated, lbl, (x1, max(24, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (56, 189, 248), 2, cv2.LINE_AA)

            warped_preview_b64 = _encode_bgr_base64(roi_bgr)
            detected_items.append({
                "card_id": 1,
                "bbox": [x1, y1, rw, rh],
                "area": rw * rh,
                "recognition": rec,
                "filter_stats": ext["filter_stats"],
            })
        else:
            det = detect_color_cards(frame_bgr, min_area=min_area, sensitivity=sensitivity, max_cards=5)
            for card in det["cards"]:
                ext = extract_dominant_color(card["warped_roi_bgr"], border_ratio=0.20, method=extraction)
                rec = recognize_color(ext["rgb"], method=method)
                card["label"] = (
                    f"#{card['card_id']} {rec['color_name']} ({rec['similarity_score']}%)"
                    if show_info else f"Card #{card['card_id']}"
                )
                if warped_preview_b64 is None:
                    warped_preview_b64 = _encode_bgr_base64(card["warped_roi_bgr"])
                detected_items.append({
                    "card_id": card["card_id"],
                    "bbox": [int(v) for v in card["bbox"]],
                    "area": int(card["area"]),
                    "recognition": rec,
                    "filter_stats": ext["filter_stats"],
                })

            if show_boxes and det["cards"]:
                annotated = draw_detected_cards(annotated, det["cards"], show_boxes=True, show_labels=show_info)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fps = round(1000.0 / elapsed_ms, 1) if elapsed_ms > 0 else 0.0

        if log_history and detected_items:
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for item in detected_items:
                rec = item["recognition"]
                HISTORY_LOG.append({
                    "timestamp": now_str,
                    "source": source_label,
                    "mode": mode,
                    "method": method,
                    "card_id": item["card_id"],
                    "color_name": rec["color_name"],
                    "closest_match": rec["closest_matching_color"],
                    "rgb": list(rec["rgb"]),
                    "hsv": list(rec["hsv"]),
                    "lab": list(rec["lab"]),
                    "hex": rec["hex"],
                    "delta_e_2000": rec["delta_e_2000"],
                    "similarity_score": rec["similarity_score"],
                    "processing_ms": elapsed_ms,
                })
            if len(HISTORY_LOG) > MAX_HISTORY:
                del HISTORY_LOG[:len(HISTORY_LOG) - MAX_HISTORY]

        return jsonify({
            "status": "ok",
            "source": source_label,
            "num_cards": len(detected_items),
            "cards": detected_items,
            "annotated_image": _encode_bgr_base64(annotated),
            "warped_roi_image": warped_preview_b64,
            "processing_ms": elapsed_ms,
            "fps": fps,
        })
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/api/colors", methods=["GET"])
def api_colors():
    db = get_color_database()
    return jsonify({"status": "ok", "count": len(db), "colors": db})


@app.route("/api/lookup_color", methods=["POST"])
def api_lookup_color():
    try:
        data = request.get_json(silent=True) or {}
        if "hex" in data and data["hex"]:
            hx = str(data["hex"]).lstrip("#")
            if len(hx) != 6:
                raise ValueError("HEX must be 6 characters, e.g. #1E90FF.")
            rgb = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
        else:
            rgb = (int(data.get("r", 0)), int(data.get("g", 0)), int(data.get("b", 0)))
        method = str(data.get("method", "combined"))
        rec = recognize_color(rgb, method=method)
        return jsonify({"status": "ok", "result": rec})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/api/samples", methods=["GET"])
def api_samples():
    samples = sorted([p.name for p in SAMPLES_DIR.glob("*.png")]) if SAMPLES_DIR.exists() else []
    return jsonify({"status": "ok", "samples": samples})


@app.route("/api/history", methods=["GET"])
def api_history():
    return jsonify({"status": "ok", "count": len(HISTORY_LOG), "history": list(reversed(HISTORY_LOG))})


@app.route("/api/clear_history", methods=["POST"])
def api_clear_history():
    HISTORY_LOG.clear()
    return jsonify({"status": "ok", "message": "History cleared."})


@app.route("/api/export_csv", methods=["GET"])
def api_export_csv():
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "timestamp", "source", "mode", "method", "card_id", "color_name",
        "closest_match", "rgb", "hsv", "lab", "hex", "delta_e_2000",
        "similarity_score", "processing_ms"
    ])
    for row in HISTORY_LOG:
        writer.writerow([
            row["timestamp"], row["source"], row["mode"], row["method"], row["card_id"],
            row["color_name"], row["closest_match"], row["rgb"], row["hsv"], row["lab"],
            row["hex"], row["delta_e_2000"], row["similarity_score"], row["processing_ms"]
        ])
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=chromovision_history.csv"},
    )


@app.route("/api/stats", methods=["GET"])
def api_stats():
    total = len(HISTORY_LOG)
    unique_colors = len({item["color_name"] for item in HISTORY_LOG})
    avg_ms = round(sum(item["processing_ms"] for item in HISTORY_LOG) / total, 2) if total else 0.0
    avg_fps = round(1000.0 / avg_ms, 1) if avg_ms > 0 else 0.0

    freq_map = {}
    for item in HISTORY_LOG:
        cname = item["color_name"]
        if cname not in freq_map:
            freq_map[cname] = {"count": 0, "hex": item["hex"]}
        freq_map[cname]["count"] += 1

    return jsonify({
        "status": "ok",
        "total_detections": total,
        "unique_colors": unique_colors,
        "avg_processing_ms": avg_ms,
        "avg_fps": avg_fps,
        "database_size": len(get_color_database()),
        "frequency": freq_map,
        "recent": list(reversed(HISTORY_LOG[-6:])),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
