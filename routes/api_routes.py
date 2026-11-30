"""
Blueprint endpoint REST API (/api/*).
Menangani unggahan gambar, pembaruan editor (warna/rotasi/crop sudut),
ekstraksi teks OCR, serta unduhan file gambar (.png/.jpg) dan teks (.txt).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import uuid

import cv2
from flask import Blueprint, jsonify, request, send_file
import numpy as np

from config import Config
from services.cv_service import (
    build_processed_result,
    clamp_corners,
    decode_image_with_exif,
    detect_document_contour,
    encode_data_url,
    order_points,
    render_edge_contour_preview,
)
from services.ocr_service import OcrServiceError, extract_text_from_session
from services.session_service import get_session, save_session

api_bp = Blueprint("api", __name__, url_prefix="/api")


@api_bp.route("/process", methods=["POST"])
def process_upload():
    """Menerima unggahan JPG/PNG, mendeteksi kontur dokumen, dan menghasilkan pratinjau awal."""
    if "file" not in request.files:
        return jsonify({"error": "Tidak ada file yang diunggah."}), 400

    uploaded = request.files["file"]
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Nama file tidak valid."}), 400

    ext = Path(uploaded.filename).suffix.lower()
    if ext not in Config.ALLOWED_EXTENSIONS:
        return jsonify({"error": "Format file harus JPG, JPEG, atau PNG."}), 400

    raw_bytes = uploaded.read()
    if not raw_bytes:
        return jsonify({"error": "File kosong atau gagal dibaca."}), 400

    try:
        source_img = decode_image_with_exif(raw_bytes)
    except Exception as exc:
        return jsonify({"error": f"Gagal membaca file gambar: {exc}"}), 400

    corners, edged_full, contour_found = detect_document_contour(source_img)
    edge_preview = render_edge_contour_preview(source_img, edged_full, corners, contour_found)

    session_id = uuid.uuid4().hex
    color_mode = request.form.get("color_mode", "enhanced")
    if color_mode not in Config.VALID_COLOR_MODES:
        color_mode = "enhanced"

    session_data = {
        "session_id": session_id,
        "filename": Path(uploaded.filename).stem,
        "source_image": source_img,
        "edged_full": edged_full,
        "auto_corners": corners.copy(),
        "corners": corners.copy(),
        "contour_found": contour_found,
        "rotation": 0,
        "color_mode": color_mode,
    }

    result_img = build_processed_result(session_data)
    save_session(session_id, session_data)

    src_h, src_w = source_img.shape[:2]
    res_h, res_w = result_img.shape[:2]

    return jsonify(
        {
            "session_id": session_id,
            "filename": session_data["filename"],
            "source_width": src_w,
            "source_height": src_h,
            "result_width": res_w,
            "result_height": res_h,
            "corners": corners.tolist(),
            "auto_corners": session_data["auto_corners"].tolist(),
            "contour_found": contour_found,
            "rotation": 0,
            "color_mode": color_mode,
            "original_preview": encode_data_url(source_img, ".jpg", 86),
            "edge_preview": encode_data_url(edge_preview, ".jpg", 86),
            "result_preview": encode_data_url(result_img, ".jpg", 92),
        }
    )


@api_bp.route("/update", methods=["POST"])
def update_document():
    """Memperbarui mode warna, rotasi 90°, atau penyesuaian 4 sudut crop secara in-memory."""
    payload = request.get_json(silent=True) or {}
    session_id = payload.get("session_id")
    session = get_session(session_id)
    if session is None:
        return jsonify({"error": "Sesi dokumen tidak ditemukan atau sudah kedaluwarsa. Silakan unggah ulang."}), 404

    src_img = session["source_image"]
    src_h, src_w = src_img.shape[:2]
    corners_updated = False

    if payload.get("reset_corners"):
        session["corners"] = session["auto_corners"].copy()
        corners_updated = True
    elif "corners" in payload:
        raw_corners = payload["corners"]
        if not isinstance(raw_corners, list) or len(raw_corners) != 4:
            return jsonify({"error": "Koordinat sudut harus berisi tepat 4 titik [x, y]."}), 400
        try:
            pts = np.array(raw_corners, dtype="float32").reshape(4, 2)
        except Exception:
            return jsonify({"error": "Format koordinat sudut tidak valid."}), 400
        session["corners"] = order_points(clamp_corners(pts, src_w, src_h))
        corners_updated = True

    if "rotate_delta" in payload:
        try:
            delta = int(payload["rotate_delta"])
            session["rotation"] = (session["rotation"] + delta) % 360
        except (TypeError, ValueError):
            return jsonify({"error": "Nilai rotasi tidak valid."}), 400
    elif "rotation" in payload:
        try:
            session["rotation"] = int(payload["rotation"]) % 360
        except (TypeError, ValueError):
            return jsonify({"error": "Nilai rotasi tidak valid."}), 400

    if "color_mode" in payload:
        mode = payload["color_mode"]
        if mode not in Config.VALID_COLOR_MODES:
            return jsonify({"error": "Mode warna tidak dikenal."}), 400
        session["color_mode"] = mode

    result_img = build_processed_result(session)
    res_h, res_w = result_img.shape[:2]

    response_data = {
        "session_id": session_id,
        "result_width": res_w,
        "result_height": res_h,
        "corners": session["corners"].tolist(),
        "rotation": session["rotation"],
        "color_mode": session["color_mode"],
        "contour_found": session["contour_found"],
        "result_preview": encode_data_url(result_img, ".jpg", 92),
    }

    if corners_updated:
        is_auto_or_manual = True if not payload.get("reset_corners") else session["contour_found"]
        edge_preview = render_edge_contour_preview(
            src_img,
            session["edged_full"],
            session["corners"],
            is_auto_or_manual,
        )
        response_data["edge_preview"] = encode_data_url(edge_preview, ".jpg", 86)
        response_data["manual_crop"] = not bool(payload.get("reset_corners"))

    return jsonify(response_data)


@api_bp.route("/ocr", methods=["POST"])
def run_ocr():
    """Menjalankan ekstraksi teks Tesseract-OCR pada hasil pemrosesan dokumen."""
    payload = request.get_json(silent=True) or {}
    session_id = payload.get("session_id")
    lang = payload.get("lang", "eng")

    session = get_session(session_id)
    if session is None:
        return jsonify({"error": "Sesi dokumen tidak ditemukan. Silakan unggah dokumen terlebih dahulu."}), 404

    try:
        ocr_result = extract_text_from_session(session, lang=lang)
        return jsonify(ocr_result)
    except OcrServiceError as exc:
        body = {"error": exc.message, **exc.details}
        return jsonify(body), exc.status_code


@api_bp.route("/download/image/<session_id>", methods=["GET"])
def download_image(session_id: str):
    """Menyimpan gambar hasil pemrosesan ke folder lokal `output/` dan mengirimkannya."""
    session = get_session(session_id)
    if session is None:
        return jsonify({"error": "Sesi dokumen tidak ditemukan."}), 404

    fmt = request.args.get("format", "png").lower()
    if fmt not in {"png", "jpg", "jpeg"}:
        fmt = "png"
    ext = ".jpg" if fmt in {"jpg", "jpeg"} else ".png"

    result_img = build_processed_result(session)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in session["filename"])[:40] or "dokumen"
    out_filename = f"scan_{safe_stem}_{session['color_mode']}_{timestamp}{ext}"
    out_path = Config.OUTPUT_DIR / out_filename

    if ext == ".jpg":
        cv2.imwrite(str(out_path), result_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    else:
        cv2.imwrite(str(out_path), result_img)

    return send_file(
        out_path,
        as_attachment=True,
        download_name=out_filename,
        mimetype="image/jpeg" if ext == ".jpg" else "image/png",
    )


@api_bp.route("/download/text", methods=["POST"])
def download_text():
    """Menyimpan teks hasil OCR ke folder lokal `output/` sebagai file `.txt` dan mengirimkannya."""
    payload = request.get_json(silent=True) or {}
    text_content = payload.get("text", "")
    lang = payload.get("lang", "ocr")
    session_id = payload.get("session_id", "")
    session = get_session(session_id)

    if not isinstance(text_content, str) or not text_content.strip():
        return jsonify({"error": "Teks OCR masih kosong."}), 400

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = session["filename"] if session else "dokumen"
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)[:40] or "dokumen"
    out_filename = f"ocr_{safe_stem}_{lang}_{timestamp}.txt"
    out_path = Config.OUTPUT_DIR / out_filename
    out_path.write_text(text_content, encoding="utf-8")

    return send_file(
        out_path,
        as_attachment=True,
        download_name=out_filename,
        mimetype="text/plain; charset=utf-8",
    )
