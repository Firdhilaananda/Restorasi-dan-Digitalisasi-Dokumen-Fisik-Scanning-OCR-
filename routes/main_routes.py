"""
Blueprint rute halaman web utama (/).
Menyajikan antarmuka dashboard pemindai dokumen.
"""

from __future__ import annotations

from flask import Blueprint, render_template

from services.ocr_service import TESSERACT_PATH, get_available_ocr_langs

main_bp = Blueprint("main", __name__)


@main_bp.route("/", methods=["GET"])
def index():
    """Menampilkan halaman utama dashboard pemindai dokumen."""
    available_langs = get_available_ocr_langs()
    return render_template(
        "index.html",
        tesseract_ready=bool(TESSERACT_PATH),
        available_langs=available_langs,
    )
