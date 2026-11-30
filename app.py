"""
Entry point utama aplikasi Flask DocuScan AI.
Menggunakan pola Application Factory untuk menginisialisasi konfigurasi,
mendaftarkan Blueprint rute web & API, dan menjalankan server lokal.
"""

from __future__ import annotations

from flask import Flask

from config import Config
from routes import register_blueprints
from services.ocr_service import TESSERACT_PATH, get_available_ocr_langs


def create_app(config_class: type[Config] = Config) -> Flask:
    """Membuat dan mengonfigurasi instance aplikasi Flask."""
    app = Flask(__name__)
    app.config.from_object(config_class)
    config_class.init_app(app)

    register_blueprints(app)
    return app


app = create_app()


if __name__ == "__main__":
    print("=== DocuScan AI: Restorasi & Digitalisasi Dokumen ===")
    print(f"Tesseract-OCR : {TESSERACT_PATH or 'Tidak ditemukan'}")
    print(f"Bahasa OCR    : {', '.join(get_available_ocr_langs()) or '-'}")
    print(f"Folder Output : {Config.OUTPUT_DIR}")
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
