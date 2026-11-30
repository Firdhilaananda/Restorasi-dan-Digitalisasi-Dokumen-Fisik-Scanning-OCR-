"""
Konfigurasi terpusat untuk aplikasi DocuScan AI.
Menyimpan path direktori, batas ukuran file, konstanta pemrosesan citra,
konfigurasi sesi in-memory, serta daftar bahasa OCR yang didukung.
"""

from __future__ import annotations

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Konfigurasi utama aplikasi Flask dan layanan pemrosesan dokumen."""

    # Direktori proyek dan output lokal
    BASE_DIR: Path = BASE_DIR
    OUTPUT_DIR: Path = BASE_DIR / "output"

    # Konfigurasi unggahan file
    ALLOWED_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png"}
    MAX_CONTENT_LENGTH: int = 20 * 1024 * 1024  # 20 MB

    # Konfigurasi Computer Vision & Sesi In-Memory
    MAX_WORKING_DIM: int = 2000  # Resolusi maksimum agar responsif & tetap tajam
    MAX_SESSIONS: int = 15       # Kapasitas LRU maksimum di RAM

    # Mode warna & OCR yang didukung
    VALID_COLOR_MODES: set[str] = {"bw", "grayscale", "enhanced", "original"}
    VALID_OCR_LANGS: set[str] = {"ind", "eng", "ind+eng"}

    # Kandidat lokasi executable Tesseract-OCR
    TESSERACT_CANDIDATES: list[str | None] = [
        os.environ.get("TESSERACT_CMD"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
    ]

    # Konfigurasi server lokal
    HOST: str = "127.0.0.1"
    PORT: int = 5000
    DEBUG: bool = True

    @classmethod
    def init_app(cls, app) -> None:
        """Memastikan direktori output tersedia saat aplikasi diinisialisasi."""
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
