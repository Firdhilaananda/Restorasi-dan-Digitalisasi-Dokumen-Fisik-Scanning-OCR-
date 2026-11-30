"""
Layanan OCR (Optical Character Recognition) berbasis Tesseract-OCR.
Menangani deteksi binary Tesseract, validasi paket bahasa (ind/eng),
serta ekstraksi teks dari citra hasil pemrosesan.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import time

import pytesseract

from config import Config
from services.cv_service import build_processed_result, prepare_image_for_ocr


class OcrServiceError(Exception):
    """Exception terstruktur untuk kegagalan konfigurasi atau eksekusi OCR."""

    def __init__(self, message: str, status_code: int = 400, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.details = details or {}


def configure_tesseract() -> str | None:
    """Mencari dan mengonfigurasi path executable Tesseract-OCR."""
    candidates = [Config.TESSERACT_CANDIDATES[0], shutil.which("tesseract"), *Config.TESSERACT_CANDIDATES[1:]]
    for path in candidates:
        if path and Path(path).is_file():
            pytesseract.pytesseract.tesseract_cmd = str(path)
            return str(path)
    return None


TESSERACT_PATH = configure_tesseract()


def get_available_ocr_langs() -> list[str]:
    """Mengambil daftar bahasa Tesseract yang terpasang di sistem (kecuali 'osd')."""
    if not TESSERACT_PATH:
        return []
    try:
        langs = pytesseract.get_languages(config="")
        return [lang for lang in langs if lang != "osd"]
    except Exception:
        return []


def extract_text_from_session(session: dict, lang: str = "eng") -> dict:
    """
    Memvalidasi bahasa & Tesseract lalu mengekstrak teks dari sesi dokumen.
    Mengembalikan dictionary hasil teks, jumlah kata/karakter, dan waktu proses.
    """
    if not TESSERACT_PATH:
        raise OcrServiceError(
            "Tesseract-OCR belum ditemukan di sistem. "
            "Pastikan Tesseract-OCR sudah terpasang dan tersedia di PATH atau C:\\Program Files\\Tesseract-OCR\\.",
            status_code=500,
        )

    if lang not in Config.VALID_OCR_LANGS:
        raise OcrServiceError(
            "Pilihan bahasa OCR harus 'ind', 'eng', atau 'ind+eng'.",
            status_code=400,
        )

    available_langs = set(get_available_ocr_langs())
    requested_parts = lang.split("+")
    missing_langs = [part for part in requested_parts if part not in available_langs]
    if missing_langs:
        raise OcrServiceError(
            f"Paket bahasa Tesseract '{'+'.join(missing_langs)}' belum terpasang di folder tessdata. "
            f"Bahasa tersedia saat ini: {', '.join(sorted(available_langs)) or 'tidak ada'}. "
            "Unduh file ind.traineddata dari tessdata_fast lalu simpan ke folder tessdata Tesseract.",
            status_code=400,
            details={
                "missing_langs": missing_langs,
                "available_langs": sorted(available_langs),
            },
        )

    start_time = time.perf_counter()
    result_img = build_processed_result(session)
    ocr_input = prepare_image_for_ocr(result_img, session["color_mode"])

    try:
        extracted_text = pytesseract.image_to_string(
            ocr_input,
            lang=lang,
            config="--oem 3 --psm 3",
        )
    except pytesseract.TesseractError as exc:
        raise OcrServiceError(f"Gagal menjalankan Tesseract-OCR: {exc}", status_code=500) from exc

    elapsed = round(time.perf_counter() - start_time, 2)
    cleaned_text = extracted_text.strip()

    return {
        "text": cleaned_text,
        "lang": lang,
        "word_count": len(cleaned_text.split()) if cleaned_text else 0,
        "char_count": len(cleaned_text),
        "elapsed_seconds": elapsed,
    }
