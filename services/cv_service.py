"""
Layanan Pengolahan Citra Digital (Computer Vision) berbasis OpenCV dan Pillow.
Menangani kalibrasi EXIF, deteksi tepi Canny & kontur 4-titik, transformasi
perspektif, rotasi, normalisasi pencahayaan, filter mode warna, dan encoding pratinjau.
"""

from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image, ImageOps

from config import Config


def decode_image_with_exif(raw_bytes: bytes) -> np.ndarray:
    """
    Membaca byte gambar, memperbaiki orientasi EXIF (foto HP),
    lalu mengonversi ke BGR OpenCV dengan batas dimensi kerja maksimum.
    """
    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        rgb_array = np.array(pil_img)

    bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    max_side = max(h, w)
    if max_side > Config.MAX_WORKING_DIM:
        scale = Config.MAX_WORKING_DIM / float(max_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return bgr


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Mengurutkan 4 titik sudut secara konsisten:
    [0] Top-Left, [1] Top-Right, [2] Bottom-Right, [3] Bottom-Left.
    Menggunakan pemilihan indeks unik agar tidak ada titik ganda.
    """
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    tl_idx = int(np.argmin(s))
    rect[0] = pts[tl_idx]

    remaining = [i for i in range(4) if i != tl_idx]
    br_idx = max(remaining, key=lambda i: s[i])
    rect[2] = pts[br_idx]

    remaining = [i for i in remaining if i != br_idx]
    diff = pts[:, 1] - pts[:, 0]
    tr_idx = min(remaining, key=lambda i: diff[i])
    bl_idx = [i for i in remaining if i != tr_idx][0]

    rect[1] = pts[tr_idx]
    rect[3] = pts[bl_idx]
    return rect


def clamp_corners(pts: np.ndarray, width: int, height: int) -> np.ndarray:
    """Memastikan seluruh titik sudut berada di dalam batas dimensi gambar."""
    clamped = np.asarray(pts, dtype="float32").reshape(4, 2).copy()
    clamped[:, 0] = np.clip(clamped[:, 0], 0, max(1, width - 1))
    clamped[:, 1] = np.clip(clamped[:, 1], 0, max(1, height - 1))
    return clamped


def detect_document_contour(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Mendeteksi tepi (Canny) dan kontur segiempat dokumen secara otomatis.
    Mengembalikan (corners_4x2, edged_full, contour_found).
    """
    h, w = image.shape[:2]
    target_height = 500.0
    ratio = h / target_height
    small_w = max(1, int(round(w / ratio)))
    small = cv2.resize(image, (small_w, int(target_height)), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.bilateralFilter(gray, 9, 75, 75)

    median_val = float(np.median(blurred))
    lower = int(max(15, 0.66 * median_val))
    upper = int(min(255, max(60, 1.33 * median_val)))
    edged = cv2.Canny(blurred, lower, upper)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel, iterations=1)
    closed = cv2.dilate(closed, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    min_area = (small.shape[0] * small.shape[1]) * 0.10
    detected_quad = None

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            break
        peri = cv2.arcLength(cnt, True)
        for eps_factor in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(cnt, eps_factor * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                detected_quad = approx.reshape(4, 2).astype("float32") * ratio
                break
        if detected_quad is not None:
            break

    edged_full = cv2.resize(edged, (w, h), interpolation=cv2.INTER_NEAREST)

    if detected_quad is not None:
        ordered = order_points(clamp_corners(detected_quad, w, h))
        return ordered, edged_full, True

    margin_x = w * 0.04
    margin_y = h * 0.04
    fallback = np.array(
        [
            [margin_x, margin_y],
            [w - margin_x, margin_y],
            [w - margin_x, h - margin_y],
            [margin_x, h - margin_y],
        ],
        dtype="float32",
    )
    return fallback, edged_full, False


def render_edge_contour_preview(
    image: np.ndarray,
    edged: np.ndarray,
    corners: np.ndarray,
    contour_found: bool,
) -> np.ndarray:
    """Visualisasi Tahap 2: tepi Canny + poligon kontur 4-titik + penanda sudut."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark_bg = cv2.cvtColor((gray * 0.35).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    edge_mask = edged > 0
    dark_bg[edge_mask] = (235, 210, 45)

    pts_int = np.round(corners).astype(np.int32)
    h, w = image.shape[:2]
    thickness = max(3, int(round(min(h, w) * 0.005)))
    radius = max(7, int(round(min(h, w) * 0.014)))
    poly_color = (85, 220, 60) if contour_found else (40, 175, 255)

    overlay = dark_bg.copy()
    cv2.fillPoly(overlay, [pts_int], poly_color)
    preview = cv2.addWeighted(overlay, 0.14, dark_bg, 0.86, 0)

    cv2.polylines(preview, [pts_int], isClosed=True, color=poly_color, thickness=thickness, lineType=cv2.LINE_AA)

    labels = ["TL", "TR", "BR", "BL"]
    font_scale = max(0.55, min(h, w) / 950.0)
    font_thick = max(2, int(round(font_scale * 2.2)))

    for idx, (x, y) in enumerate(pts_int):
        cv2.circle(preview, (int(x), int(y)), radius + 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(preview, (int(x), int(y)), radius, poly_color, -1, cv2.LINE_AA)
        label_x = min(w - 45, max(8, int(x) + radius + 6))
        label_y = min(h - 10, max(24, int(y) - 6))
        cv2.putText(
            preview,
            labels[idx],
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thick,
            cv2.LINE_AA,
        )

    return preview


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Melakukan transformasi perspektif 4-titik untuk meluruskan dokumen."""
    rect = order_points(pts)
    tl, tr, br, bl = rect

    width_bottom = float(np.linalg.norm(br - bl))
    width_top = float(np.linalg.norm(tr - tl))
    max_width = max(20, int(round(max(width_bottom, width_top))))

    height_right = float(np.linalg.norm(tr - br))
    height_left = float(np.linalg.norm(tl - bl))
    max_height = max(20, int(round(max(height_right, height_left))))

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype="float32",
    )

    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(
        image,
        matrix,
        (max_width, max_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def apply_rotation(image: np.ndarray, rotation: int) -> np.ndarray:
    """Memutar gambar sebesar 0, 90, 180, atau 270 derajat searah jarum jam."""
    rot = rotation % 360
    if rot == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if rot == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if rot == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Menghilangkan bayangan & pencahayaan tidak merata dengan estimasi latar morfologis."""
    h, w = gray.shape[:2]
    k_size = max(21, int(round(min(h, w) * 0.04)) | 1)
    k_size = min(k_size, 75)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), sigmaX=7, sigmaY=7)
    background = np.maximum(background, 1).astype(np.float32)

    normalized = (gray.astype(np.float32) / background) * 255.0
    return np.clip(normalized, 0, 255).astype(np.uint8)


def apply_color_mode(image: np.ndarray, mode: str) -> np.ndarray:
    """Menerapkan mode restorasi warna: bw, grayscale, enhanced, atau original."""
    if mode == "bw":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        norm = normalize_illumination(gray)
        denoised = cv2.GaussianBlur(norm, (3, 3), 0)
        _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    if mode == "grayscale":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        norm = normalize_illumination(gray)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_gray = clahe.apply(norm)
        return cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)

    if mode == "enhanced":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_norm = normalize_illumination(l_ch)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_norm)
        merged = cv2.merge((l_enhanced, a_ch, b_ch))
        restored = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

        blurred = cv2.GaussianBlur(restored, (0, 0), sigmaX=1.2)
        return cv2.addWeighted(restored, 1.35, blurred, -0.35, 0)

    return image.copy()


def encode_data_url(image: np.ndarray, ext: str = ".jpg", quality: int = 88) -> str:
    """Mengonversi array OpenCV BGR menjadi Base64 Data URL untuk pratinjau web."""
    if ext == ".png":
        ok, buf = cv2.imencode(".png", image)
        mime = "image/png"
    else:
        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        mime = "image/jpeg"

    if not ok:
        raise ValueError("Gagal mengodekan gambar untuk pratinjau.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_processed_result(session: dict) -> np.ndarray:
    """Menjalankan pipeline transformasi perspektif -> rotasi -> mode warna."""
    warped = four_point_transform(session["source_image"], session["corners"])
    rotated = apply_rotation(warped, session["rotation"])
    return apply_color_mode(rotated, session["color_mode"])


def prepare_image_for_ocr(image: np.ndarray, color_mode: str) -> np.ndarray:
    """Menyiapkan citra optimal untuk pembacaan Tesseract-OCR."""
    if color_mode == "bw":
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    norm = normalize_illumination(gray)
    h, w = norm.shape[:2]
    if max(h, w) < 1000:
        norm = cv2.resize(norm, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    return norm
