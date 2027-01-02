"""
4 procesoare extrase din scripturile originale:
  1. ALB_SIMPLU       -> "Inchide la culoare textul din imagine.py"
  2. ALB_PDF          -> "...FINAL - Fundal alb.py"
  3. GALBEN_PDF       -> "...FINAL - Fundal Galben.py"
  4. GALBEN_V1        -> "...Version 1.py"

Fiecare procesor primeste imaginea bruta (BGR sau gri) si returneaza
imaginea procesata pentru preview/salvare.
"""
from __future__ import annotations

import importlib.util
import re
import sys
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

ORIGINAL_SCRIPTS_DIR = (
    Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    / "original_scripts"
)


# ============================================================
# Constante (din scriptul "08 RECOMANDAT", folosit de scripturile 1, 2, 3)
# ============================================================
TEXT_LIMIT = 216
TEXT_INK_MAX_GRAY = 0
BACKGROUND_SIGMA = 13.5
MIN_COMPONENT_AREA = 16
LETTER_CLOSE_SIZE = 3
LETTER_DILATE_ITERATIONS = 1
EDGE_BLUR_SIGMA = 0.55

STROKE_CLOSE_KERNEL = 2
MAX_INTERNAL_HOLE_AREA = 28
MAX_INTERNAL_HOLE_WIDTH = 8
MAX_INTERNAL_HOLE_HEIGHT = 8

LEVELS_BLACK_POINT = 145
LEVELS_WHITE_POINT = 235
LEVELS_BLUR_SIGMA = 0.75
LEVELS_THRESHOLD = 216

# Fallback pentru coperti / pagini foarte zgomotoase (script 1)
FALLBACK_MIN_RESULT_INK_RATIO = 0.001
FALLBACK_MIN_RAW_DARK_RATIO = 0.015
FALLBACK_BACKGROUND_SIGMA = 25
FALLBACK_ADAPTIVE_BLOCK = 75
FALLBACK_ADAPTIVE_C = 15
FALLBACK_MIN_COMPONENT_AREA = 18
FALLBACK_STRICT_COMPONENT_AREA = 500
FALLBACK_LINE_DILATE_WIDTH = 95
FALLBACK_LINE_DILATE_HEIGHT = 15
FALLBACK_MAJOR_LINE_MIN_WIDTH = 500
FALLBACK_MAJOR_LINE_MIN_INK = 8000
FALLBACK_MAJOR_LINE_MIN_DENSITY = 0.04
FALLBACK_SMALL_LINE_MIN_INK = 1100
FALLBACK_SMALL_LINE_MIN_DENSITY = 0.13

NOISY_TEXT_MIN_RAW_DARK_RATIO = 0.08
NOISY_TEXT_MAX_REGULAR_INK_RATIO = 0.012
NOISY_TEXT_BACKGROUND_SIGMA = 23
NOISY_TEXT_ADAPTIVE_BLOCK = 75
NOISY_TEXT_ADAPTIVE_C = 18
NOISY_TEXT_ROW_PERCENTILE = 65
NOISY_TEXT_VERTICAL_KERNEL = 4

# Pentru scriptul Galben
BACKGROUND_BGR_YELLOW = np.array([150, 255, 255], dtype=np.float32)

# Pentru scriptul V1
V1_MAX_PIXELS = 80_000_000
V1_YELLOW_BG = (210, 245, 255)


# ============================================================
# Utilitare comune
# ============================================================
def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def normalize_paper(gray: np.ndarray, sigma: float = BACKGROUND_SIGMA) -> np.ndarray:
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    normalized = cv2.divide(gray, background, scale=255)
    return cv2.medianBlur(normalized, 3)


def keep_probable_text_regions(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    line_mask = cv2.dilate(
        mask, cv2.getStructuringElement(cv2.MORPH_RECT, (35, 5)), iterations=1
    )
    line_mask = cv2.morphologyEx(
        line_mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)), iterations=1,
    )
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(line_mask, connectivity=8)
    keep = np.zeros(num_labels, dtype=np.uint8)
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        text_line = w >= 55 and 5 <= h <= 130 and area >= 80
        rotated = h >= 80 and w <= 160 and area >= 120 and x > width * 0.75
        page_num = (
            x > width * 0.68 and y > height * 0.75
            and 15 <= w <= 90 and 10 <= h <= 70 and area >= 80
        )
        top_noise = y < 100 and w > width * 0.35
        bottom_shadow = h > 160 and w > width * 0.25 and y > height * 0.75
        if (text_line or rotated or page_num) and not top_noise and not bottom_shadow:
            keep[label] = 1
    return keep[labels].astype(np.uint8) * 255


def remove_small_components(mask: np.ndarray, min_area: int = MIN_COMPONENT_AREA) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(num_labels, dtype=np.uint8)
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area >= min_area or (area >= 7 and ((w >= 2 and h >= 4) or (w >= 4 and h >= 2))):
            keep[label] = 1
    return keep[labels].astype(np.uint8) * 255


def keep_supported_layout(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    support = np.zeros_like(mask)
    line_mask = cv2.dilate(
        mask, cv2.getStructuringElement(cv2.MORPH_RECT, (35, 5)), iterations=1
    )
    line_mask = cv2.morphologyEx(
        line_mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)), iterations=1,
    )
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(line_mask, connectivity=8)
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        ink_area = cv2.countNonZero(mask[y:y + h, x:x + w])
        density = ink_area / max(1, w * h)
        horizontal_text = w >= 250 and 15 <= h <= 140 and area >= 900 and density >= 0.055
        rotated = h >= 80 and w <= 170 and area >= 120 and density >= 0.08 and x > width * 0.75
        page_num = (
            x > width * 0.68 and y > height * 0.75
            and 15 <= w <= 120 and 10 <= h <= 90 and area >= 80 and density >= 0.08
        )
        top_noise = y < 110 and w > width * 0.25
        bottom_noise = y > height * 0.90 and not page_num
        if (horizontal_text or rotated or page_num) and not top_noise and not bottom_noise:
            pad_x, pad_y = 10, 8
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(width, x + w + pad_x), min(height, y + h + pad_y)
            support[y1:y2, x1:x2] = 255
    return cv2.bitwise_and(mask, support)


def close_letter_gaps(mask: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (LETTER_CLOSE_SIZE, LETTER_CLOSE_SIZE))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    if LETTER_DILATE_ITERATIONS:
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        mask = cv2.dilate(mask, dilate_kernel, iterations=LETTER_DILATE_ITERATIONS)
    return mask


def render_mask_on_white(mask: np.ndarray, edge_sigma: float = EDGE_BLUR_SIGMA) -> np.ndarray:
    edge_alpha = cv2.GaussianBlur(mask, (3, 3), edge_sigma).astype(np.float32) / 255
    result = 255 * (1 - edge_alpha) + TEXT_INK_MAX_GRAY * edge_alpha
    result[edge_alpha < 0.03] = 255
    return np.clip(result, 0, 255).astype(np.uint8)


def levels_like_photoshop(gray: np.ndarray, black_point: int, white_point: int) -> np.ndarray:
    img = gray.astype(np.float32)
    img = (img - black_point) * (255.0 / max(1, white_point - black_point))
    return np.clip(img, 0, 255).astype(np.uint8)


def close_tiny_stroke_breaks(mask: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (STROKE_CLOSE_KERNEL, STROKE_CLOSE_KERNEL))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)


def fill_small_internal_white_holes(mask: np.ndarray) -> np.ndarray:
    filled = mask.copy()
    background = cv2.bitwise_not(mask)
    height, width = background.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(background, connectivity=8)
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        touches = x == 0 or y == 0 or x + w >= width or y + h >= height
        small = (
            not touches
            and area <= MAX_INTERNAL_HOLE_AREA
            and w <= MAX_INTERNAL_HOLE_WIDTH
            and h <= MAX_INTERNAL_HOLE_HEIGHT
        )
        if small:
            filled[labels == label] = 255
    return filled


def levels_blur_threshold_on_clean_page(clean_page: np.ndarray) -> np.ndarray:
    leveled = levels_like_photoshop(clean_page, LEVELS_BLACK_POINT, LEVELS_WHITE_POINT)
    blurred = cv2.GaussianBlur(leveled, (0, 0), sigmaX=LEVELS_BLUR_SIGMA, sigmaY=LEVELS_BLUR_SIGMA)
    _, binary = cv2.threshold(blurred, LEVELS_THRESHOLD, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_not(binary)


# ============================================================
# Pipeline 08 - text negru pe alb (folosit de scripturile 1 si 2)
# ============================================================
def process_regular_page(gray: np.ndarray) -> np.ndarray:
    normalized = normalize_paper(gray)
    text_mask = (normalized < TEXT_LIMIT).astype(np.uint8) * 255
    text_regions = keep_probable_text_regions(text_mask)
    text_mask = cv2.bitwise_and(text_mask, text_regions)
    text_mask = remove_small_components(text_mask)
    text_mask = close_letter_gaps(text_mask)
    text_mask = keep_supported_layout(text_mask)
    clean = render_mask_on_white(text_mask, EDGE_BLUR_SIGMA)
    final = levels_blur_threshold_on_clean_page(clean)
    final = close_tiny_stroke_breaks(final)
    final = fill_small_internal_white_holes(final)
    final = keep_supported_layout(final)
    return render_mask_on_white(final, 0.45)


# ============================================================
# Fallback noisy / cover (script 1)
# ============================================================
def remove_tiny_fallback_components(mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(num_labels, dtype=np.uint8)
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area >= FALLBACK_MIN_COMPONENT_AREA or (
            area >= max(3, FALLBACK_MIN_COMPONENT_AREA // 3) and (w >= 10 or h >= 10)
        ):
            keep[label] = 1
    return keep[labels].astype(np.uint8) * 255


def keep_cover_text_components(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(num_labels, dtype=np.uint8)
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        aspect = w / max(1, h)
        tiny = area < FALLBACK_STRICT_COMPONENT_AREA
        scratch = h <= 5 and aspect > 12 and w < 180
        if not tiny and not scratch:
            keep[label] = 1
    component_mask = keep[labels].astype(np.uint8) * 255
    line_mask = cv2.dilate(
        component_mask,
        cv2.getStructuringElement(cv2.MORPH_RECT, (FALLBACK_LINE_DILATE_WIDTH, FALLBACK_LINE_DILATE_HEIGHT)),
        iterations=1,
    )
    num_lines, line_labels, line_stats, _ = cv2.connectedComponentsWithStats(line_mask, connectivity=8)
    major_tops = []
    for label in range(1, num_lines):
        x, y, w, h, area = line_stats[label]
        ink = cv2.countNonZero(component_mask[y:y + h, x:x + w])
        density = ink / max(1, w * h)
        if (w >= FALLBACK_MAJOR_LINE_MIN_WIDTH and ink >= FALLBACK_MAJOR_LINE_MIN_INK
                and 35 <= h <= 900 and density >= FALLBACK_MAJOR_LINE_MIN_DENSITY):
            major_tops.append(y)
    first_major = min(major_tops) if major_tops else 0
    support = np.zeros_like(mask)
    for label in range(1, num_lines):
        x, y, w, h, area = line_stats[label]
        ink = cv2.countNonZero(component_mask[y:y + h, x:x + w])
        density = ink / max(1, w * h)
        cx = x + w / 2
        major = (w >= FALLBACK_MAJOR_LINE_MIN_WIDTH and ink >= FALLBACK_MAJOR_LINE_MIN_INK
                 and 35 <= h <= 900 and density >= FALLBACK_MAJOR_LINE_MIN_DENSITY)
        centered = (
            y >= first_major - 70 and 100 <= w <= 450
            and ink >= FALLBACK_SMALL_LINE_MIN_INK
            and density >= FALLBACK_SMALL_LINE_MIN_DENSITY
            and width * 0.25 <= cx <= width * 0.75
        )
        footer = (y > height * 0.75 and w >= FALLBACK_MAJOR_LINE_MIN_WIDTH
                  and ink >= 3000 and density >= FALLBACK_MAJOR_LINE_MIN_DENSITY)
        if major or centered or footer:
            pad = 12
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(width, x + w + pad), min(height, y + h + pad)
            support[y1:y2, x1:x2] = 255
    return cv2.bitwise_and(component_mask, support)


def remove_noisy_text_components(mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(num_labels, dtype=np.uint8)
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        aspect = w / max(1, h)
        tiny = area <= 4 and w <= 4 and h <= 4
        scratch = (h <= 4 and w >= 3) or (h <= 6 and aspect >= 3) or (area <= 7 and h <= 3)
        likely = area >= 5 and not tiny and not scratch
        tall = h >= 6 and area >= 4 and aspect <= 3.5 and not tiny
        if likely or tall:
            keep[label] = 1
    return keep[labels].astype(np.uint8) * 255


def process_noisy_text_page(gray: np.ndarray) -> np.ndarray:
    normalized = normalize_paper(gray, NOISY_TEXT_BACKGROUND_SIGMA)
    candidate = cv2.adaptiveThreshold(
        normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
        NOISY_TEXT_ADAPTIVE_BLOCK, NOISY_TEXT_ADAPTIVE_C,
    )
    candidate = cv2.morphologyEx(
        candidate, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)), iterations=1,
    )
    vertical = cv2.morphologyEx(
        candidate, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, NOISY_TEXT_VERTICAL_KERNEL)), iterations=1,
    )
    support = cv2.dilate(vertical, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5)), iterations=1)
    text_mask = cv2.bitwise_and(candidate, support)
    rows = np.count_nonzero(text_mask, axis=1).astype(np.float32)
    smoothed = cv2.GaussianBlur(rows.reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=3).ravel()
    threshold = np.percentile(smoothed, NOISY_TEXT_ROW_PERCENTILE)
    row_support = (smoothed > threshold).astype(np.uint8) * 255
    row_support = cv2.dilate(
        row_support.reshape(-1, 1),
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)), iterations=1,
    ).ravel()
    row_support = np.repeat(row_support[:, None], text_mask.shape[1], axis=1).astype(np.uint8)
    text_mask = cv2.bitwise_and(text_mask, row_support)
    text_mask = remove_noisy_text_components(text_mask)
    text_mask = cv2.morphologyEx(
        text_mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)), iterations=1,
    )
    text_mask = fill_small_internal_white_holes(text_mask)
    return render_mask_on_white(text_mask, 0.35)


def process_noisy_or_cover_page(gray: np.ndarray) -> np.ndarray:
    normalized = normalize_paper(gray, FALLBACK_BACKGROUND_SIGMA)
    mask = cv2.adaptiveThreshold(
        normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
        FALLBACK_ADAPTIVE_BLOCK, FALLBACK_ADAPTIVE_C,
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)), iterations=1,
    )
    mask = keep_cover_text_components(mask)
    mask = remove_tiny_fallback_components(mask)
    mask = fill_small_internal_white_holes(mask)
    return render_mask_on_white(mask, 0.25)


def page_number_from_path(filepath: Optional[Path]) -> Optional[int]:
    if filepath is None:
        return None
    match = re.search(r"Page_(\d+)", Path(filepath).stem, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


# ============================================================
# Procesoarele propriu-zise (interfata catre GUI)
# ============================================================
def proc_alb_simplu(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """Script 1: white bg, advanced + smart fallback for cover/noisy pages."""
    gray = to_gray(img)
    regular = process_regular_page(gray)
    result_ratio = float(np.mean(regular < 250))
    raw_ratio = float(np.mean(gray < 220))
    page_num = page_number_from_path(filepath)
    weak = result_ratio < NOISY_TEXT_MAX_REGULAR_INK_RATIO and raw_ratio > NOISY_TEXT_MIN_RAW_DARK_RATIO
    if weak:
        if page_num is not None and page_num <= 2:
            return process_noisy_or_cover_page(gray)
        return process_noisy_text_page(gray)
    if result_ratio < FALLBACK_MIN_RESULT_INK_RATIO and raw_ratio > FALLBACK_MIN_RAW_DARK_RATIO:
        return process_noisy_text_page(gray)
    return regular


def proc_alb_pdf(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """Script 2: white bg, advanced (no fallback)."""
    gray = to_gray(img)
    return process_regular_page(gray)


def proc_galben_pdf(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """Script 3: yellow bg, advanced text extraction."""
    gray = to_gray(img)
    normalized = normalize_paper(gray)
    text_mask = (normalized < TEXT_LIMIT).astype(np.uint8) * 255
    text_regions = keep_probable_text_regions(text_mask)
    text_mask = cv2.bitwise_and(text_mask, text_regions)
    text_mask = remove_small_components(text_mask)
    text_mask = close_letter_gaps(text_mask)
    edge_alpha = cv2.GaussianBlur(text_mask, (3, 3), EDGE_BLUR_SIGMA).astype(np.float32) / 255
    edge_alpha = edge_alpha[:, :, None]
    result = BACKGROUND_BGR_YELLOW * (1 - edge_alpha) + TEXT_INK_MAX_GRAY * edge_alpha
    return np.clip(result, 0, 255).astype(np.uint8)


def proc_galben_v1(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """Script 4: yellow bg, simple adaptive threshold (mai 'gros')."""
    gray = to_gray(img)
    h, w = gray.shape
    pixels = h * w
    if pixels * 9 <= V1_MAX_PIXELS:
        scale = 3
    elif pixels * 4 <= V1_MAX_PIXELS:
        scale = 2
    else:
        scale = 1
    big = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1 else gray.copy()
    big = cv2.GaussianBlur(big, (3, 3), 0)
    mask = cv2.adaptiveThreshold(
        big, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 10,
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=2)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)), iterations=1)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = np.zeros(num_labels, dtype=np.uint8)
    keep[1:] = (areas[1:] >= 40).astype(np.uint8)
    clean = keep[labels] * 255
    result_big = np.full((*big.shape, 3), V1_YELLOW_BG, dtype=np.uint8)
    result_big[clean > 0] = (0, 0, 0)
    return cv2.resize(result_big, (w, h), interpolation=cv2.INTER_AREA)


# ============================================================
# Filtre noi: Shadows & Underlines (din scripturile "Edit Text Images")
# ============================================================
def to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _gamma_shadow(gray: np.ndarray, gamma: float = 2.5, threshold: int = 170) -> np.ndarray:
    """Eliminare shadow/ghost text via gamma correction + threshold."""
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
    gamma_corrected = cv2.LUT(gray, table)
    _, result = cv2.threshold(gamma_corrected, threshold, 255, cv2.THRESH_BINARY)
    return result


def _detect_colored_lines_basic(img_bgr: np.ndarray) -> np.ndarray:
    """Mask pentru linii colorate (sublinieri) -- bazat pe saturatie + morfologie."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    color_mask = (s > 40).astype(np.uint8) * 255
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    lines_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, h_kernel)
    for angle in [-10, -7, -5, -3, 3, 5, 7, 10]:
        length = 40
        rad = np.deg2rad(angle)
        dx = int(length * np.cos(rad))
        dy = int(length * np.sin(rad))
        ks = max(abs(dx), abs(dy)) + 1
        kernel = np.zeros((ks * 2 + 1, ks * 2 + 1), dtype=np.uint8)
        cv2.line(kernel, (ks - dx, ks - dy), (ks + dx, ks + dy), 1, 1)
        lines_angle = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel)
        lines_mask = cv2.bitwise_or(lines_mask, lines_angle)
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 15))
    lines_mask = cv2.dilate(lines_mask, dilate_kernel, iterations=2)
    return lines_mask


def _has_colored_underlines(img_bgr: np.ndarray) -> bool:
    """Detecteaza daca imaginea are sublinieri colorate (>5 linii lungi)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    colored_mask = (s > 50).astype(np.uint8) * 255
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
    lines_only = cv2.morphologyEx(colored_mask, cv2.MORPH_OPEN, h_kernel)
    contours, _ = cv2.findContours(lines_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    long_lines = sum(1 for c in contours if cv2.boundingRect(c)[2] > 100) if contours else 0
    return long_lines > 5


def _remove_underlines_to_binary(img_bgr: np.ndarray) -> np.ndarray:
    """Elimina sublinierile colorate prin desaturare + binarizare adaptiva."""
    lines_mask = _detect_colored_lines_basic(img_bgr)
    lines_bool = lines_mask > 0
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s_new = s.copy()
    s_new[lines_bool] = 0
    hsv_new = cv2.merge([h, s_new, v])
    img_proc = cv2.cvtColor(hsv_new, cv2.COLOR_HSV2BGR)
    gray = cv2.cvtColor(img_proc, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        gray_blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 12
    )


def _detect_red_lines_hsv(img_bgr: np.ndarray) -> np.ndarray:
    """Mask specific pentru linii ROSII (HSV: 0-10 si 160-180)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([10, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([160, 50, 50]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(mask1, mask2)
    s = hsv[:, :, 1]
    sat_mask = (s > 60).astype(np.uint8) * 255
    combined = cv2.bitwise_and(red_mask, sat_mask)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
    lines_mask = cv2.morphologyEx(combined, cv2.MORPH_OPEN, h_kernel)
    for angle in [-8, -5, -3, 3, 5, 8]:
        length = 50
        rad = np.deg2rad(angle)
        dx = int(length * np.cos(rad))
        dy = int(length * np.sin(rad))
        ks = max(abs(dx), abs(dy)) + 1
        kernel = np.zeros((ks * 2 + 1, ks * 2 + 1), dtype=np.uint8)
        cv2.line(kernel, (ks - dx, ks - dy), (ks + dx, ks + dy), 1, 2)
        lines_angle = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        lines_mask = cv2.bitwise_or(lines_mask, lines_angle)
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 8))
    lines_mask = cv2.dilate(lines_mask, dilate_kernel, iterations=2)
    return lines_mask


def _detect_colored_lines_multi(img_bgr: np.ndarray) -> np.ndarray:
    """Mask pentru linii rosii/albastre/verzi/galbene (mai larg decat _basic)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask_red1 = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([10, 255, 255]))
    mask_red2 = cv2.inRange(hsv, np.array([160, 50, 50]), np.array([180, 255, 255]))
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)
    mask_blue = cv2.inRange(hsv, np.array([100, 50, 50]), np.array([130, 255, 255]))
    mask_green = cv2.inRange(hsv, np.array([35, 50, 50]), np.array([85, 255, 255]))
    mask_yellow = cv2.inRange(hsv, np.array([20, 50, 50]), np.array([35, 255, 255]))
    combined = cv2.bitwise_or(mask_red, mask_blue)
    combined = cv2.bitwise_or(combined, mask_green)
    combined = cv2.bitwise_or(combined, mask_yellow)
    s = hsv[:, :, 1]
    sat_mask = (s > 40).astype(np.uint8) * 255
    combined = cv2.bitwise_and(combined, sat_mask)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 1))
    lines_mask = cv2.morphologyEx(combined, cv2.MORPH_OPEN, h_kernel)
    for angle in [-10, -7, -5, -3, 3, 5, 7, 10]:
        length = 30
        rad = np.deg2rad(angle)
        dx = int(length * np.cos(rad))
        dy = int(length * np.sin(rad))
        ks = max(abs(dx), abs(dy)) + 1
        kernel = np.zeros((ks * 2 + 1, ks * 2 + 1), dtype=np.uint8)
        cv2.line(kernel, (ks - dx, ks - dy), (ks + dx, ks + dy), 1, 2)
        lines_angle = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        lines_mask = cv2.bitwise_or(lines_mask, lines_angle)
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
    lines_mask = cv2.dilate(lines_mask, dilate_kernel, iterations=1)
    return lines_mask


def _remove_lines_preserve_text(img_bgr: np.ndarray, lines_mask: np.ndarray) -> np.ndarray:
    """Elimina liniile colorate PASTRAND textul intact (nu binarizeaza)."""
    result = img_bgr.copy()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    text_mask = gray < 100
    bg_mask = (gray > 200) & (lines_mask == 0)
    if np.any(bg_mask):
        bg_color = np.mean(img_bgr[bg_mask], axis=0).astype(np.uint8)
    else:
        bg_color = np.array([240, 240, 240], dtype=np.uint8)
    lines_bool = lines_mask > 0
    replace_mask = lines_bool & (~text_mask)
    result[replace_mask] = bg_color
    overlap_mask = lines_bool & text_mask
    if np.any(overlap_mask):
        gray_value = gray[overlap_mask]
        result[overlap_mask, 0] = gray_value
        result[overlap_mask, 1] = gray_value
        result[overlap_mask, 2] = gray_value
    return result


def _photoscape_settings(img_bgr: np.ndarray) -> np.ndarray:
    """Imita setarile PhotoScape X: temp/whites/highlights/contrast/burn/saturation."""
    f = img_bgr.astype(np.float32) / 255.0
    f[:, :, 0] = f[:, :, 0] * 0.6
    f[:, :, 2] = np.clip(f[:, :, 2] * 1.2, 0, 1)
    white_mask = np.mean(f, axis=2) > 0.85
    for c in range(3):
        ch = f[:, :, c]
        ch[white_mask] = ch[white_mask] * 0.9
        f[:, :, c] = ch
    highlights = np.mean(f, axis=2) > 0.7
    for c in range(3):
        ch = f[:, :, c]
        ch[highlights] = ch[highlights] * 0.85
        f[:, :, c] = ch
    f = (f - 0.5) * 1.5 + 0.5
    f = np.clip(f, 0, 1)
    burn_mask = np.mean(f, axis=2) < 0.6
    for c in range(3):
        ch = f[:, :, c]
        ch[burn_mask] = ch[burn_mask] * 0.7
        f[:, :, c] = ch
    hsv = cv2.cvtColor((f * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.3, 0, 255)
    f = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


def _bold_and_sharp(img_bgr: np.ndarray) -> np.ndarray:
    """Sharpening + bold pe text (ingrosare prin dilatare in canalul L din LAB)."""
    blur = cv2.GaussianBlur(img_bgr, (0, 0), 2)
    sharpened = cv2.addWeighted(img_bgr, 1.5, blur, -0.5, 0)
    lab = cv2.cvtColor(sharpened, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    text_mask = l_ch < 80
    bold_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    text_dilated = cv2.dilate(text_mask.astype(np.uint8), bold_kernel, iterations=1)
    new_l = l_ch.copy()
    new_text_pixels = (text_dilated > 0) & (~text_mask)
    if np.any(new_text_pixels):
        avg_text_l = np.mean(l_ch[text_mask]) if np.any(text_mask) else 30
        new_l[new_text_pixels] = avg_text_l
    new_l[text_mask] = np.clip(l_ch[text_mask] * 0.8, 0, 255).astype(np.uint8)
    lab[:, :, 0] = new_l
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    dark_mask = gray < 120
    rf = result.astype(np.float32)
    rf[dark_mask] = rf[dark_mask] * 0.85
    return np.clip(rf, 0, 255).astype(np.uint8)


# ----- 5 procesatoare publice noi -----
def proc_shadow_only(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """'Perfect 3 Remove shadow.py' -- gamma + threshold."""
    return _gamma_shadow(to_gray(img), gamma=2.5, threshold=170)


def proc_umbra_plus(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """Umbra++, in doua etape: Umbra, apoi Nou V.2.

    Rezultatul primei etape ramane in memorie. Astfel evitam o salvare JPG
    intermediara (care ar introduce artefacte de compresie) si nu este nevoie
    de fisiere temporare in folderul TEMP.
    """
    without_shadow = proc_shadow_only(img, filepath)
    return proc_nou_v2(without_shadow, filepath)


def proc_red_lines_only(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """'Perfect Remove red lines FULL.py' -- desaturare linii colorate + adaptive."""
    return _remove_underlines_to_binary(to_bgr(img))


def proc_shadow_red_auto(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """'PERFECT FINAL ...' -- auto: daca are sublinieri -> remove lines, altfel -> shadow."""
    bgr = to_bgr(img)
    if _has_colored_underlines(bgr):
        return _remove_underlines_to_binary(bgr)
    return _gamma_shadow(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), gamma=2.5, threshold=170)


def proc_red_inpaint_shadow(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """'Improved_Remove_Shadows_And_Red_Lines.py' -- inpaint linii rosii + gamma."""
    bgr = to_bgr(img)
    lines_mask = _detect_red_lines_hsv(bgr)
    if np.any(lines_mask > 0):
        bgr = cv2.inpaint(bgr, lines_mask, 3, cv2.INPAINT_TELEA)
    return _gamma_shadow(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), gamma=2.5, threshold=170)


def proc_bold_sharp(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """'... ALL IMAGES.py' -- linii color (multi) + PhotoScape + bold+sharp."""
    bgr = to_bgr(img)
    lines_mask = _detect_colored_lines_multi(bgr)
    if np.any(lines_mask > 0):
        bgr = _remove_lines_preserve_text(bgr, lines_mask)
    bgr = _photoscape_settings(bgr)
    return _bold_and_sharp(bgr)


# ----- Nou V.2: pentru scanari cu val/shadow puternic -----
def _multi_sigma_normalize(gray: np.ndarray, sigmas=(20, 40, 80)) -> np.ndarray:
    """Multiple background normalizari -> ia max (cel mai 'albit' rezultat).
    Atenueaza in acelasi timp si valul (sigma mare) si gradientele fine (sigma mic)."""
    norms = []
    for sigma in sigmas:
        bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
        norm = cv2.divide(gray, bg, scale=255)
        norms.append(norm)
    return np.max(np.stack(norms, axis=0), axis=0)


def _filter_text_components(binary: np.ndarray, min_area: int = 4) -> np.ndarray:
    """Pastreaza doar componente care arata ca litere/cuvinte (filtreaza blob-uri mari)."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros(num, dtype=np.uint8)
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        aspect = w / max(1, h)
        is_text = (
            min_area <= area <= 12000
            and 0.04 <= aspect <= 30
            and 2 <= w <= 700
            and 2 <= h <= 130
        )
        if is_text:
            keep[i] = 1
    return keep[labels].astype(np.uint8) * 255


def _detect_garbage_region(gray: np.ndarray, win: int = 64) -> np.ndarray:
    """Detecteaza zona de val/shadow folosind varianta locala * intunecime medie."""
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (win, win))
    sq = cv2.boxFilter(g * g, -1, (win, win))
    var = np.maximum(sq - mean * mean, 0)
    std = np.sqrt(var)
    darkness = np.clip(220 - mean, 0, 255)
    score = std * darkness  # mare unde e textura agitata + intunecime
    s_norm = cv2.normalize(score, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(s_norm, 100, 255, cv2.THRESH_BINARY)

    # Doar componente foarte mari (>= 2% din imagine)
    n, lbls, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    final = np.zeros_like(mask)
    h, w = mask.shape
    min_area = int(h * w * 0.02)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            final[lbls == i] = 255
    return cv2.dilate(
        final, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
        iterations=1,
    )


def proc_inchis(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """
    Pentru documente unde textul e GRI / SLAB CONTRAST si vrei sa-l faci mai NEGRU.
    PASTREAZA anti-aliasing (italice, serife) - NU binarizeaza.

    Pipeline minimalist (fara CLAHE/unsharp -> fara umbre/halouri):
      1. Median 3x3 - praf fin
      2. LEVELS Photoshop: BP=80, WP=240, gamma=0.65
         output = ((input - 80) / 160) ^ (1/0.65) * 255
         Efect: bg (>240) -> alb pur 255
                ghost text (180) -> gri-deschis (~130, mai estompat)
                gri-text (100) -> dark (~12)

    De ce simplu:
      - CLAHE amplifica ghost text de pe spatele paginii -> umbre
      - Unsharp mask creeaza halouri in jurul literelor
      Le-am scos pe amandoua. Levels singur face curatia eficient.
    """
    gray = to_gray(img)

    # 1. Median 3x3 - praf fin
    g = cv2.medianBlur(gray, 3)

    # 2. Photoshop-style Levels (singurul pas vizual)
    BP, WP, gamma = 80, 240, 0.65
    f = g.astype(np.float32)
    norm = np.clip((f - BP) / max(1, WP - BP), 0, 1)
    leveled = np.power(norm, 1.0 / gamma) * 255
    return np.clip(leveled, 0, 255).astype(np.uint8)


def proc_fundal_negru(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """
    Pentru imagini cu FUNDAL NEGRU si TEXT LUMINOS (negative / scanari inversate).

    Pasi (din 'Fundal Negru.py'):
      1. Otsu threshold (auto-detect prag intre text luminos si fundal negru)
      2. Morfologic open 2x2 - elimina zgomot 'purici'
      3. Bitwise NOT - inversare la text negru pe fundal alb
    """
    gray = to_gray(img)
    # Otsu: text e mai deschis decat fundalul -> THRESH_BINARY (NU _INV)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((2, 2), np.uint8)
    clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    # Inversare: text alb (255) devine negru (0), fundal negru (0) devine alb (255)
    return cv2.bitwise_not(clean)


def proc_nou_v2(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """
    Pipeline V.2 - Sauvola + median + componente + erode (Photoshop "Minimum filter").

    Pasi:
      1. Sauvola binarizare adaptiva (T = m * (1 + k * (s/R - 1)))
      2. Median 3x3 - elimina punctele izolate (salt-and-pepper)
      3. Connected component analysis - sterge orice pata < 10 pixeli
      4. Erode 2x2 - ingroasa textul negru (echivalent Photoshop Minimum filter)
      5. Forteaza alb pur pe fundal
    """
    gray = to_gray(img)

    # === 1. SAUVOLA ===
    # Pe o pagină mare, varianta inițială ținea simultan în memorie 6-7 tablouri
    # float32 cât pagina întreagă. O singură copie poate avea peste 47 MiB, iar
    # filtrul ajungea să se oprească cu MemoryError. Calculăm aceleași formule în
    # benzi de 384 rânduri. Marginea de 12 pixeli face ca fiecare pixel din
    # interiorul benzii să vadă exact aceeași fereastră 25x25 ca înainte.
    window_size = 25
    k = 0.2
    R = 128.0
    stripe_height = 384
    radius = window_size // 2
    height = gray.shape[0]
    mask = np.empty_like(gray)

    for top in range(0, height, stripe_height):
        bottom = min(height, top + stripe_height)
        read_top = max(0, top - radius)
        read_bottom = min(height, bottom + radius)
        band = gray[read_top:read_bottom]

        # E[x] si E[x^2], ambele float32 fara a crea gray**2 la dimensiunea
        # intregii pagini. Refolosim sq_mean ca varianta, apoi ca abatere standard.
        mean = cv2.boxFilter(band, cv2.CV_32F, (window_size, window_size), normalize=True)
        sq_mean = cv2.sqrBoxFilter(band, cv2.CV_32F, (window_size, window_size), normalize=True)
        sq_mean -= mean * mean
        np.maximum(sq_mean, 0, out=sq_mean)
        np.sqrt(sq_mean, out=sq_mean)

        # T = mean * (1 - k + k * std / R), in-place pentru a nu aloca un
        # al treilea tablou float32 pentru prag.
        sq_mean *= (k / R)
        sq_mean += (1.0 - k)
        np.multiply(mean, sq_mean, out=mean)

        band_mask = np.full(band.shape, 255, dtype=np.uint8)
        band_mask[band < mean] = 0
        crop_top = top - read_top
        mask[top:bottom] = band_mask[crop_top:crop_top + (bottom - top)]

    # === 2. Median 3x3 - kill salt-and-pepper ===
    clean_mask = cv2.medianBlur(mask, 3)
    del mask

    # === 3. Connected component analysis - sterge pete mici (< 10 px) ===
    # Inversam (text alb pe fundal negru) ca sa lucram pe componente de text
    inv = cv2.bitwise_not(clean_mask)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    keep = np.zeros(num, dtype=np.uint8)
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= 10).astype(np.uint8)
    # Refoloşim bufferul clean_mask, în loc să construim încă 2-3 imagini de
    # dimensiunea paginii cât timp labels (int32) este încă în memorie.
    np.take(keep, labels, out=clean_mask)
    clean_mask *= np.uint8(255)
    cv2.bitwise_not(clean_mask, clean_mask)
    del inv, labels, stats, keep

    # === 4. Erode 2x2 - ingroasa textul negru ===
    # (in mask: text=0 negru, bg=255 alb. erode pe alb = scade alb -> creste negru)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    final_text = cv2.erode(clean_mask, kernel, dst=clean_mask, iterations=1)

    # === 5. Forteaza alb pur ===
    final_text[final_text > 200] = 255
    return final_text
# ============================================================
# Nou V.3 / V.4 - motor comun
# (portat din original_scripts/Nou V3.py si Nou V4.py)
#
# Fata de V.2:
#   - normalizare pe canale separate, nu pe gri. Hartia veche e maro: raportul
#     cerneala/hartie e de ~2.5 ori mai bun pe albastru decat pe gri, deci pe gri
#     semnele "=" din formulele sterse dispar complet.
#   - fundal prin inchidere morfologica, nu prin blur (blur-ul e tras in jos de
#     textul dens si lasa fantome).
#   - toti parametrii in inaltimi de litera, deduse din imagine (V.2 avea fereastra
#     fixa de 25 px, gresita pentru alta rezolutie).
#   - binarizare cu histereza: prag strict pentru nuclee sigure + prag permisiv
#     pentru trasee palide, pastrate doar unde un nucleu le confirma.
#   - curatare STRUCTURALA: pe scanarile astea petele de murdarie sunt mai
#     INTUNECATE decat textul sters, deci nici un prag de intunecime nu le separa.
#     Le separa pozitia - coridoarele randurilor de text.
#   - liniile lungi (filet antet, bare de fractie) sunt protejate; filtrul lui V.2
#     stergea orice mai lat de 700 px, adica exact filetul de la antet.
#
# V.4 adauga fata de V.3:
#   - deconvolutie Richardson-Lucy (pozele nu sunt doar intunecate, sunt
#     DEFOCALIZATE; deconvolutia inverseaza matematic imprastierea, nu e sharpen);
#   - binarizare la 2x, deci pragul decide pe jumatati de pixel pe trasaturi
#     subtiri; micsorarea inapoi da margini netede in loc de zimti.# ============================================================
# Nou V.3 / V.4 - motor comun (portat din original_scripts/Nou V3.py si V4.py)
def _v34_odd(n):
    n = int(round(n))
    return n + 1 if n % 2 == 0 else max(3, n)


def _v34_is_clean_scan(gray):
    """Fundalul e deja alb? (scanare procesata, nu fotografie de pagina)"""
    return bool(np.median(gray) >= 235 and (gray > 232).mean() >= 0.55)


def _v34_weighted_median(values, weights):
    order = np.argsort(values)
    cum = np.cumsum(weights[order].astype(np.float64))
    return float(values[order][np.searchsorted(cum, cum[-1] / 2.0)])


def _v34_estimate_text_height(binary):
    """Inaltimea corpului de litera. Mediana ponderata cu aria: praful are arie
    mica si nu trage rezultatul in jos, cum ar face o mediana simpla."""
    fallback = max(10.0, binary.shape[0] / 90.0)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n < 20:
        return fallback
    w, h, area = stats[1:, 2], stats[1:, 3], stats[1:, 4]
    ok = (area >= 8) & (h >= 4) & (w <= 6 * h) & (h <= binary.shape[0] * 0.05)
    if ok.sum() < 20:
        return fallback
    return max(6.0, _v34_weighted_median(h[ok], area[ok]))


def _v34_sauvola_threshold(gray, window, k, R=128.0):
    """Pragul Sauvola: T = m * (1 + k*(s/R - 1)). k mai mare = prag mai strict."""
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (window, window), normalize=True,
                         borderType=cv2.BORDER_REFLECT)
    sq = cv2.boxFilter(g * g, -1, (window, window), normalize=True,
                       borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(sq - mean * mean, 0))
    return mean * (1.0 + k * (std / R - 1.0))


# ------------------------------------------------------- iluminare si cerneala
def _v34_background(channel, radius, fast=True):
    """Suprafata de iluminare: inchidere morfologica (sterge textul) + netezire.

    `fast`: se calculeaza pe o imagine micsorata. Fundalul e neted prin definitie,
    deci nu se pierde precizie, dar e de ~10 ori mai rapid.
    """
    if not fast or radius < 24:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_v34_odd(radius), _v34_odd(radius)))
        bg = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, k)
        bg = cv2.medianBlur(bg, _v34_odd(radius // 2))
        return cv2.GaussianBlur(bg, (0, 0), radius / 3.0)

    f = max(2, int(radius // 12))
    h, w = channel.shape
    small = cv2.resize(channel, (max(8, w // f), max(8, h // f)),
                       interpolation=cv2.INTER_AREA)
    r = max(3.0, radius / f)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_v34_odd(r), _v34_odd(r)))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k)
    bg = cv2.medianBlur(bg, _v34_odd(max(3, r // 2)))
    bg = cv2.GaussianBlur(bg, (0, 0), max(1.0, r / 3.0))
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)


def _v34_photo_maps(bgr, radius, fast_bg=True):
    """Pentru fotografii: (cerneala 0..255, contrast absolut, neutralitate 0..1)."""
    norms, darks = [], []
    for i in range(3):
        ch = bgr[:, :, i]
        bg = _v34_background(ch, radius, fast_bg)
        norms.append(np.clip(ch.astype(np.float32) / np.maximum(bg, 1) * 255.0, 0, 255))
        darks.append(bg.astype(np.float32) - ch.astype(np.float32))
    ink = np.minimum(np.minimum(norms[0], norms[1]), norms[2])
    dmax = np.maximum(np.maximum(darks[0], darks[1]), darks[2])
    dmin = np.minimum(np.minimum(darks[0], darks[1]), darks[2])
    return ink, dmax, np.clip(dmin, 0, None) / np.maximum(dmax, 1.0)


def _v34_scan_maps(bgr):
    """Pentru scanari deja curate: canalul cel mai LUMINOS + neutralitatea.

    Un ghost roz e inchis pe verde/albastru dar deschis pe rosu, deci maximul il
    lasa deschis. Cerneala neagra e inchisa pe toate, deci maximul ramane inchis.
    """
    mx = np.max(bgr, axis=2)
    lo = np.min(bgr, axis=2).astype(np.float32)
    return mx, (255.0 - mx) / np.maximum(255.0 - lo, 1.0)


# ------------------------------------------------------------- deconvolutie
def _v34_richardson_lucy(img, sigma, iters=20, damp=1e-3):
    """Deconvolutie Richardson-Lucy cu pata gaussiana.

    Porneste de la imaginea observata si o corecteaza iterativ: reimprastie
    estimarea curenta, compara cu ce s-a masurat, ajusteaza. Converge la imaginea
    care, imprastiata, ar da poza reala.

    Pata fiind gaussiana, convolutia e separabila si simetrica, deci GaussianBlur
    inlocuieste exact cele doua filtrari 2D - aceeasi matematica, de cateva ori
    mai rapid (doua treceri 1D in loc de una 2D).

    sigma ~ inaltimea literei / 16 e sigur; mai mult inseamna inele in jurul
    literelor si textura de hartie amplificata.
    """
    observed = np.maximum(img.astype(np.float32), 0)
    est = observed.copy()
    tmp = np.empty_like(est)
    for _ in range(iters):
        cv2.GaussianBlur(est, (0, 0), sigma, dst=tmp, borderType=cv2.BORDER_REFLECT)
        np.divide(observed, np.maximum(tmp, damp), out=tmp)
        cv2.GaussianBlur(tmp, (0, 0), sigma, dst=tmp, borderType=cv2.BORDER_REFLECT)
        est *= tmp
        np.clip(est, 0, 255, out=est)
    return est


# --------------------------------------------------------- curatarea murdariei
def _v34_text_block(anchors, th, gap_mult=2.0, min_run_mult=6.0, margin_mult=2.5,
               quant=0.004, axes="x"):
    """Latimea oglinzii de text, dedusa din randurile lungi.

    Se unesc pe orizontala literele confirmate; doar sirurile mai lungi de 6
    inaltimi de litera trec drept rand de text. Umbra de cotor si murdaria de pe
    margini nu formeaza randuri, deci raman in afara.

    Doar pe orizontala: pe verticala, un rand scurt de la baza paginii ar fi
    taiat pe nedrept.
    """
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (_v34_odd(th * gap_mult), 1))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(anchors, cv2.MORPH_CLOSE, k), connectivity=8)
    if n <= 1:
        return None
    lut = np.zeros(n, np.uint8)
    lut[1:][stats[1:, cv2.CC_STAT_WIDTH] >= th * min_run_mult] = 1
    rows = lut[labels]
    if rows.sum() < 50 * th:
        return None

    def span(profile):
        c = np.cumsum(profile) / profile.sum()
        return int(np.searchsorted(c, quant)), int(np.searchsorted(c, 1 - quant))

    m = int(th * margin_mult)
    h, w = anchors.shape
    y0, y1 = span(rows.sum(axis=1).astype(np.float64)) if "y" in axes else (0, h - 1)
    x0, x1 = span(rows.sum(axis=0).astype(np.float64)) if "x" in axes else (0, w - 1)
    box = np.zeros((h, w), np.uint8)
    box[max(0, y0 - m):min(h, y1 + m + 1), max(0, x0 - m):min(w, x1 + m + 1)] = 255
    return box


def _v34_select_text(weak, seeds, cores, th, min_area_frac=0.025, glyph_h_frac=0.40,
                glyph_a_frac=0.10, reach_mult=7.0, rise_mult=0.9, near_mult=1.6,
                use_block=True, block_axes="x", require_core=False):
    """Alege ce componente sunt text si sterge restul.

    Ancore  = litere de marime normala cu samanta + liniile lungi (bare de
              fractie, filetul de la antet).
    Coridor = banda orizontala din jurul ancorelor, adica randul de text.
              Formulele au spatii mari intre simboluri, de aceea raza e de 7
              inaltimi de litera.
    require_core = pe scanari curate cerneala reala e intotdeauna intunecata,
              deci orice componenta fara miez intunecat e ghost de pe verso. Pe
              fotografii textul palid poate sa n-aiba miez, si acolo il apara
              doar coridorul randului.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    if n <= 1:
        return weak
    x, y, w, h, area = (stats[1:, i] for i in range(5))

    seeded = np.bincount(labels[seeds > 0].ravel(), minlength=n)[1:] > 0
    cored = np.bincount(labels[cores > 0].ravel(), minlength=n)[1:] > 0

    is_line = (w >= 4 * th) | (h >= 4 * th)
    is_glyph = (h >= glyph_h_frac * th) & (area >= glyph_a_frac * th * th)
    if require_core:
        # Pe scanari curate miezul intunecat e deja dovada ca e cerneala, deci el
        # decide si cine deschide coridoare. Daca s-ar cere samanta MARE, literele
        # dintr-o banda palida (cuta de hartie) ar avea miezuri prea subtiri, n-ar
        # mai genera coridor, si randul s-ar taia brusc la o raza de coridor dupa
        # ultima litera bine tiparita - exact ca in "care in cei 87 de ani".
        is_line &= cored          # o dara lunga de umbra nu are miez intunecat
        anchor = (cored & is_glyph) | is_line
    else:
        anchor = (seeded & is_glyph) | is_line

    lut = np.zeros(n, np.uint8)
    lut[1:][anchor] = 255
    anchor_mask = lut[labels]

    cy = np.clip(y + h // 2, 0, weak.shape[0] - 1)
    cx = np.clip(x + w // 2, 0, weak.shape[1] - 1)

    if use_block:
        box = _v34_text_block(anchor_mask, th, axes=block_axes)
        if box is not None:
            anchor &= box[cy, cx] > 0
            lut[:] = 0
            lut[1:][anchor] = 255
            anchor_mask = lut[labels]

    far = cv2.dilate(anchor_mask, cv2.getStructuringElement(
        cv2.MORPH_RECT, (_v34_odd(th * reach_mult), _v34_odd(th * rise_mult))))
    close = cv2.dilate(anchor_mask, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (_v34_odd(th * near_mult), _v34_odd(th * near_mult))))
    in_far = far[cy, cx] > 0
    in_close = close[cy, cx] > 0

    min_area = max(3.0, min_area_frac * th * th)
    # "tiny" = punct de i, virgula, diacritic, fir de praf. Barele lui "=" si "-"
    # sunt late, deci nu intra aici si nu sunt obligate sa stea lipite de o litera.
    tiny = (w <= 0.6 * th) & (h <= 0.6 * th)

    keep = anchor
    if require_core:
        # pe scanari curate "cored" e deja o dovada tare (cerneala chiar neagra),
        # deci e destul sa fie pe un rand de text. Altfel fragmentele de litera
        # rupte de o cuta de hartie ar fi luate drept praf si sterse.
        keep |= in_far & cored
    else:
        keep |= in_far & ~tiny & (seeded | is_glyph | (area >= min_area))
        keep |= in_close & tiny & (area >= min_area)

    out = np.zeros(n, np.uint8)
    out[1:][keep] = 255
    return out[labels]


def _v34_render(binary, ratio, thicken=0.0, smooth=0.6, scale=1.0):
    """`binary` e la scara de lucru; `ratio` = marimea ceruta / scara de lucru.

    `thicken` e exprimat in pixeli ai imaginii ORIGINALE, deci grosimea vizuala
    iese la fel si cand se lucreaza la 1x si cand se lucreaza la 2x.
    """
    out = binary
    r = thicken * scale
    if r >= 0.5:
        out = cv2.dilate(out, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (_v34_odd(2 * r + 1),) * 2))
    if abs(ratio - 1.0) > 1e-6:
        # INTER_AREA produce tonuri intermediare = antialiasing pe gratis
        out = cv2.resize(out, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    elif smooth:
        out = cv2.GaussianBlur(out, (0, 0), smooth)
    return np.clip(255 - out, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------- pipeline
def _nou_v34_engine(img, scale=2.0, out_scale=1.0, deconv=True, deconv_iters=20,
                deconv_sigma_frac=1 / 16.0, k_hi=0.25, k_lo=0.06, win_mult=1.6,
                radius_mult=1.2, seed_area_frac=0.05, min_contrast=15,
                min_neutral=0.35, scan_strong=0.62, scan_weak=1.35, thicken=0.75,
                smooth=0.6, fast_bg=True, min_area_frac=0.025, reach_mult=7.0,
                near_mult=1.6, block_axes="x", info=None):
    """Returneaza grayscale: text negru pe fundal alb.

    scale     - rezolutia de lucru la binarizare (2.0 = supersampling 2x)
    out_scale - marimea fisierului de iesire fata de original (1.0 sau 2.0)
    """
    bgr = to_bgr(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clean = _v34_is_clean_scan(gray)
    if info is not None:
        info["clean"] = clean

    if clean:
        # ---- scanare deja curata: prag strict, fara deconvolutie
        raw, neutral = _v34_scan_maps(bgr)
        ok = neutral >= min_neutral

        def levels(w):
            """Nivelul de referinta al cernelii: Otsu doar pe pixelii care nu sunt
            hartie curata (altfel varful urias de alb trage pragul in sus)."""
            w8 = np.clip(w, 0, 255).astype(np.uint8)
            d = w8[w8 < 0.92 * np.percentile(w8, 95)]
            if d.size <= 500:
                return 128.0
            r, _ = cv2.threshold(d.reshape(-1, 1), 0, 255,
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return float(r)

        # pas 1: scara textului, pe imaginea bruta
        th_native = _v34_estimate_text_height(
            ((raw < scan_strong * levels(raw)) & ok).astype(np.uint8) * 255)

        # pas 2: si o scanare "curata" poate avea o cuta de hartie - o banda lata
        # in care hartia e mai inchisa intr-o parte si mai deschisa in cealalta.
        # Un prag global o transforma in dara neagra pe o parte si mananca litere
        # pe cealalta. Normalizarea la fundal aplatizeaza cuta inainte de prag.
        bg = np.maximum(_v34_background(raw, max(15, th_native * radius_mult), fast_bg), 1)
        work = np.clip(raw.astype(np.float32) / bg.astype(np.float32) * 255.0, 0, 255)
        ref = levels(work)
        t_hi, t_lo = scan_strong * ref, scan_weak * ref
        th = th_native * scale

        # Miezurile se calculeaza INTOTDEAUNA la rezolutia nativa: la marire,
        # pixelii de iesire nu cad exact peste cei de intrare, deci interpolarea
        # amesteca un miez intunecat de 1 px cu vecinii albi si acesta se pierde.
        # O masca binara, in schimb, se mareste fara pierdere.
        cores = ((work < t_hi) & ok).astype(np.uint8) * 255
        if scale != 1.0:
            work = cv2.resize(work, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_LANCZOS4)
            ok = cv2.resize(ok.astype(np.uint8), None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_NEAREST) > 0
            cores = cv2.resize(cores, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_NEAREST)
        weak = ((work < t_lo) & ok).astype(np.uint8) * 255
    else:
        # ---- fotografie de pagina: tot lantul
        rough = max(15, gray.shape[0] // 80)
        g0 = _v34_photo_maps(bgr, rough, fast_bg)[0].astype(np.uint8)
        otsu, _ = cv2.threshold(g0, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th_native = _v34_estimate_text_height((g0 < otsu).astype(np.uint8) * 255)

        ink, contrast, neutral = _v34_photo_maps(bgr, max(15, th_native * radius_mult),
                                            fast_bg)
        ink = cv2.medianBlur(ink.astype(np.uint8), 3).astype(np.float32)

        if deconv and deconv_iters > 0:
            sigma = th_native * deconv_sigma_frac
            if sigma > 0.4:
                ink = _v34_richardson_lucy(ink, sigma, deconv_iters)

        ok = (contrast >= min_contrast) & (neutral >= min_neutral)
        th = th_native * scale
        if scale != 1.0:
            ink = cv2.resize(ink, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_LANCZOS4)
            ok = cv2.resize(ok.astype(np.uint8), None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_NEAREST) > 0
        g = np.clip(ink, 0, 255).astype(np.uint8)
        gf = g.astype(np.float32)
        window = _v34_odd(th * win_mult)
        weak = ((gf < _v34_sauvola_threshold(g, window, k_lo)) & ok).astype(np.uint8) * 255
        cores = ((gf < _v34_sauvola_threshold(g, window, k_hi)) & ok).astype(np.uint8) * 255

    # semintele = miezurile destul de mari ca sa genereze un rand (praful, nu)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cores, connectivity=8)
    lut = np.zeros(n, np.uint8)
    lut[1:][stats[1:, cv2.CC_STAT_AREA] >= seed_area_frac * th * th] = 255
    seeds = lut[labels]

    binary = _v34_select_text(weak, seeds, cores, th, min_area_frac=min_area_frac,
                         reach_mult=reach_mult, near_mult=near_mult,
                         block_axes=block_axes, require_core=clean)
    return _v34_render(binary, out_scale / scale, thicken=thicken, smooth=smooth,
                  scale=scale)


def proc_nou_v3(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """Nou V.3 - identic cu original_scripts/Nou V3.py, presetul "curat"."""
    return _nou_v34_engine(img, scale=1.0, out_scale=1.0, deconv=False)


def proc_nou_v4(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """Nou V.4 - original_scripts/Nou V4.py, presetul "clar".

    Deconvolutie + binarizare la 2x, dar iesirea ramane la marimea imaginii de
    intrare. Pentru fisier la rezolutie dubla foloseste scriptul standalone cu
    presetul "clar2x".
    """
    return _nou_v34_engine(img, scale=2.0, out_scale=1.0, deconv=True)


_NOU_V5_MODULE = None
_NOU_V6_MODULE = None
_NOU_V7_MODULE = None
_NOU_V8_MODULE = None
_NOU_V9_MODULE = None
_NOU_V10_MODULE = None
_NOU_V11_MODULE = None
_UMBRA_VARIANTS_MODULE = None


def proc_nou_v5(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """V2 curat + completari V5 limitate la vecinatatea textului confirmat."""
    global _NOU_V5_MODULE
    if _NOU_V5_MODULE is None:
        script_path = ORIGINAL_SCRIPTS_DIR / "Nou V5.py"
        spec = importlib.util.spec_from_file_location("_nou_v5_filter", script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Nu pot incarca filtrul Nou V.5: {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _NOU_V5_MODULE = module
    v5 = _NOU_V5_MODULE.process(img, thicken=1)

    # V2 este foarte bun la respingerea punctelor produse de umbre, dar poate
    # pierde fragmente palide. Il folosim drept ancora: V5 are voie sa adauge
    # cerneala numai la maximum 3 pixeli de textul confirmat de V2. In acest
    # fel V5 nu poate reintroduce puncte izolate intre litere/randuri.
    v2 = proc_nou_v2(img, filepath)
    v2_ink = (v2 < 128).astype(np.uint8)
    v5_ink = (v5 < 128).astype(np.uint8)
    support = cv2.dilate(
        v2_ink,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        iterations=1,
    )
    combined = v2_ink | (v5_ink & support)
    return 255 - combined * 255


def proc_nou_v6(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """V5 garantat integral + deconvolutie si supersampling V6 la 1.8x."""
    global _NOU_V6_MODULE
    if _NOU_V6_MODULE is None:
        script_path = ORIGINAL_SCRIPTS_DIR / "Nou V6.py"
        spec = importlib.util.spec_from_file_location("_nou_v6_filter", script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Nu pot incarca filtrul Nou V.6: {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _NOU_V6_MODULE = module
    v6 = _NOU_V6_MODULE.process(img, scale=1.8, partner=None)

    # Regula de siguranta: V6 nu are voie sa piarda niciun caracter pe care
    # filtrul V5 il reda deja corect. Marim masca V5 cu nearest-neighbor si o
    # unim cu completarile V6. Este important mai ales pentru sursele alb-negru.
    v5 = proc_nou_v5(img, filepath)
    v5_ink = cv2.resize(
        (v5 < 128).astype(np.uint8),
        (v6.shape[1], v6.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    v6_ink = (v6 < 128).astype(np.uint8)
    return 255 - (v5_ink | v6_ink) * 255


def proc_nou_v7(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """V6 complet + eliminarea contextuala a prafului dintre randuri."""
    global _NOU_V7_MODULE
    if _NOU_V7_MODULE is None:
        script_path = ORIGINAL_SCRIPTS_DIR / "Nou V7.py"
        spec = importlib.util.spec_from_file_location("_nou_v7_filter", script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Nu pot incarca filtrul Nou V.7: {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _NOU_V7_MODULE = module
    return _NOU_V7_MODULE.process_from_v6(proc_nou_v6(img, filepath))


def proc_nou_v8(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """Restaurare independenta la 3x pentru fotografii cu text foarte mic."""
    global _NOU_V8_MODULE
    if _NOU_V8_MODULE is None:
        script_path = ORIGINAL_SCRIPTS_DIR / "Nou V8.py"
        spec = importlib.util.spec_from_file_location("_nou_v8_filter", script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Nu pot incarca filtrul Nou V.8: {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _NOU_V8_MODULE = module
    return _NOU_V8_MODULE.process(img, scale=3.0, sensitivity=0.16)


def proc_nou_v9(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """Fotografie de carte -> pagini separate, indreptate, decupate si marite 3x."""
    global _NOU_V9_MODULE
    if _NOU_V9_MODULE is None:
        script_path = ORIGINAL_SCRIPTS_DIR / "Nou V9.py"
        spec = importlib.util.spec_from_file_location("_nou_v9_filter", script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Nu pot incarca filtrul Nou V.9: {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _NOU_V9_MODULE = module
    pages = _NOU_V9_MODULE.process(img, zoom=4.0, final=3.0, sensitivity=0.20)
    return _stack_pages_vertically(pages)


def proc_nou_v10(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """Restaurare statistica 3x pentru fotografii de carte cu text fin."""
    global _NOU_V10_MODULE
    if _NOU_V10_MODULE is None:
        script_path = ORIGINAL_SCRIPTS_DIR / "Nou V10.py"
        spec = importlib.util.spec_from_file_location("_nou_v10_filter", script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Nu pot incarca filtrul Nou V.10: {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _NOU_V10_MODULE = module

    # Aplicatia furnizeaza BGR; V10 standalone citeste imagini PIL in RGB.
    if img.ndim == 2:
        pil_input = Image.fromarray(img)
    else:
        pil_input = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    result, _stats = _NOU_V10_MODULE.process(pil_input, scale=3.0, preset="auto")
    return result


_ROSU_MODULES: dict = {}


def _load_rosu_module(nume: str):
    """Incarca o singura data 'Rosu Bold.py' / 'Rosu Normal.py'."""
    if nume not in _ROSU_MODULES:
        script_path = ORIGINAL_SCRIPTS_DIR / f"{nume}.py"
        spec = importlib.util.spec_from_file_location(
            "_" + nume.lower().replace(" ", "_") + "_filter", script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Nu pot incarca filtrul {nume}: {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _ROSU_MODULES[nume] = module
    return _ROSU_MODULES[nume]


def proc_rosu_bold(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """Scoate fundalul rosu de sub text, cu litere ingrosate."""
    return _load_rosu_module("Rosu Bold").process(to_bgr(img), filepath)


def proc_rosu_normal(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """Scoate fundalul rosu de sub text, cu litere de grosime normala."""
    return _load_rosu_module("Rosu Normal").process(to_bgr(img), filepath)


def _load_nou_v11_module():
    """Incarca o singura data V11, inclusiv variantele Native RL."""
    global _NOU_V11_MODULE
    if _NOU_V11_MODULE is None:
        script_path = ORIGINAL_SCRIPTS_DIR / "Nou V11.py"
        spec = importlib.util.spec_from_file_location("_nou_v11_filter", script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Nu pot incarca filtrul Nou V.11: {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _NOU_V11_MODULE = module
    return _NOU_V11_MODULE


def proc_nou_v11(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
    """Text mai inchis si mai clar, pastrand tonurile de gri ale formulelor."""
    result, _stats = _load_nou_v11_module().process(img, preset="dark", scale=1.0)
    return result


def proc_nou_v11_native(img: np.ndarray, variant: str) -> np.ndarray:
    """V11 cu deconvolutie nativa: light, medium sau strong."""
    result, _stats = _load_nou_v11_module().process_native(img, variant=variant)
    return result


def _load_umbra_variants_module():
    """Incarca motorul comun pentru Umbra_A ... Umbra_I."""
    global _UMBRA_VARIANTS_MODULE
    if _UMBRA_VARIANTS_MODULE is None:
        script_path = ORIGINAL_SCRIPTS_DIR / "Umbra_variants.py"
        spec = importlib.util.spec_from_file_location("_umbra_variants_filter", script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Nu pot incarca variantele Umbra: {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _UMBRA_VARIANTS_MODULE = module
    return _UMBRA_VARIANTS_MODULE


def _make_umbra_variant_processor(variant: str):
    def _processor(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
        return _load_umbra_variants_module().process(img, variant, filepath)

    return _processor


def _umbra_variant_filter_specs() -> dict:
    descriptions = {
        "A": "Prag strict pentru umbre palide.",
        "B": "Prag local Sauvola strict.",
        "C": "Nucleu intunecat cu vecinatate larga.",
        "D": "Black-hat strict pentru fundal neuniform.",
        "E": "Reduce umbrele, pastrand tonuri de gri.",
        "F": "Nucleu foarte strict: elimina maximum de umbre.",
        "G": "Nucleu strict echilibrat.",
        "H": "Elimina morfologic umbrele subtiri.",
        "I": "Foloseste optional a doua scanare similara din acelasi folder.",
    }
    scripts_dir = ORIGINAL_SCRIPTS_DIR
    return {
        f"umbra_{variant.lower()}": {
            "label": f"Umbra_{variant}",
            "desc": descriptions[variant],
            "fn": _make_umbra_variant_processor(variant),
            "make_pdf": False,
            "jpeg_quality": 92,
            "group": "Shadows & Linii",
            "source_path": str(scripts_dir / f"Umbra_{variant}.py"),
            "source_name": f"Umbra_{variant}",
        }
        for variant in "ABCDEFGHI"
    }


def _stack_pages_vertically(pages: list) -> np.ndarray:
    """V9 poate intoarce doua pagini (stanga/dreapta). Aplicatia lucreaza cu o
    singura imagine per fisier, deci le punem una sub alta, pe latimea maxima,
    cu o banda alba intre ele. Asa fiecare pagina ocupa toata latimea si litera
    ramane de circa 3 ori mai mare decat in fotografia initiala."""
    pages = [p for p in pages if p is not None and p.size]
    if not pages:
        raise RuntimeError("Filtrul Nou V.9 nu a produs nicio pagina.")
    pages = [p if p.ndim == 2 else cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in pages]
    if len(pages) == 1:
        return pages[0]
    width = max(p.shape[1] for p in pages)
    padded = []
    for i, page in enumerate(pages):
        pad = width - page.shape[1]
        left = pad // 2
        if pad:
            page = cv2.copyMakeBorder(page, 0, 0, left, pad - left,
                                      cv2.BORDER_CONSTANT, value=255)
        if i:
            padded.append(np.full((max(8, width // 120), width), 255, np.uint8))
        padded.append(page)
    return np.vstack(padded)


# Registrul filtrelor (cheia = id intern, value = label scurt, descriere, functie, has_pdf, jpeg_quality, group)
FILTERS = {
    # ----- Grup 1: Text negru pe alb/galben (4 filtre originale) -----
    "alb_simplu": {
        "label": "Alb (PNG)",
        "desc": "Algoritm avansat 08 + fallback coperti.\nDoar PNG, fundal alb.",
        "fn": proc_alb_simplu,
        "make_pdf": False,
        "jpeg_quality": 92,
        "group": "Text negru",
    },
    "alb_pdf": {
        "label": "Alb +PDF",
        "desc": "Algoritm avansat 08, fundal alb.\nGenereaza si JPG comprimat + PDF.",
        "fn": proc_alb_pdf,
        "make_pdf": True,
        "jpeg_quality": 92,
        "group": "Text negru",
    },
    "galben_pdf": {
        "label": "Galben +PDF",
        "desc": "Algoritm avansat 08, fundal galben.\nGenereaza si JPG comprimat + PDF.",
        "fn": proc_galben_pdf,
        "make_pdf": True,
        "jpeg_quality": 92,
        "group": "Text negru",
    },
    "galben_v1": {
        "label": "Galben V1",
        "desc": "Versiunea veche (adaptive threshold + upscale).\nFundal galben, text mai gros.",
        "fn": proc_galben_v1,
        "make_pdf": True,
        "jpeg_quality": 85,
        "group": "Text negru",
    },
    # ----- Grup 2: Shadows & Underlines (5 filtre noi) -----
    "shadow_only": {
        "label": "Umbra",
        "desc": "Elimina shadow/ghost text.\n(gamma 2.5 + threshold 170)",
        "fn": proc_shadow_only,
        "make_pdf": False,
        "jpeg_quality": 92,
        "group": "Shadows & Linii",
    },
    "umbra_plus": {
        "label": "Umbra++",
        "desc": "Ruleaza Umbra, apoi Nou V.2, fara fisier temporar.\n"
                "La Salveaza TOATE: JPG comprimat + Output.pdf.",
        "fn": proc_umbra_plus,
        "make_pdf": True,
        "jpeg_quality": 92,
        "group": "Shadows & Linii",
    },
    **_umbra_variant_filter_specs(),
    "red_lines_only": {
        "label": "Linii color",
        "desc": "Elimina sublinieri colorate.\n(HSV desaturare + binarizare adaptiva)",
        "fn": proc_red_lines_only,
        "make_pdf": False,
        "jpeg_quality": 92,
        "group": "Shadows & Linii",
    },
    "rosu_bold": {
        "label": "Rosu Bold",
        "desc": "Scoate fundalul rosu (si roz, caramiziu, portocaliu)\n"
                "de sub text. Litere putin mai groase.",
        "fn": proc_rosu_bold,
        "source_path": str(ORIGINAL_SCRIPTS_DIR / "Rosu Bold.py"),
        "source_name": "Rosu Bold",
        "make_pdf": False,
        "jpeg_quality": 95,
        "group": "Shadows & Linii",
    },
    "rosu_normal": {
        "label": "Rosu Normal",
        "desc": "Scoate fundalul rosu (si roz, caramiziu, portocaliu)\n"
                "de sub text. Litere de grosime normala.",
        "fn": proc_rosu_normal,
        "source_path": str(ORIGINAL_SCRIPTS_DIR / "Rosu Normal.py"),
        "source_name": "Rosu Normal",
        "make_pdf": False,
        "jpeg_quality": 95,
        "group": "Shadows & Linii",
    },
    "bold_sharp": {
        "label": "Bold + Sharp",
        "desc": "Linii color (multi) + setari PhotoScape +\nsharpening + ingrosare text. Pastreaza culoarea.",
        "fn": proc_bold_sharp,
        "make_pdf": False,
        "jpeg_quality": 92,
        "group": "Shadows & Linii",
    },
    "nou_v2": {
        "label": "Nou V.2",
        "desc": "Pentru scanari cu val/shadow puternic + ghost text.\n"
                "Multi-sigma background normalization + adaptive threshold +\n"
                "filtrare componente. Mai eficient decat Umbra/Linii inpaint.",
        "fn": proc_nou_v2,
        "make_pdf": False,
        "jpeg_quality": 92,
        "group": "Shadows & Linii",
    },
    "nou_v5": {
        "label": "Nou V.5",
        "desc": "Text negru pe alb perfect pentru pagini cu umbre, valuri,\n"
                "pete colorate si text palid. Pastreaza literele fine si\n"
                "ingroasa moderat textul.",
        "fn": proc_nou_v5,
        "make_pdf": False,
        "jpeg_quality": 92,
        "group": "Shadows & Linii",
    },
    "nou_v7": {
        "label": "Nou V.7",
        "desc": "V.6 + analiza contextuala a randurilor si formulelor.\n"
                "Pastreaza indicii/exponentii apropiati de text si elimina\n"
                "mai multe puncte izolate din spatiile goale.",
        "fn": proc_nou_v7,
        "make_pdf": False,
        "jpeg_quality": 95,
        "group": "Shadows & Linii",
    },
    "nou_v8": {
        "label": "Nou V.8",
        "desc": "Pentru fotografii de carte cu litere foarte mici.\n"
                "Normalizeaza umbrele, mareste 3x cu Lanczos si aplica\n"
                "prag local dupa marire pentru a pastra caracterele fine.",
        "fn": proc_nou_v8,
        "make_pdf": False,
        "jpeg_quality": 95,
        "group": "Shadows & Linii",
        "source_path": str(ORIGINAL_SCRIPTS_DIR / "Nou V8.py"),
        "source_name": "Nou V8",
    },
    "nou_v9": {
        "label": "Nou V.9",
        "desc": "Pentru fotografii de carte cu doua pagini in cadru.\n"
                "Izoleaza hartia (fara maini/masa), taie la cotor, indreapta\n"
                "randurile, decupeaza marginile si mareste 3x (via 4x).\n"
                "Iesire gri (nu binarizeaza) - mai lizibila pe foto neclare.",
        "fn": proc_nou_v9,
        "make_pdf": False,
        "jpeg_quality": 95,
        "group": "Shadows & Linii",
        "source_path": str(ORIGINAL_SCRIPTS_DIR / "Nou V9.py"),
        "source_name": "Nou V9",
    },
    "nou_v10": {
        "label": "Nou V.10",
        "desc": "Pentru fotografii de carte cu text fin si iluminare neuniforma.\n"
                "Analizeaza statistic contrastul, normalizeaza hartia si\n"
                "mareste 3x cu prag adaptiv pentru litere clare.",
        "fn": proc_nou_v10,
        "make_pdf": False,
        "jpeg_quality": 95,
        "group": "Shadows & Linii",
        "source_path": str(ORIGINAL_SCRIPTS_DIR / "Nou V10.py"),
        "source_name": "Nou V10",
    },
    "nou_v11": {
        "label": "Nou V.11",
        "desc": "Pentru scanari gri deja lizibile, dar cu text prea palid.\n"
                "Uniformizeaza hartia, inchide cerneala si accentueaza\n"
                "contururile, pastrand formulele si tonurile fine.",
        "fn": proc_nou_v11,
        "make_pdf": False,
        "jpeg_quality": 95,
        "group": "Shadows & Linii",
        "source_path": str(ORIGINAL_SCRIPTS_DIR / "Nou V11.py"),
        "source_name": "Nou V11",
    },
    "fundal_negru": {
        "label": "Fundal Negru",
        "desc": "Pentru imagini cu FUNDAL NEGRU si text luminos.\n"
                "Otsu auto-threshold + open 2x2 + inversare ->\n"
                "rezultat: text negru pe fundal alb pur.",
        "fn": proc_fundal_negru,
        "make_pdf": False,
        "jpeg_quality": 92,
        "group": "Shadows & Linii",
    },
    "inchis": {
        "label": "Inchis",
        "desc": "Pentru text GRI / slab contrast: il face mai inchis.\n"
                "Levels (BP=80, WP=210) + gamma 0.85 + unsharp mask.\n"
                "PASTREAZA anti-aliasing (italice, serife) - NU binarizeaza.",
        "fn": proc_inchis,
        "make_pdf": False,
        "jpeg_quality": 92,
        "group": "Shadows & Linii",
    },
}


# ============================================================
# Template-uri PhotoScape externe
# ============================================================
PHOTOSCAPE_SCRIPTS_DIR = ORIGINAL_SCRIPTS_DIR / "Photoscape"
PHOTOSCAPE_FILTER_IDS: list[str] = []
_PHOTOSCAPE_MODULE_CACHE = {}
_PHOTOSCAPE_MODULE_LOCK = threading.Lock()


def _load_photoscape_module(script_path: Path):
    """Incarca lazy un script PhotoScape standalone si il pastreaza in cache."""
    key = str(script_path.resolve())
    with _PHOTOSCAPE_MODULE_LOCK:
        if key in _PHOTOSCAPE_MODULE_CACHE:
            return _PHOTOSCAPE_MODULE_CACHE[key]
        module_name = f"_photoscape_model_{len(_PHOTOSCAPE_MODULE_CACHE) + 1}"
        spec = importlib.util.spec_from_file_location(module_name, script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Nu pot incarca scriptul PhotoScape: {script_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _PHOTOSCAPE_MODULE_CACHE[key] = module
        return module


def _make_photoscape_processor(script_path: Path):
    """Intoarce o functie compatibila cu FILTERS: fn(img, filepath=None)."""
    def _processor(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
        module = _load_photoscape_module(script_path)
        if hasattr(module, "proc_photoscape"):
            return module.proc_photoscape(img)
        if hasattr(module, "proc_inchis"):
            return module.proc_inchis(img)
        raise RuntimeError(
            f"Scriptul PhotoScape nu are proc_photoscape/proc_inchis: {script_path.name}"
        )

    return _processor


def _register_photoscape_filters() -> None:
    if not PHOTOSCAPE_SCRIPTS_DIR.is_dir():
        return
    scripts = sorted(PHOTOSCAPE_SCRIPTS_DIR.glob("*.py"), key=lambda p: p.name.lower())
    for idx, script_path in enumerate(scripts, 1):
        fid = f"photoscape_model_{idx:02d}"
        PHOTOSCAPE_FILTER_IDS.append(fid)
        FILTERS[fid] = {
            "label": f"Model {idx}",
            "desc": (
                f"Template PhotoScape: {script_path.stem}\n"
                f"Fisier: {script_path.name}"
            ),
            "fn": _make_photoscape_processor(script_path),
            "make_pdf": True,
            "jpeg_quality": 90,
            "group": "PhotoScape",
            "is_photoscape": True,
            "source_path": str(script_path),
            "source_name": script_path.stem,
        }


# ============================================================
# Template-uri Linie din original_scripts/new
# ============================================================
LINE_SCRIPTS_DIR = ORIGINAL_SCRIPTS_DIR / "new"
LINE_SCRIPT_FILES = [
    "OCR convert to text API ClaudeAI 3.py",
    "OCR convert to text API ClaudeAI 2.py",
    "OCR convert to text API ClaudeAI.py",
    "Improved_Remove_Shadows_And_Red_Lines ALL IMAGES.py",
    "Improved_Remove_Shadows_And_Red_Lines.py",
    "Improved_Remove_Shadows_And_Red_Lines 2.py",
    "Perfect Remove red lines FULL (fara crop).py",
    "Perfect 3 Remove shadow.py",
    "PERFECT FINAL Remove shadow + Remove red line.py",
]


def _line_soft_ocr_page(img: np.ndarray, strength: int = 1) -> np.ndarray:
    """Curatare locala inspirata de scripturile OCR, fara apel API."""
    gray = to_gray(img)
    norm = _multi_sigma_normalize(gray, sigmas=(18, 45, 90))
    norm = cv2.medianBlur(norm, 3)

    block = 35 if strength >= 2 else 31
    c_value = 11 if strength >= 2 else 9
    text_mask = cv2.adaptiveThreshold(
        norm,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        c_value,
    )
    text_mask = _filter_text_components(text_mask, min_area=4)
    if strength >= 2:
        text_mask = cv2.dilate(
            text_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)),
            iterations=1,
        )

    black_point = 118 if strength >= 2 else 105
    paper = levels_like_photoshop(norm, black_point, 245)
    paper = np.clip(paper.astype(np.float32) * (1.06 if strength >= 2 else 1.03), 0, 255)
    alpha = cv2.GaussianBlur(text_mask, (3, 3), 0.45).astype(np.float32) / 255.0
    text_value = 5 if strength >= 2 else 18
    out = paper * (1.0 - alpha) + text_value * alpha
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[out > 246] = 255
    return out


def _line_antialias_levels(img: np.ndarray) -> np.ndarray:
    """Inchide textul gri, dar pastreaza margini anti-aliased."""
    gray = to_gray(img)
    norm = normalize_paper(gray, sigma=30)
    norm = cv2.medianBlur(norm, 3)
    f = norm.astype(np.float32)
    f = np.clip((f - 72) / max(1, 242 - 72), 0, 1)
    leveled = np.power(f, 1.0 / 0.62) * 255
    leveled = np.clip(leveled, 0, 255).astype(np.uint8)
    blur = cv2.GaussianBlur(leveled, (0, 0), 1.1)
    sharp = cv2.addWeighted(leveled, 1.35, blur, -0.35, 0)
    sharp[sharp > 248] = 255
    return sharp


def _line_context_underline_mask(
    gray: np.ndarray,
    low: int = 150,
    high: int = 220,
    bg_thresh: int = 220,
    check_dist: int = 3,
) -> np.ndarray:
    candidate = (gray >= low) & (gray <= high)
    above_mean = np.zeros_like(gray, dtype=np.float32)
    below_mean = np.zeros_like(gray, dtype=np.float32)
    for dist in range(1, check_dist + 1):
        above_mean += np.roll(gray, dist, axis=0).astype(np.float32)
        below_mean += np.roll(gray, -dist, axis=0).astype(np.float32)
    above_mean /= check_dist
    below_mean /= check_dist
    mask = candidate & (above_mean > bg_thresh) & (below_mean > bg_thresh)
    mask[:check_dist, :] = False
    mask[-check_dist:, :] = False
    mask_u8 = mask.astype(np.uint8) * 255
    mask_u8 = cv2.morphologyEx(
        mask_u8,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (28, 1)),
    )
    return cv2.dilate(
        mask_u8,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
        iterations=1,
    )


def _line_context_processor(img: np.ndarray) -> np.ndarray:
    bgr = to_bgr(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = _line_context_underline_mask(gray)
    if np.any(mask > 0):
        bgr = cv2.inpaint(bgr, mask, 3, cv2.INPAINT_TELEA)
    clean_gray = normalize_paper(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), sigma=25)
    clean_gray = cv2.GaussianBlur(clean_gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        clean_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        25,
        12,
    )


def _line_photoscape_local(img: np.ndarray) -> np.ndarray:
    bgr = to_bgr(img)
    lines_mask = _detect_colored_lines_multi(bgr)
    if np.any(lines_mask > 0):
        bgr = _remove_lines_preserve_text(bgr, lines_mask)
    bgr = _photoscape_settings(bgr)
    return _bold_and_sharp(bgr)


def _line_all_images_strong(img: np.ndarray) -> np.ndarray:
    bgr = _line_photoscape_local(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    soft = levels_like_photoshop(gray, 48, 244)
    soft = cv2.GaussianBlur(soft, (3, 3), 0)
    return cv2.adaptiveThreshold(
        soft,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10,
    )


def _make_line_processor(idx: int):
    def _processor(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
        if idx == 1:
            return _line_soft_ocr_page(img, strength=2)
        if idx == 2:
            return _line_antialias_levels(img)
        if idx == 3:
            return _line_photoscape_local(img)
        if idx == 4:
            return _line_all_images_strong(img)
        if idx == 5:
            return proc_red_inpaint_shadow(img, filepath)
        if idx == 6:
            return _line_context_processor(img)
        if idx == 7:
            return proc_red_lines_only(img, filepath)
        if idx == 8:
            return proc_shadow_only(img, filepath)
        return proc_shadow_red_auto(img, filepath)

    return _processor


def _register_line_filters() -> None:
    frozen = getattr(sys, "frozen", False)
    for idx, script_name in enumerate(LINE_SCRIPT_FILES, 1):
        script_path = LINE_SCRIPTS_DIR / script_name
        # These filters run the local implementations above.
        if not frozen and not script_path.is_file():
            continue
        fid = f"linie_model_{idx:02d}"
        PHOTOSCAPE_FILTER_IDS.append(fid)
        FILTERS[fid] = {
            "label": f"Linie {idx}",
            "desc": (
                f"Template Linie: {script_path.stem}\n"
                f"Fisier: {script_path.name}\n"
                "Varianta locala pentru preview/salvare in aplicatie."
            ),
            "fn": _make_line_processor(idx),
            "make_pdf": True,
            "jpeg_quality": 90,
            "group": "Linii",
            "is_photoscape": True,
            "source_path": str(script_path) if not frozen else "",
            "source_name": script_path.stem,
        }


NATIVE_RL_VARIANTS = (
    ("native_rl_light", "Native 1", "light", "V11 Native: deconvolutie usoara, pentru litere fragile."),
    ("native_rl_medium", "Native 2", "medium", "V11 Native: deconvolutie echilibrata pentru text palid."),
    ("native_rl_strong", "Native 3", "strong", "V11 Native: deconvolutie puternica pentru formule neclare."),
)


def _make_native_rl_processor(variant: str):
    def _processor(img: np.ndarray, filepath: Optional[Path] = None) -> np.ndarray:
        return proc_nou_v11_native(img, variant)

    return _processor


def _register_native_rl_filters() -> None:
    """Le adauga dupa Linie 9 in fereastra Template-uri suplimentare."""
    script_path = ORIGINAL_SCRIPTS_DIR / "Nou V11.py"
    for filter_id, label, variant, description in NATIVE_RL_VARIANTS:
        PHOTOSCAPE_FILTER_IDS.append(filter_id)
        FILTERS[filter_id] = {
            "label": label,
            "desc": description,
            "fn": _make_native_rl_processor(variant),
            "make_pdf": False,
            "jpeg_quality": 95,
            "group": "Native RL",
            "is_photoscape": True,
            "source_path": str(script_path),
            "source_name": f"Nou V11 Native {variant}",
        }


_register_photoscape_filters()
_register_line_filters()
_register_native_rl_filters()
