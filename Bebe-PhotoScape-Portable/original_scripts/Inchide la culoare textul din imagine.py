from pathlib import Path
import re

import cv2
import numpy as np
from tqdm import tqdm


input_dir = Path(r"g:\Colectia EMINESCIANA")
output_dir = Path(r"g:\Colectia EMINESCIANA\Output")
output_dir.mkdir(parents=True, exist_ok=True)

# Pune aici o cale daca vrei sa testezi o singura imagine.
# Exemplu:
# PROCESS_ONE_IMAGE = Path(r"g:\Colectia EMINESCIANA\Stefanescu, N - Adevarul si stiintele secrete_Page_001.jpg")
PROCESS_ONE_IMAGE = None

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# Model normal: varianta 08 aleasa anterior pentru pagini de carte.
TEXT_LIMIT = 216
TEXT_INK_MAX_GRAY = 0
BACKGROUND_SIGMA = 13.5
MIN_COMPONENT_AREA = 16
LETTER_CLOSE_SIZE = 3
LETTER_DILATE_ITERATIONS = 1
EDGE_BLUR_SIGMA = 0.55

CLEAN_TEXT_THRESHOLD = 246
STROKE_CLOSE_KERNEL = 2
MAX_INTERNAL_HOLE_AREA = 28
MAX_INTERNAL_HOLE_WIDTH = 8
MAX_INTERNAL_HOLE_HEIGHT = 8

LEVELS_BLACK_POINT = 145
LEVELS_WHITE_POINT = 235
LEVELS_BLUR_SIGMA = 0.75
LEVELS_THRESHOLD = 216


# Fallback pentru coperti / pagini foarte zgomotoase, unde filtrul de randuri
# poate elimina gresit textul mare si chenarele.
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


def normalize_paper(gray: np.ndarray, sigma: float = BACKGROUND_SIGMA) -> np.ndarray:
    background = cv2.GaussianBlur(
        gray,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
    )
    normalized = cv2.divide(gray, background, scale=255)
    return cv2.medianBlur(normalized, 3)


def keep_probable_text_regions(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape

    line_mask = cv2.dilate(
        mask,
        cv2.getStructuringElement(cv2.MORPH_RECT, (35, 5)),
        iterations=1,
    )
    line_mask = cv2.morphologyEx(
        line_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)),
        iterations=1,
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        line_mask,
        connectivity=8,
    )

    keep = np.zeros(num_labels, dtype=np.uint8)
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]

        text_line = w >= 55 and 5 <= h <= 130 and area >= 80
        rotated_scanner_text = h >= 80 and w <= 160 and area >= 120 and x > width * 0.75
        page_number = (
            x > width * 0.68
            and y > height * 0.75
            and 15 <= w <= 90
            and 10 <= h <= 70
            and area >= 80
        )

        top_border_noise = y < 100 and w > width * 0.35
        bottom_shadow = h > 160 and w > width * 0.25 and y > height * 0.75

        if (text_line or rotated_scanner_text or page_number) and not top_border_noise and not bottom_shadow:
            keep[label] = 1

    return keep[labels].astype(np.uint8) * 255


def remove_small_components(mask: np.ndarray, min_area: int = MIN_COMPONENT_AREA) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(num_labels, dtype=np.uint8)

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        likely_mark = area >= min_area or (
            area >= 7 and ((w >= 2 and h >= 4) or (w >= 4 and h >= 2))
        )
        if likely_mark:
            keep[label] = 1

    return keep[labels].astype(np.uint8) * 255


def keep_supported_layout(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    support = np.zeros_like(mask)

    line_mask = cv2.dilate(
        mask,
        cv2.getStructuringElement(cv2.MORPH_RECT, (35, 5)),
        iterations=1,
    )
    line_mask = cv2.morphologyEx(
        line_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)),
        iterations=1,
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        line_mask,
        connectivity=8,
    )

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        ink_area = cv2.countNonZero(mask[y : y + h, x : x + w])
        density = ink_area / max(1, w * h)

        horizontal_text = (
            w >= 250
            and 15 <= h <= 140
            and area >= 900
            and density >= 0.055
        )
        rotated_scanner_text = (
            h >= 80
            and w <= 170
            and area >= 120
            and density >= 0.08
            and x > width * 0.75
        )
        page_number = (
            x > width * 0.68
            and y > height * 0.75
            and 15 <= w <= 120
            and 10 <= h <= 90
            and area >= 80
            and density >= 0.08
        )

        top_border_noise = y < 110 and w > width * 0.25
        bottom_margin_noise = y > height * 0.90 and not page_number

        keep_region = (
            horizontal_text or rotated_scanner_text or page_number
        ) and not top_border_noise and not bottom_margin_noise

        if keep_region:
            pad_x = 10
            pad_y = 8
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(width, x + w + pad_x)
            y2 = min(height, y + h + pad_y)
            support[y1:y2, x1:x2] = 255

    return cv2.bitwise_and(mask, support)


def close_letter_gaps(mask: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (LETTER_CLOSE_SIZE, LETTER_CLOSE_SIZE),
    )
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
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (STROKE_CLOSE_KERNEL, STROKE_CLOSE_KERNEL),
    )
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)


def fill_small_internal_white_holes(mask: np.ndarray) -> np.ndarray:
    filled = mask.copy()
    background = cv2.bitwise_not(mask)
    height, width = background.shape

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        background,
        connectivity=8,
    )

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]

        touches_border = x == 0 or y == 0 or x + w >= width or y + h >= height
        small_internal_hole = (
            not touches_border
            and area <= MAX_INTERNAL_HOLE_AREA
            and w <= MAX_INTERNAL_HOLE_WIDTH
            and h <= MAX_INTERNAL_HOLE_HEIGHT
        )

        if small_internal_hole:
            filled[labels == label] = 255

    return filled


def levels_blur_threshold_on_clean_page(clean_page: np.ndarray) -> np.ndarray:
    leveled = levels_like_photoshop(clean_page, LEVELS_BLACK_POINT, LEVELS_WHITE_POINT)
    blurred = cv2.GaussianBlur(
        leveled,
        (0, 0),
        sigmaX=LEVELS_BLUR_SIGMA,
        sigmaY=LEVELS_BLUR_SIGMA,
    )
    _, binary = cv2.threshold(blurred, LEVELS_THRESHOLD, 255, cv2.THRESH_BINARY)
    return cv2.bitwise_not(binary)


def process_regular_page(gray: np.ndarray) -> np.ndarray:
    normalized = normalize_paper(gray)

    text_mask = (normalized < TEXT_LIMIT).astype(np.uint8) * 255
    text_regions = keep_probable_text_regions(text_mask)
    text_mask = cv2.bitwise_and(text_mask, text_regions)
    text_mask = remove_small_components(text_mask)
    text_mask = close_letter_gaps(text_mask)
    text_mask = keep_supported_layout(text_mask)

    clean_page = render_mask_on_white(text_mask, EDGE_BLUR_SIGMA)
    final_mask = levels_blur_threshold_on_clean_page(clean_page)
    final_mask = close_tiny_stroke_breaks(final_mask)
    final_mask = fill_small_internal_white_holes(final_mask)
    final_mask = keep_supported_layout(final_mask)
    return render_mask_on_white(final_mask, 0.45)


def remove_tiny_fallback_components(mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(num_labels, dtype=np.uint8)

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        long_mark = area >= FALLBACK_MIN_COMPONENT_AREA or (
            area >= max(3, FALLBACK_MIN_COMPONENT_AREA // 3) and (w >= 10 or h >= 10)
        )
        if long_mark:
            keep[label] = 1

    return keep[labels].astype(np.uint8) * 255


def keep_cover_text_components(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    keep_components = np.zeros(num_labels, dtype=np.uint8)
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        aspect = w / max(1, h)

        tiny_noise = area < FALLBACK_STRICT_COMPONENT_AREA
        short_scratch = h <= 5 and aspect > 12 and w < 180

        if not tiny_noise and not short_scratch:
            keep_components[label] = 1

    component_mask = keep_components[labels].astype(np.uint8) * 255

    line_mask = cv2.dilate(
        component_mask,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (FALLBACK_LINE_DILATE_WIDTH, FALLBACK_LINE_DILATE_HEIGHT),
        ),
        iterations=1,
    )

    num_lines, line_labels, line_stats, _ = cv2.connectedComponentsWithStats(
        line_mask,
        connectivity=8,
    )

    major_line_tops = []
    for label in range(1, num_lines):
        x, y, w, h, area = line_stats[label]
        ink = cv2.countNonZero(component_mask[y : y + h, x : x + w])
        density = ink / max(1, w * h)

        major_line = (
            w >= FALLBACK_MAJOR_LINE_MIN_WIDTH
            and ink >= FALLBACK_MAJOR_LINE_MIN_INK
            and 35 <= h <= 900
            and density >= FALLBACK_MAJOR_LINE_MIN_DENSITY
        )
        if major_line:
            major_line_tops.append(y)

    first_major_top = min(major_line_tops) if major_line_tops else 0
    support = np.zeros_like(mask)

    for label in range(1, num_lines):
        x, y, w, h, area = line_stats[label]
        ink = cv2.countNonZero(component_mask[y : y + h, x : x + w])
        density = ink / max(1, w * h)
        center_x = x + w / 2

        major_line = (
            w >= FALLBACK_MAJOR_LINE_MIN_WIDTH
            and ink >= FALLBACK_MAJOR_LINE_MIN_INK
            and 35 <= h <= 900
            and density >= FALLBACK_MAJOR_LINE_MIN_DENSITY
        )
        centered_small_line = (
            y >= first_major_top - 70
            and 100 <= w <= 450
            and ink >= FALLBACK_SMALL_LINE_MIN_INK
            and density >= FALLBACK_SMALL_LINE_MIN_DENSITY
            and width * 0.25 <= center_x <= width * 0.75
        )
        footer_line = (
            y > height * 0.75
            and w >= FALLBACK_MAJOR_LINE_MIN_WIDTH
            and ink >= 3000
            and density >= FALLBACK_MAJOR_LINE_MIN_DENSITY
        )

        if major_line or centered_small_line or footer_line:
            pad = 12
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(width, x + w + pad)
            y2 = min(height, y + h + pad)
            support[y1:y2, x1:x2] = 255

    return cv2.bitwise_and(component_mask, support)


def remove_noisy_text_components(mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(num_labels, dtype=np.uint8)

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        aspect = w / max(1, h)

        tiny_dot = area <= 4 and w <= 4 and h <= 4
        horizontal_scratch = (
            (h <= 4 and w >= 3)
            or (h <= 6 and aspect >= 3)
            or (area <= 7 and h <= 3)
        )
        likely_letter_piece = area >= 5 and not tiny_dot and not horizontal_scratch
        likely_tall_piece = h >= 6 and area >= 4 and aspect <= 3.5 and not tiny_dot

        if likely_letter_piece or likely_tall_piece:
            keep[label] = 1

    return keep[labels].astype(np.uint8) * 255


def process_noisy_text_page(gray: np.ndarray) -> np.ndarray:
    normalized = normalize_paper(gray, NOISY_TEXT_BACKGROUND_SIGMA)
    candidate = cv2.adaptiveThreshold(
        normalized,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        NOISY_TEXT_ADAPTIVE_BLOCK,
        NOISY_TEXT_ADAPTIVE_C,
    )
    candidate = cv2.morphologyEx(
        candidate,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)),
        iterations=1,
    )

    vertical_core = cv2.morphologyEx(
        candidate,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (1, NOISY_TEXT_VERTICAL_KERNEL),
        ),
        iterations=1,
    )
    support = cv2.dilate(
        vertical_core,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5)),
        iterations=1,
    )
    text_mask = cv2.bitwise_and(candidate, support)

    row_counts = np.count_nonzero(text_mask, axis=1).astype(np.float32)
    smoothed_rows = cv2.GaussianBlur(
        row_counts.reshape(-1, 1),
        (1, 0),
        sigmaX=0,
        sigmaY=3,
    ).ravel()
    row_threshold = np.percentile(smoothed_rows, NOISY_TEXT_ROW_PERCENTILE)
    row_support = (smoothed_rows > row_threshold).astype(np.uint8) * 255
    row_support = cv2.dilate(
        row_support.reshape(-1, 1),
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)),
        iterations=1,
    ).ravel()
    row_support = np.repeat(row_support[:, None], text_mask.shape[1], axis=1).astype(
        np.uint8
    )
    text_mask = cv2.bitwise_and(text_mask, row_support)

    text_mask = remove_noisy_text_components(text_mask)
    text_mask = cv2.morphologyEx(
        text_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)),
        iterations=1,
    )
    text_mask = fill_small_internal_white_holes(text_mask)
    return render_mask_on_white(text_mask, 0.35)


def process_noisy_or_cover_page(gray: np.ndarray) -> np.ndarray:
    normalized = normalize_paper(gray, FALLBACK_BACKGROUND_SIGMA)
    mask = cv2.adaptiveThreshold(
        normalized,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        FALLBACK_ADAPTIVE_BLOCK,
        FALLBACK_ADAPTIVE_C,
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)),
        iterations=1,
    )
    mask = keep_cover_text_components(mask)
    mask = remove_tiny_fallback_components(mask)
    mask = fill_small_internal_white_holes(mask)
    return render_mask_on_white(mask, 0.25)


def page_number_from_path(filepath: Path | None) -> int | None:
    if filepath is None:
        return None

    match = re.search(r"Page_(\d+)", Path(filepath).stem, flags=re.IGNORECASE)
    if not match:
        return None

    return int(match.group(1))


def process_image(gray: np.ndarray, filepath: Path | None = None) -> tuple[np.ndarray, str]:
    regular = process_regular_page(gray)
    result_ink_ratio = float(np.mean(regular < 250))
    raw_dark_ratio = float(np.mean(gray < 220))
    page_number = page_number_from_path(filepath)

    weak_regular_result = (
        result_ink_ratio < NOISY_TEXT_MAX_REGULAR_INK_RATIO
        and raw_dark_ratio > NOISY_TEXT_MIN_RAW_DARK_RATIO
    )

    if weak_regular_result:
        if page_number is not None and page_number <= 2:
            return process_noisy_or_cover_page(gray), "fallback coperta/zgomot"

        return process_noisy_text_page(gray), "fallback text zgomotos"

    if result_ink_ratio < FALLBACK_MIN_RESULT_INK_RATIO and raw_dark_ratio > FALLBACK_MIN_RAW_DARK_RATIO:
        return process_noisy_text_page(gray), "fallback text zgomotos"

    return regular, "normal 08"


def collect_files() -> list[Path]:
    if PROCESS_ONE_IMAGE is not None:
        return [Path(PROCESS_ONE_IMAGE)]
    return [
        f
        for f in input_dir.iterdir()
        if f.is_file() and f.suffix.lower() in extensions
    ]


def main() -> None:
    files = collect_files()

    if not files:
        print("Nu am gasit imagini in folder.")
        raise SystemExit

    print(f"Gasite {len(files)} imagini.\n")

    for idx, filepath in enumerate(files, 1):
        print(f"[{idx}/{len(files)}] {filepath.name}")

        img = cv2.imread(str(filepath), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print("  Nu pot citi imaginea, skip.\n")
            continue

        steps = ["Procesare", "Salvare"]
        pbar = tqdm(steps, desc="  ", unit="pas", ncols=60, leave=False)

        pbar.set_description("  Procesare")
        result, mode = process_image(img, filepath)
        pbar.update(1)

        pbar.set_description("  Salvare")
        out_path = output_dir / (filepath.stem + ".png")
        cv2.imwrite(str(out_path), result)
        pbar.update(1)

        pbar.close()
        print(f"  OK: {out_path.name} ({mode})\n")

        del img, result

    print(f"Gata! {len(files)} imagini procesate -> {output_dir}")


if __name__ == "__main__":
    main()
