import io
from pathlib import Path

import cv2
import img2pdf
import numpy as np
from PIL import Image
from tqdm import tqdm


input_dir = Path(r"g:\Colectia EMINESCIANA")
output_dir = Path(r"g:\Colectia EMINESCIANA\Output")
compress_dir = output_dir / "Compress"
output_dir.mkdir(parents=True, exist_ok=True)
compress_dir.mkdir(parents=True, exist_ok=True)

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
files = [f for f in input_dir.iterdir() if f.is_file() and f.suffix.lower() in extensions]

if not files:
    print("Nu am gasit imagini in folder.")
    raise SystemExit

print(f"Gasite {len(files)} imagini.\n")

# Ajustari utile:
# - TEXT_LIMIT mai mic: mai putine pete, text putin mai subtire.
# - TEXT_LIMIT mai mare: text mai complet, dar poate prinde mai mult zgomot.
# - PRINT_LIKE_OUTPUT face textul negru uniform pe fundal alb, mai aproape de text digital.
# - TEXT_DARKEN_STRENGTH conteaza doar daca PRINT_LIKE_OUTPUT este False.
# Modelul curent este cel ales din TEST:
# 08_RECOMANDAT_06_fundal_curat_litere_umplute.png
PRINT_LIKE_OUTPUT = True
TEXT_LIMIT = 216
TEXT_DARKEN_STRENGTH = 2.10
TEXT_INK_MAX_GRAY = 0
BACKGROUND_SIGMA = 13.5
MIN_COMPONENT_AREA = 16
LETTER_CLOSE_SIZE = 3
LETTER_DILATE_ITERATIONS = 1
EDGE_BLUR_SIGMA = 0.55
JPEG_QUALITY = 92

CLEAN_TEXT_THRESHOLD = 246
STROKE_CLOSE_KERNEL = 2
MAX_INTERNAL_HOLE_AREA = 28
MAX_INTERNAL_HOLE_WIDTH = 8
MAX_INTERNAL_HOLE_HEIGHT = 8

LEVELS_BLACK_POINT = 145
LEVELS_WHITE_POINT = 235
LEVELS_BLUR_SIGMA = 0.75
LEVELS_THRESHOLD = 216


def normalize_paper(gray: np.ndarray) -> np.ndarray:
    """Albire de fundal fara sa intareasca petele galbene ale hartiei."""
    background = cv2.GaussianBlur(
        gray,
        (0, 0),
        sigmaX=BACKGROUND_SIGMA,
        sigmaY=BACKGROUND_SIGMA,
    )
    normalized = cv2.divide(gray, background, scale=255)
    return cv2.medianBlur(normalized, 3)


def keep_probable_text_regions(mask: np.ndarray) -> np.ndarray:
    """Pastreaza zone cu comportament de randuri de text si taie murdaria izolata."""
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


def remove_small_components(mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(num_labels, dtype=np.uint8)

    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        likely_mark = area >= MIN_COMPONENT_AREA or (
            area >= 7 and ((w >= 2 and h >= 4) or (w >= 4 and h >= 2))
        )
        if likely_mark:
            keep[label] = 1

    return keep[labels].astype(np.uint8) * 255


def keep_supported_layout(mask: np.ndarray) -> np.ndarray:
    """Pastreaza numai cerneala sustinuta de randuri reale de text."""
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
    """
    Umple doar punctele albe mici din corpul literelor.
    Golurile normale din litere precum a/e/o/d raman neatinse.
    """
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


def darken_text_on_white(gray: np.ndarray) -> np.ndarray:
    normalized = normalize_paper(gray)

    text_mask = (normalized < TEXT_LIMIT).astype(np.uint8) * 255
    text_regions = keep_probable_text_regions(text_mask)
    text_mask = cv2.bitwise_and(text_mask, text_regions)
    text_mask = remove_small_components(text_mask)
    text_mask = close_letter_gaps(text_mask)
    text_mask = keep_supported_layout(text_mask)

    if PRINT_LIKE_OUTPUT:
        clean_page = render_mask_on_white(text_mask, EDGE_BLUR_SIGMA)
        final_mask = levels_blur_threshold_on_clean_page(clean_page)
        final_mask = close_tiny_stroke_breaks(final_mask)
        final_mask = fill_small_internal_white_holes(final_mask)
        final_mask = keep_supported_layout(final_mask)
        return render_mask_on_white(final_mask, 0.45)

    darkness = (255 - normalized).astype(np.float32)
    darkness = np.clip((darkness - 7) * TEXT_DARKEN_STRENGTH, 0, 245)

    result = 255 - darkness
    result = np.minimum(result, TEXT_INK_MAX_GRAY)
    result[text_mask == 0] = 255
    return result.astype(np.uint8)


for idx, filepath in enumerate(files, 1):
    print(f"[{idx}/{len(files)}] {filepath.name}")

    img = cv2.imread(str(filepath), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("  Nu pot citi imaginea, skip.\n")
        continue

    steps = ["Curatare fundal", "Text mai inchis", "Salvare", "Compress"]
    pbar = tqdm(steps, desc="  ", unit="pas", ncols=60, leave=False)

    pbar.set_description("  Curatare fundal")
    result = darken_text_on_white(img)
    pbar.update(2)

    pbar.set_description("  Salvare")
    out_path = output_dir / (filepath.stem + ".png")
    cv2.imwrite(str(out_path), result)
    pbar.update(1)

    pbar.set_description("  Compress")
    comp_path = compress_dir / (filepath.stem + ".jpg")
    cv2.imwrite(str(comp_path), result, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    pbar.update(1)

    pbar.close()
    print(f"  OK: {out_path.name}\n")

    del img, result


print("\nCreare PDF...")
comp_files = sorted(compress_dir.glob("*.jpg"))

if comp_files:
    pdf_path = output_dir / "Colectia_EMINESCIANA.pdf"

    pdf_images = []
    for f in tqdm(comp_files, desc="Adaug in PDF", ncols=60):
        img_pil = Image.open(f)
        if img_pil.mode != "RGB":
            img_pil = img_pil.convert("RGB")

        buf = io.BytesIO()
        img_pil.save(buf, format="JPEG", quality=JPEG_QUALITY)
        pdf_images.append(buf.getvalue())

    with open(pdf_path, "wb") as f:
        f.write(img2pdf.convert(pdf_images))

    print(f"\nOK: PDF salvat: {pdf_path}")
    print(f"  {len(comp_files)} pagini")
else:
    print("Nu am gasit imagini comprimate.")

print("\nGata!")
