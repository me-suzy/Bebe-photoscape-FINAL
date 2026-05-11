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
# - PRINT_LIKE_OUTPUT face textul negru uniform pe fundal galben deschis.
# - TEXT_DARKEN_STRENGTH conteaza doar daca PRINT_LIKE_OUTPUT este False.
PRINT_LIKE_OUTPUT = True
TEXT_LIMIT = 216
TEXT_DARKEN_STRENGTH = 2.10
TEXT_INK_MAX_GRAY = 0
BACKGROUND_BGR = np.array([150, 255, 255], dtype=np.float32)  # galben deschis
BACKGROUND_SIGMA = 13.5
MIN_COMPONENT_AREA = 16
LETTER_CLOSE_SIZE = 3
LETTER_DILATE_ITERATIONS = 1
EDGE_BLUR_SIGMA = 0.55
JPEG_QUALITY = 92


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


def render_text_on_yellow(gray: np.ndarray) -> np.ndarray:
    normalized = normalize_paper(gray)

    text_mask = (normalized < TEXT_LIMIT).astype(np.uint8) * 255
    text_regions = keep_probable_text_regions(text_mask)
    text_mask = cv2.bitwise_and(text_mask, text_regions)
    text_mask = remove_small_components(text_mask)
    text_mask = close_letter_gaps(text_mask)

    if PRINT_LIKE_OUTPUT:
        edge_alpha = cv2.GaussianBlur(text_mask, (3, 3), EDGE_BLUR_SIGMA).astype(np.float32) / 255
        edge_alpha = edge_alpha[:, :, None]
        result = BACKGROUND_BGR * (1 - edge_alpha) + TEXT_INK_MAX_GRAY * edge_alpha
        return np.clip(result, 0, 255).astype(np.uint8)

    darkness = (255 - normalized).astype(np.float32)
    darkness = np.clip((darkness - 7) * TEXT_DARKEN_STRENGTH, 0, 245)

    result_gray = 255 - darkness
    result_gray = np.minimum(result_gray, TEXT_INK_MAX_GRAY)
    result = np.full((*gray.shape, 3), BACKGROUND_BGR, dtype=np.float32)
    text_pixels = text_mask > 0
    result[text_pixels] = np.repeat(result_gray[text_pixels, None], 3, axis=1)
    return np.clip(result, 0, 255).astype(np.uint8)


for idx, filepath in enumerate(files, 1):
    print(f"[{idx}/{len(files)}] {filepath.name}")

    img = cv2.imread(str(filepath), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("  Nu pot citi imaginea, skip.\n")
        continue

    steps = ["Curatare fundal", "Text mai inchis", "Salvare", "Compress"]
    pbar = tqdm(steps, desc="  ", unit="pas", ncols=60, leave=False)

    pbar.set_description("  Curatare fundal")
    result = render_text_on_yellow(img)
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
