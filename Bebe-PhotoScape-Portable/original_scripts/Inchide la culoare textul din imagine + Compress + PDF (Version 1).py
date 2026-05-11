import cv2
import numpy as np
from tqdm import tqdm
from pathlib import Path
from PIL import Image
import img2pdf
import io

input_dir = Path(r"g:\Colectia EMINESCIANA")
output_dir = Path(r"g:\Colectia EMINESCIANA\Output")
compress_dir = output_dir / "Compress"
output_dir.mkdir(parents=True, exist_ok=True)
compress_dir.mkdir(parents=True, exist_ok=True)

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
files = [f for f in input_dir.iterdir() if f.is_file() and f.suffix.lower() in extensions]

if not files:
    print("Nu am găsit imagini în folder.")
    raise SystemExit

print(f"Găsite {len(files)} imagini.\n")

MAX_PIXELS = 80_000_000
YELLOW_BG = (210, 245, 255)  # BGR: galben deschis

for idx, filepath in enumerate(files, 1):
    print(f"[{idx}/{len(files)}] {filepath.name}")

    img = cv2.imread(str(filepath), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"  ⚠ Nu pot citi, skip.\n")
        continue

    steps = ["Upscale+blur", "Threshold", "Morfologie", "Filtrare", "Salvare", "Compress"]
    pbar = tqdm(steps, desc="  ", unit="pas", ncols=60, leave=False)

    # 1
    pbar.set_description("  Upscale+blur")
    h, w = img.shape
    pixels = h * w

    if pixels * 9 <= MAX_PIXELS:
        scale = 3
    elif pixels * 4 <= MAX_PIXELS:
        scale = 2
    else:
        scale = 1

    if scale > 1:
        big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    else:
        big = img.copy()

    big = cv2.GaussianBlur(big, (3, 3), 0)
    pbar.update(1)

    # 2
    pbar.set_description("  Threshold")
    mask = cv2.adaptiveThreshold(
        big, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        35, 10
    )
    pbar.update(1)

    # 3
    pbar.set_description("  Morfologie")
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    mask = cv2.dilate(mask, kernel_dilate, iterations=1)
    pbar.update(1)

    # 4
    pbar.set_description("  Filtrare")
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = np.zeros(num_labels, dtype=np.uint8)
    keep[1:] = (areas[1:] >= 40).astype(np.uint8)
    clean = keep[labels] * 255
    pbar.update(1)

    # 5 — fundal galben deschis + text negru
    pbar.set_description("  Salvare")
    result_big = np.full((*big.shape, 3), YELLOW_BG, dtype=np.uint8)
    result_big[clean > 0] = (0, 0, 0)
    result = cv2.resize(result_big, (w, h), interpolation=cv2.INTER_AREA)

    out_path = output_dir / (filepath.stem + ".png")
    cv2.imwrite(str(out_path), result)
    pbar.update(1)

    # 6 — compress (JPEG 85%)
    pbar.set_description("  Compress")
    comp_path = compress_dir / (filepath.stem + ".jpg")
    cv2.imwrite(str(comp_path), result, [cv2.IMWRITE_JPEG_QUALITY, 85])
    pbar.update(1)

    pbar.close()
    print(f"  ✓ {out_path.name} (scale={scale})\n")

    del big, mask, labels, clean, result_big, result

# === PDF din toate imaginile comprimate ===
print("\nCreare PDF...")
comp_files = sorted(compress_dir.glob("*.jpg"))

if comp_files:
    pdf_path = output_dir / "Colectia_EMINESCIANA.pdf"

    pdf_images = []
    for f in tqdm(comp_files, desc="Adaug în PDF", ncols=60):
        img_pil = Image.open(f)
        if img_pil.mode != "RGB":
            img_pil = img_pil.convert("RGB")
        buf = io.BytesIO()
        img_pil.save(buf, format="JPEG", quality=85)
        pdf_images.append(buf.getvalue())

    with open(pdf_path, "wb") as f:
        f.write(img2pdf.convert(pdf_images))

    print(f"\n✓ PDF salvat: {pdf_path}")
    print(f"  {len(comp_files)} pagini")
else:
    print("Nu am găsit imagini comprimate.")

print("\nGata!")