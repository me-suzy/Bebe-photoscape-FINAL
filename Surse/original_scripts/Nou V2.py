"""Script standalone "Nou V2" - pentru scanari cu val/shadow puternic + ghost text.

Pipeline:
  1. Detectie zona val (varianta locala * intunecime medie)
  2. Multi-sigma background normalization (sigma 20/50/100 -> max)
  3. Sauvola adaptive threshold (window=31, k=0.15, R=128)
  4. In zona val -> threshold ULTRA strict (gri < 60)
  5. Open 3x3 + filtrare componente (min_area=20)
  6. Erode 2x2 - Minimum filter Photoshop (text mai gros)
  7. Render pe alb cu margini fine

Mai eficient decat Umbra/Linii inpaint pe imagini foarte degradate.
"""
import cv2
import numpy as np
from pathlib import Path

INPUT_DIR = Path(r"g:\Colectia EMINESCIANA")
OUTPUT_DIR = Path(r"g:\Colectia EMINESCIANA\Output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

JPEG_QUALITY = 80


def to_gray(img):
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def multi_sigma_normalize(gray, sigmas=(20, 50, 100)):
    """Multiple background normalizari -> ia max (cel mai 'albit' rezultat)."""
    norms = []
    for s in sigmas:
        bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=s, sigmaY=s)
        norms.append(cv2.divide(gray, bg, scale=255))
    return np.max(np.stack(norms, axis=0), axis=0)


def detect_garbage_region(gray, win=64):
    """Detecteaza zona de val/shadow folosind varianta locala * intunecime medie."""
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (win, win))
    sq = cv2.boxFilter(g * g, -1, (win, win))
    var = np.maximum(sq - mean * mean, 0)
    std = np.sqrt(var)
    darkness = np.clip(220 - mean, 0, 255)
    score = std * darkness
    s_norm = cv2.normalize(score, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(s_norm, 100, 255, cv2.THRESH_BINARY)
    n, lbls, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    final = np.zeros_like(mask)
    h, w = mask.shape
    min_area = int(h * w * 0.02)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            final[lbls == i] = 255
    return cv2.dilate(
        final, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1,
    )


def sauvola_threshold(gray, window=31, k=0.15, R=128):
    """Sauvola: T = m * (1 + k*(s/R - 1))."""
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (window, window))
    sq = cv2.boxFilter(g * g, -1, (window, window))
    var = np.maximum(sq - mean * mean, 0)
    std = np.sqrt(var)
    threshold = mean * (1 + k * (std / R - 1))
    return ((g < threshold).astype(np.uint8) * 255)


def filter_text_components(binary, min_area=20):
    """Pastreaza doar componente care arata ca litere/cuvinte."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros(num, dtype=np.uint8)
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        aspect = w / max(1, h)
        if (min_area <= area <= 12000 and 0.04 <= aspect <= 30
                and 2 <= w <= 700 and 2 <= h <= 130):
            keep[i] = 1
    return keep[labels].astype(np.uint8) * 255


def proc_nou_v2(img):
    """Returneaza grayscale: text negru pe fundal alb, val/ghost atenuat."""
    gray = to_gray(img)

    # 1. Detect val/garbage region
    garbage = detect_garbage_region(gray)

    # 2. Multi-sigma normalize
    norm = multi_sigma_normalize(gray, sigmas=(20, 50, 100))
    norm = cv2.medianBlur(norm, 5)

    # 3. Sauvola adaptive threshold
    binary = sauvola_threshold(norm, window=31, k=0.15, R=128)

    # 4. In garbage zone: threshold ULTRA strict (doar pixeli foarte dark)
    if np.any(garbage > 0):
        ultra_dark = (gray < 60).astype(np.uint8) * 255
        binary[garbage > 0] = ultra_dark[garbage > 0]

    # 5. Open 3x3 + filtrare componente (min_area=20)
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1,
    )
    text = filter_text_components(binary, min_area=20)

    # 6. Erode 2x2 = ingroasare text (Minimum filter Photoshop)
    text = cv2.dilate(
        text, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)), iterations=1,
    )

    # 7. Render pe alb cu margini fine
    edge_alpha = cv2.GaussianBlur(text, (3, 3), 0.4).astype(np.float32) / 255
    return np.clip(255 * (1 - edge_alpha), 0, 255).astype(np.uint8)


def main():
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    files = sorted(
        f for f in INPUT_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in extensions
    )
    if not files:
        print(f"Nu am gasit imagini in {INPUT_DIR}")
        return
    print(f"Procesez {len(files)} imagini din {INPUT_DIR}")

    for i, p in enumerate(files, 1):
        print(f"  [{i}/{len(files)}] {p.name}")
        data = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"    SKIP - nu pot citi")
            continue
        out = proc_nou_v2(img)
        out_path = OUTPUT_DIR / (p.stem + ".jpg")
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            buf.tofile(str(out_path))

    print(f"Gata! Iesire: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
