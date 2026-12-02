"""PhotoScape experimental template: Model 41 - Deep Black No Shadow.

Template nou creat pentru Bebe Text Filter. Foloseste proc_photoscape(img)
si este incarcat automat in butonul More al aplicatiei.
"""
import cv2
import numpy as np

cv2.setUseOptimized(True)
try:
    cv2.setNumThreads(max(1, min(4, cv2.getNumberOfCPUs())))
except Exception:
    pass

MODEL_NAME = "Model 41 - Deep Black No Shadow"
MAX_DIM = 1280
STYLE = {'paper_bgr': (255, 255, 255), 'ink_bgr': (0, 0, 0), 'bg_sigma': 24, 'bg_strength': 0.9, 'divide_strength': 0.48, 'bp': 126, 'wp': 248, 'gamma': 0.5, 'block': 51, 'c': 8, 'min_area': 6, 'dilate': 1, 'erode': 0, 'mask_blur': 0.38, 'mask_strength': 0.95, 'binary': 0, 'sharpen': 0.18, 'preserve_shadow': 0.0}


def _clip8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def _to_gray(img):
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _resize_work(img):
    h, w = img.shape[:2]
    scale = min(1.0, float(MAX_DIM) / float(max(h, w)))
    if scale >= 1.0:
        return img
    return cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def _remove_small(mask, min_area):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, dtype=np.uint8)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= min_area or (area >= 3 and ((w >= 2 and h >= 4) or (w >= 4 and h >= 2))):
            keep[i] = 1
    return keep[labels].astype(np.uint8) * 255


def _fast_blur(gray, sigma):
    h, w = gray.shape[:2]
    if max(h, w) > 900 and sigma >= 12:
        scale = 0.35
        small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        blur = cv2.GaussianBlur(small, (0, 0), sigmaX=max(1, sigma * scale), sigmaY=max(1, sigma * scale))
        return cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)


def _levels(gray, bp, wp, gamma):
    f = gray.astype(np.float32)
    norm = np.clip((f - bp) / max(1.0, wp - bp), 0, 1)
    return np.power(norm, 1.0 / gamma) * 255.0


def _paper_normalize(gray):
    gray = cv2.medianBlur(gray, 3).astype(np.float32)
    bg = _fast_blur(gray, STYLE["bg_sigma"])
    flat = gray + (float(np.mean(bg)) - bg) * STYLE["bg_strength"]
    div = cv2.divide(gray, np.maximum(bg, 1), scale=255).astype(np.float32)
    return flat * (1.0 - STYLE["divide_strength"]) + div * STYLE["divide_strength"]


def _text_mask(gray_u8):
    block = int(STYLE["block"])
    if block % 2 == 0:
        block += 1
    mask = cv2.adaptiveThreshold(
        gray_u8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block, int(STYLE["c"])
    )
    mask = _remove_small(mask, int(STYLE["min_area"]))
    if STYLE["dilate"]:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        mask = cv2.dilate(mask, kernel, iterations=int(STYLE["dilate"]))
    if STYLE["erode"]:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        mask = cv2.erode(mask, kernel, iterations=int(STYLE["erode"]))
    return mask


def _apply_sharp(gray):
    amount = float(STYLE["sharpen"])
    if amount <= 0:
        return gray
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0, sigmaY=1.0)
    return gray + (gray - blur) * amount


def _render(gray):
    gray = _paper_normalize(gray)
    gray = _levels(gray, STYLE["bp"], STYLE["wp"], STYLE["gamma"])
    gray = _apply_sharp(gray)
    gray_u8 = _clip8(gray)
    mask = _text_mask(gray_u8)
    soft = cv2.GaussianBlur(
        mask, (0, 0), sigmaX=STYLE["mask_blur"], sigmaY=STYLE["mask_blur"]
    ).astype(np.float32) / 255.0

    if STYLE["binary"]:
        tone = 255.0 * (1.0 - soft) + 0.0 * soft
    else:
        text_black = float(np.mean(STYLE["ink_bgr"]))
        reinforced = np.minimum(gray, text_black + (gray - text_black) * (1.0 - soft * STYLE["mask_strength"]))
        tone = reinforced

    if STYLE["preserve_shadow"] > 0:
        shadow = _fast_blur(gray_u8.astype(np.float32), 28)
        shadow = (shadow - float(np.mean(shadow))) * STYLE["preserve_shadow"]
        tone = tone + shadow

    tone = np.clip(tone, 0, 255).astype(np.float32) / 255.0
    paper = np.array(STYLE["paper_bgr"], dtype=np.float32).reshape(1, 1, 3)
    ink = np.array(STYLE["ink_bgr"], dtype=np.float32).reshape(1, 1, 3)
    out = ink * (1.0 - tone[:, :, None]) + paper * tone[:, :, None]
    return _clip8(out)


def proc_photoscape(img):
    gray = _resize_work(_to_gray(img))
    return _render(gray)
