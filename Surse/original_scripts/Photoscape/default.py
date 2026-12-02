"""Script standalone generat din presetul PhotoScape: batch - font albastru senin.

SETTINGS este extras direct din fisierul .psxbat cu acelasi nume.
Nu exista strat uniform codexProcessing: parametrii pentru text, umbre si fundal
sunt derivati din valorile originale ale fiecarui preset PhotoScape.
"""
import json
from pathlib import Path

import cv2
import numpy as np

INPUT_DIR = Path(r"g:\Colectia EMINESCIANA")
OUTPUT_DIR = Path(r"g:\Colectia EMINESCIANA\Output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PRESET_NAME = "batch - font albastru senin"
JPEG_QUALITY = 90
SETTINGS = json.loads(r"""{
    "color": {
        "Color": {
            "autoColor": 3,
            "autoContrast": 3,
            "autoLevel": 3,
            "blue": 100,
            "brightness": 0,
            "burn": 100,
            "bw/blackAmount": 0,
            "bw/whiteAmount": -100,
            "clarity": 100,
            "colorFilter": "",
            "contrast": 100,
            "dodge": 100,
            "exposure": 0,
            "gamma": 0,
            "green": 100,
            "hdr": true,
            "hdr/drago": 100,
            "hdr/ldrtonemap": 0,
            "highlight": 0,
            "hue": 0,
            "magiccolor": true,
            "magiccolor/amountBrt": 100,
            "magiccolor/amountDrk": 0,
            "multiply": 100,
            "negative": false,
            "overlay": 100,
            "red": 100,
            "saturation": -100,
            "screen": 100,
            "shadow": 0,
            "skintones": true,
            "temperature": 15000,
            "tint": 100,
            "vibrance": 100,
            "vivid": 100
        },
        "enabled": true
    },
    "crop": {
        "bottom": 0,
        "enabled": true,
        "left": 0,
        "right": 0,
        "top": 0
    },
    "curve": {
        "enabled": true,
        "parameters": {
            "amount": 100.0,
            "curve": {
                "c": [
                    "0,0,219,46,255,255",
                    "0,0,105,153,255,255",
                    "0,0,187,98,255,255",
                    "0,0,236,35,255,255"
                ],
                "n": 4
            }
        }
    },
    "decoration": {
        "enabled": false
    },
    "film": [
        {
            "action": "Film",
            "actionName": "Film > I04",
            "enabled": true,
            "parameters": {
                "mode": "Film",
                "path": ":/res/curves/pro/I-04.acv",
                "strength": 0.5,
                "title": "I04"
            }
        },
        {
            "action": "",
            "actionName": "",
            "enabled": false,
            "parameters": {}
        },
        {
            "action": "",
            "actionName": "",
            "enabled": false,
            "parameters": {}
        },
        {
            "action": "",
            "actionName": "",
            "enabled": false,
            "parameters": {}
        },
        {
            "action": "",
            "actionName": "",
            "enabled": false,
            "parameters": {}
        },
        {
            "action": "",
            "actionName": "",
            "enabled": false,
            "parameters": {}
        }
    ],
    "filter": {
        "Bloom": {
            "amount": 0
        },
        "Blur": {
            "amount": 0
        },
        "DenoiseColor": {
            "amount": 0
        },
        "DenoiseLuminance": {
            "amount": 0
        },
        "FilmGrain": {
            "amount": 6
        },
        "Sharpen": {
            "amount": 0
        },
        "Vignette": {
            "amount": 0
        },
        "enabled": false
    },
    "light": [
        {
            "action": "",
            "actionName": "",
            "enabled": false,
            "parameters": {}
        },
        {
            "action": "",
            "actionName": "",
            "enabled": false,
            "parameters": {}
        },
        {
            "action": "",
            "actionName": "",
            "enabled": false,
            "parameters": {}
        },
        {
            "action": "",
            "actionName": "",
            "enabled": false,
            "parameters": {}
        },
        {
            "action": "",
            "actionName": "",
            "enabled": false,
            "parameters": {}
        },
        {
            "action": "",
            "actionName": "",
            "enabled": false,
            "parameters": {}
        }
    ],
    "object": [],
    "resize": {
        "axis": "original",
        "height": 800,
        "interpolation": "",
        "longer": 640,
        "noenlargement": false,
        "ratio": 100,
        "shorter": 640,
        "size": "1280,1280",
        "width": 1280
    },
    "version": 2
}""")


def _clip8(img):
    return np.clip(img, 0, 255).astype(np.uint8)


def _ensure_bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        bgr = img[:, :, :3].astype(np.float32)
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        white = np.full_like(bgr, 255.0)
        return _clip8(bgr * alpha + white * (1.0 - alpha))
    return img[:, :, :3]


def _color_settings():
    return ((SETTINGS.get("color") or {}).get("Color") or {})


def _film_text():
    names = []
    for item in SETTINGS.get("film") or []:
        if item.get("enabled"):
            params = item.get("parameters") or {}
            names.append(" ".join(str(x or "") for x in [item.get("actionName"), params.get("mode"), params.get("title")]))
    return " ".join(names).lower()


def _preset_text():
    return (PRESET_NAME + " " + _film_text()).lower()


def _apply_crop(img):
    crop = SETTINGS.get("crop") or {}
    if not crop.get("enabled"):
        return img
    h, w = img.shape[:2]
    left = max(0, int(crop.get("left", 0) or 0))
    top = max(0, int(crop.get("top", 0) or 0))
    right = max(0, int(crop.get("right", 0) or 0))
    bottom = max(0, int(crop.get("bottom", 0) or 0))
    return img[top:max(top + 1, h - bottom), left:max(left + 1, w - right)]


def _resize_to_max(img, max_size):
    max_w, max_h = max_size
    h, w = img.shape[:2]
    scale = min(float(max_w) / float(w), float(max_h) / float(h))
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    if new_size == (w, h):
        return img
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(img, new_size, interpolation=interpolation)


def _paper_normalize(gray, sigma, median=3):
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    normalized = cv2.divide(gray, background, scale=255)
    if median and median > 1:
        return cv2.medianBlur(normalized, median)
    return normalized


def _levels(gray, black_point, white_point, gamma):
    f = gray.astype(np.float32)
    norm = np.clip((f - float(black_point)) / max(1.0, float(white_point - black_point)), 0.0, 1.0)
    return _clip8(np.power(norm, 1.0 / float(gamma)) * 255.0)


def _unsharp_gray(gray, amount, sigma):
    if amount <= 0:
        return gray
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return _clip8(cv2.addWeighted(gray, 1.0 + amount, blur, -amount, 0))


def _remove_tiny_components(mask, min_area):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(count, dtype=np.uint8)
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= min_area).astype(np.uint8)
    return (keep[labels] * 255).astype(np.uint8)


def _background_tint_bgr():
    text = _preset_text()
    color = _color_settings()
    temp = float(color.get("temperature", 6500) or 6500)
    tint = float(color.get("tint", 0) or 0)

    if "font albastru senin" in text or " i04" in text:
        return np.array([255, 255, 236], dtype=np.float32)
    if "galben" in text or "primavera" in text or " d00" in text or (temp <= 4000 and tint >= 50):
        return np.array([150, 255, 255], dtype=np.float32)
    if " l05" in text:
        return np.array([190, 248, 255], dtype=np.float32)
    if " b01" in text:
        return np.array([210, 232, 248], dtype=np.float32)
    if "delamere" in text:
        return np.array([210, 235, 225], dtype=np.float32)
    if "cross process" in text:
        return np.array([245, 255, 235], dtype=np.float32)
    if "vintage" in text:
        return np.array([225, 238, 245], dtype=np.float32)
    if temp >= 10000 and tint >= 50:
        return np.array([255, 255, 236], dtype=np.float32)
    return np.array([255, 255, 255], dtype=np.float32)


def _derive_text_profile():
    color = _color_settings()
    text = _preset_text()

    auto = max(
        float(color.get("autoColor", 0) or 0),
        float(color.get("autoContrast", 0) or 0),
        float(color.get("autoLevel", 0) or 0),
    )
    contrast = float(color.get("contrast", 0) or 0)
    clarity = float(color.get("clarity", 0) or 0)
    blacks = float(color.get("bw/blackAmount", 0) or 0)
    whites = float(color.get("bw/whiteAmount", 0) or 0)
    exposure = float(color.get("exposure", 0) or 0)
    gamma_slider = float(color.get("gamma", 0) or 0)
    shadow = float(color.get("shadow", 0) or 0)
    highlight = float(color.get("highlight", 0) or 0)
    saturation = float(color.get("saturation", 0) or 0)
    hdr = bool(color.get("hdr"))
    magic = bool(color.get("magiccolor"))

    profile = {
        "paperSigma": 15.0,
        "blackPoint": 105.0,
        "whitePoint": 246.0,
        "gamma": 0.66,
        "unsharpAmount": 0.55,
        "unsharpSigma": 0.95,
        "adaptiveBlock": 53,
        "adaptiveC": 13,
        "maskBlur": 0.62,
        "textBlack": 18.0,
        "textDilateIterations": 0,
        "minTextComponentArea": 5,
        "maskStrength": 0.72,
        "outputMaxSize": [1280, 1280],
    }

    # Fiecare preset ramane diferit: valorile PhotoScape imping profilul in directia lor.
    profile["blackPoint"] += auto * 7.0
    profile["blackPoint"] += contrast * 0.20
    profile["blackPoint"] += clarity * 0.10
    profile["blackPoint"] += max(0.0, blacks) * 0.18
    profile["blackPoint"] -= max(0.0, -blacks) * 0.12
    profile["blackPoint"] += max(0.0, exposure) * 0.10
    profile["blackPoint"] += max(0.0, gamma_slider) * 0.08
    profile["blackPoint"] += max(0.0, highlight) * 0.08
    profile["blackPoint"] -= max(0.0, shadow) * 0.04
    profile["blackPoint"] += max(0.0, -saturation) * 0.05

    profile["paperSigma"] += auto * 0.7
    if hdr:
        profile["paperSigma"] += 1.5
    if magic:
        profile["unsharpAmount"] += 0.10
        profile["maskStrength"] += 0.05

    if contrast >= 100 or clarity >= 80 or auto >= 3:
        profile["textDilateIterations"] = 1
        profile["textBlack"] -= 8
        profile["maskStrength"] += 0.12
        profile["adaptiveC"] -= 3
        profile["gamma"] -= 0.08

    if "remove-shadows" in text:
        profile["paperSigma"] += 4
        profile["blackPoint"] += 12
        profile["maskStrength"] += 0.08
        profile["adaptiveC"] -= 2
    elif "shadows" in text:
        # Preseturile cu SHADOWS pastreaza ceva mai mult ton intermediar.
        profile["paperSigma"] -= 1
        profile["blackPoint"] -= 6
        profile["maskStrength"] -= 0.06
        profile["adaptiveC"] += 1

    if "font albastru senin" in text or " i04" in text:
        # Varianta calibrata anterior pentru fontul albastru/cyan.
        profile.update({
            "paperSigma": 17.0,
            "blackPoint": 135.0,
            "whitePoint": 246.0,
            "gamma": 0.54,
            "unsharpAmount": 0.95,
            "adaptiveBlock": 47,
            "adaptiveC": 8,
            "maskBlur": 0.45,
            "textBlack": 5.0,
            "textDilateIterations": 1,
            "minTextComponentArea": 4,
            "maskStrength": 0.92,
            "outputMaxSize": [1600, 1600],
        })

    if "galben" in text or "primavera" in text:
        profile["blackPoint"] += 3
        profile["textBlack"] += 2
        profile["maskStrength"] -= 0.02
    if "duotone" in text or "delamere" in text:
        profile["paperSigma"] += 1.5
        profile["blackPoint"] += 4
        profile["adaptiveBlock"] = max(profile["adaptiveBlock"], 51)
    if "2024" in text and "inginerul" in text:
        profile["blackPoint"] -= 3
        profile["adaptiveC"] -= 1
        profile["maskStrength"] += 0.03

    profile["paperSigma"] = float(np.clip(profile["paperSigma"], 12, 24))
    profile["blackPoint"] = float(np.clip(profile["blackPoint"], 75, 145))
    profile["whitePoint"] = float(np.clip(profile["whitePoint"] + min(4.0, max(0.0, -whites) * 0.02), 238, 250))
    profile["gamma"] = float(np.clip(profile["gamma"], 0.50, 0.78))
    profile["unsharpAmount"] = float(np.clip(profile["unsharpAmount"], 0.25, 1.05))
    profile["adaptiveC"] = int(np.clip(round(profile["adaptiveC"]), 7, 18))
    block = int(round(profile["adaptiveBlock"]))
    if block % 2 == 0:
        block += 1
    profile["adaptiveBlock"] = int(np.clip(block, 35, 65))
    profile["maskBlur"] = float(np.clip(profile["maskBlur"], 0.40, 0.75))
    profile["textBlack"] = float(np.clip(profile["textBlack"], 4, 24))
    profile["maskStrength"] = float(np.clip(profile["maskStrength"], 0.55, 0.96))
    return profile


def _colorize_document(gray):
    tint = _background_tint_bgr().reshape(1, 1, 3)
    mask = gray.astype(np.float32) / 255.0
    return _clip8(mask[:, :, None] * tint)


def _readable_hybrid_gray(gray, profile):
    gray = _paper_normalize(gray, sigma=profile["paperSigma"], median=3)
    gray = _levels(gray, profile["blackPoint"], profile["whitePoint"], profile["gamma"])
    gray = _unsharp_gray(gray, profile["unsharpAmount"], profile["unsharpSigma"])

    mask = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        profile["adaptiveBlock"],
        profile["adaptiveC"],
    )
    mask = _remove_tiny_components(mask, profile["minTextComponentArea"])

    if profile["textDilateIterations"]:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        mask = cv2.dilate(mask, kernel, iterations=profile["textDilateIterations"])

    soft_mask = cv2.GaussianBlur(
        mask,
        (0, 0),
        sigmaX=profile["maskBlur"],
        sigmaY=profile["maskBlur"],
    ).astype(np.float32) / 255.0

    base = gray.astype(np.float32)
    black = float(profile["textBlack"])
    strength = float(profile["maskStrength"])
    reinforced = np.minimum(base, black + (base - black) * (1.0 - soft_mask * strength))
    return _clip8(reinforced)


def proc_photoscape(img):
    """Aplica presetul PhotoScape ca filtru Python pentru documente scanate."""
    bgr = _apply_crop(_ensure_bgr(img))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    profile = _derive_text_profile()
    gray = _readable_hybrid_gray(gray, profile)
    out = _colorize_document(gray)
    return _resize_to_max(out, profile["outputMaxSize"])


def main():
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    files = sorted(f for f in INPUT_DIR.iterdir() if f.is_file() and f.suffix.lower() in extensions)
    if not files:
        print(f"Nu am gasit imagini in {INPUT_DIR}")
        return

    print(f"Preset: {PRESET_NAME}")
    print(f"Procesez {len(files)} imagini din {INPUT_DIR}")
    for i, p in enumerate(files, 1):
        print(f"  [{i}/{len(files)}] {p.name}")
        data = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            print("    SKIP - nu pot citi")
            continue
        out = proc_photoscape(img)
        out_path = OUTPUT_DIR / (p.stem + ".jpg")
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            buf.tofile(str(out_path))
        else:
            print("    SKIP - nu pot salva")

    print(f"Gata! Iesire: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
