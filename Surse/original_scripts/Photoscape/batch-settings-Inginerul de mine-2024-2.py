"""Script standalone generat din presetul PhotoScape: batch-settings-Inginerul de mine-2024-2.

SETTINGS este extras direct din fisierul .psxbat din folderul Pxbat.
Motorul aplica setarile presetului separat pentru fiecare fisier: color, shadows,
curves, film/duotone si nivelurile de text sunt derivate din JSON-ul original.
"""
import json
from pathlib import Path

import cv2
import numpy as np

cv2.setUseOptimized(True)
try:
    cv2.setNumThreads(max(1, min(4, cv2.getNumberOfCPUs())))
except Exception:
    pass

INPUT_DIR = Path(r"g:\Colectia EMINESCIANA")
OUTPUT_DIR = Path(r"g:\Colectia EMINESCIANA\Output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PRESET_NAME = "batch-settings-Inginerul de mine-2024-2"
JPEG_QUALITY = 90
ENGINE_VERSION = "pxbat-original-v3"
SETTINGS = json.loads("{\n  \"color\": {\n    \"Color\": {\n      \"autoColor\": 3,\n      \"autoContrast\": 3,\n      \"autoLevel\": 3,\n      \"blue\": 0,\n      \"brightness\": 0,\n      \"burn\": 50,\n      \"bw/blackAmount\": 100,\n      \"bw/whiteAmount\": -100,\n      \"clarity\": 100,\n      \"colorFilter\": \"GrayScale\",\n      \"contrast\": 100,\n      \"dodge\": 51,\n      \"exposure\": 100,\n      \"gamma\": 100,\n      \"green\": 0,\n      \"hdr\": true,\n      \"hdr/drago\": 100,\n      \"hdr/ldrtonemap\": 100,\n      \"highlight\": 100,\n      \"hue\": 0,\n      \"magiccolor\": true,\n      \"magiccolor/amountBrt\": 100,\n      \"magiccolor/amountDrk\": 100,\n      \"multiply\": 100,\n      \"negative\": false,\n      \"overlay\": 100,\n      \"red\": 0,\n      \"saturation\": 100,\n      \"screen\": 100,\n      \"shadow\": 100,\n      \"skintones\": true,\n      \"temperature\": 15000,\n      \"tint\": 100,\n      \"vibrance\": 100,\n      \"vivid\": 50\n    },\n    \"enabled\": true\n  },\n  \"crop\": {\n    \"bottom\": 0,\n    \"enabled\": true,\n    \"left\": 0,\n    \"right\": 0,\n    \"top\": 0\n  },\n  \"curve\": {\n    \"enabled\": false,\n    \"parameters\": {\n      \"amount\": 100.0,\n      \"curve\": {\n        \"c\": [\n          \"0,0,26,40,244,108,245,187,255,255\",\n          \"0,0,255,255\",\n          \"0,0,255,255\",\n          \"0,0,255,255\"\n        ],\n        \"n\": 4\n      }\n    }\n  },\n  \"decoration\": {\n    \"enabled\": false\n  },\n  \"film\": [\n    {\n      \"action\": \"Film\",\n      \"actionName\": \"Duotone > Delamere\",\n      \"enabled\": true,\n      \"parameters\": {\n        \"mode\": \"Duotone\",\n        \"path\": \":/res/curves/pro/1RF-Delamere.acv\",\n        \"strength\": 1.0,\n        \"title\": \"Delamere\"\n      }\n    },\n    {\n      \"action\": \"\",\n      \"actionName\": \"\",\n      \"enabled\": false,\n      \"parameters\": {}\n    },\n    {\n      \"action\": \"\",\n      \"actionName\": \"\",\n      \"enabled\": false,\n      \"parameters\": {}\n    },\n    {\n      \"action\": \"\",\n      \"actionName\": \"\",\n      \"enabled\": false,\n      \"parameters\": {}\n    },\n    {\n      \"action\": \"\",\n      \"actionName\": \"\",\n      \"enabled\": false,\n      \"parameters\": {}\n    },\n    {\n      \"action\": \"\",\n      \"actionName\": \"\",\n      \"enabled\": false,\n      \"parameters\": {}\n    }\n  ],\n  \"filter\": {\n    \"Bloom\": {\n      \"amount\": 0\n    },\n    \"Blur\": {\n      \"amount\": 0\n    },\n    \"DenoiseColor\": {\n      \"amount\": 100\n    },\n    \"DenoiseLuminance\": {\n      \"amount\": 100\n    },\n    \"FilmGrain\": {\n      \"amount\": 0\n    },\n    \"Sharpen\": {\n      \"amount\": 0\n    },\n    \"Vignette\": {\n      \"amount\": 0\n    },\n    \"enabled\": false\n  },\n  \"light\": [\n    {\n      \"action\": \"Bokeh\",\n      \"actionName\": \"Bokeh > 016\",\n      \"enabled\": false,\n      \"parameters\": {\n        \"angle\": 0.0,\n        \"aspectratio\": 100.0,\n        \"brightness\": 0.0,\n        \"controlparameters\": {\n          \"color\": \"color000\",\n          \"color0\": \"color000\",\n          \"color1\": \"color100\",\n          \"color2\": \"color200\",\n          \"shape000\": \":/res/filter/bshape/free/bshape_t-001-circle.png\",\n          \"shape001\": \":/res/filter/bshape/free/bshape-001-circle-001.png\",\n          \"shape002\": \":/res/filter/bshape/free/bshape-001-circle-002.png\",\n          \"shape003\": \":/res/filter/bshape/free/bshape-001-circle-003.png\"\n        },\n        \"edgeglare\": 100,\n        \"mode\": \"Bokeh\",\n        \"name\": \"016\",\n        \"path\": \":/res/filter/bokeh/free/bokeh_01-016.len\",\n        \"pointparameters\": {\n          \"centerpos\": \"0.499732,0.5\",\n          \"headerpos\": \"0.250134,0.25\"\n        },\n        \"scale\": 100.0,\n        \"seed\": 743621241,\n        \"tint\": false,\n        \"tintcolor\": \"4294967295\"\n      }\n    },\n    {\n      \"action\": \"\",\n      \"actionName\": \"\",\n      \"enabled\": false,\n      \"parameters\": {}\n    },\n    {\n      \"action\": \"\",\n      \"actionName\": \"\",\n      \"enabled\": false,\n      \"parameters\": {}\n    },\n    {\n      \"action\": \"\",\n      \"actionName\": \"\",\n      \"enabled\": false,\n      \"parameters\": {}\n    },\n    {\n      \"action\": \"\",\n      \"actionName\": \"\",\n      \"enabled\": false,\n      \"parameters\": {}\n    },\n    {\n      \"action\": \"\",\n      \"actionName\": \"\",\n      \"enabled\": false,\n      \"parameters\": {}\n    }\n  ],\n  \"object\": [],\n  \"resize\": {\n    \"axis\": \"original\",\n    \"height\": 800,\n    \"interpolation\": \"\",\n    \"longer\": 640,\n    \"noenlargement\": false,\n    \"ratio\": 100,\n    \"shorter\": 640,\n    \"size\": \"1280,1280\",\n    \"width\": 1280\n  },\n  \"version\": 2\n}")

FAST_MODE = True


def _fast_work_resize(img):
    # Keep PhotoScape's target size, but do it before processing.
    return _resize_to_max(img)


def _apply_gray_curve(gray):
    curve = SETTINGS.get("curve") or {}
    if not curve.get("enabled"):
        return gray
    params = curve.get("parameters") or {}
    curve_data = params.get("curve") or {}
    curves = curve_data.get("c") or []
    if not curves:
        return gray
    lut = _curve_lut(curves[0])
    curved = cv2.LUT(_clip8(gray), lut).astype(np.float32)
    # In modul rapid, curbele PhotoScape trebuie sa influenteze tonul,
    # nu sa transforme textura hartiei in blocuri dure.
    pts = _parse_curve_points(curves[0])
    max_delta = max(abs(y - x) for x, y in pts) if pts else 0
    base = 0.08
    if max_delta > 140:
        base = 0.025
    elif max_delta > 90:
        base = 0.045
    amount = np.clip(_num(params.get("amount", 100)) / 100.0, 0, 1) * base
    return _blend(gray, curved, amount)


def _fast_light_dark_colors(color):
    film_text = " ".join(t for t, _, _ in _film_entries())
    light = None
    dark = None
    for text, params, _ in _film_entries():
        light, dark, default_strength = _film_colors(text)
        if light is not None:
            strength = params.get("strength", default_strength)
            strength = default_strength if strength is None else _num(strength, default_strength)
            strength = float(np.clip(strength, 0.0, 1.0))
            neutral = np.array([246.0, 246.0, 246.0], dtype=np.float32)
            light = tuple((neutral * (1.0 - strength) + np.array(light, dtype=np.float32) * strength).tolist())
            break
    if light is None:
        light = np.array([246.0, 246.0, 246.0], dtype=np.float32)
        temp = _num(color.get("temperature", 6500), 6500)
        tint = _num(color.get("tint", 0)) / 100.0
        delta = np.clip((temp - 6500.0) / 8500.0, -1.0, 1.0)
        if delta >= 0:
            light += np.array([32.0, 20.0, -18.0], dtype=np.float32) * delta
        else:
            light += np.array([-45.0, 14.0, 36.0], dtype=np.float32) * (-delta)
        if tint:
            light += np.array([-12.0, 30.0, -10.0], dtype=np.float32) * tint
        for idx, key in [(2, "red"), (1, "green"), (0, "blue")]:
            val = _num(color.get(key, 0)) / 100.0
            if val:
                light[idx] += 18.0 * val
        if "galben" in PRESET_NAME.lower():
            light += np.array([-20.0, 18.0, 30.0], dtype=np.float32)
        light = tuple(np.clip(light, 130, 255).tolist())

    black = _num(color.get("bw/blackAmount", 0))
    contrast = _num(color.get("contrast", 0))
    clarity = _num(color.get("clarity", 0))
    shadow = _num(color.get("shadow", 0))
    hdr = 1.0 if color.get("hdr") else 0.0
    dark_level = 28.0 - max(black, 0) * 0.13 + max(-black, 0) * 0.30
    dark_level -= contrast * 0.10 + clarity * 0.055 + hdr * 5.0
    dark_level += shadow * 0.035
    if "shadows" in PRESET_NAME.lower() and "remove-shadows" not in PRESET_NAME.lower():
        dark_level += 12.0
    if dark is None:
        dark = (dark_level, dark_level, dark_level)
    else:
        dark = tuple((np.array(dark, dtype=np.float32) * 0.55 + dark_level * 0.45).tolist())
    return np.array(light, dtype=np.float32), np.array(dark, dtype=np.float32)


def _prefers_text_mask_mode(color):
    film_text = " ".join(t for t, _, _ in _film_entries())
    if "i04" in film_text or "i-04" in film_text:
        return True
    return (
        _num(color.get("saturation", 0)) <= -80
        and _num(color.get("temperature", 6500), 6500) >= 12000
        and _num(color.get("tint", 0)) >= 80
    )


def _proc_text_mask_fast(gray, color):
    bg = _fast_gaussian_blur(gray, 18.0)
    gray = gray + (float(np.mean(bg)) - bg) * 0.72
    bp, wp, gamma = _document_level_params(color)
    bp = max(bp, 126.0)
    wp = max(wp, 244.0)
    gamma = min(gamma, 0.56)
    leveled = np.power(np.clip((gray - bp) / max(1.0, wp - bp), 0, 1), 1.0 / gamma) * 255.0
    leveled_u8 = _clip8(leveled)
    mask = cv2.adaptiveThreshold(
        leveled_u8,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        61,
        20,
    )
    soft = cv2.GaussianBlur(mask, (0, 0), sigmaX=0.38, sigmaY=0.38).astype(np.float32) / 255.0
    paper_gray = np.full_like(leveled, 248.0)
    text_black = max(4.0, 24.0 - _num(color.get("contrast", 0)) * 0.08 - _num(color.get("clarity", 0)) * 0.04)
    text_gray = np.minimum(leveled * 0.20, text_black + 20.0)
    clean = paper_gray * (1.0 - soft) + text_gray * soft
    light, dark = _fast_light_dark_colors(color)
    # I04 in PhotoScape is a pale cyan paper with black text.
    light = np.array([255.0, 255.0, 232.0], dtype=np.float32)
    dark = np.array([2.0, 3.0, 4.0], dtype=np.float32)
    m = (clean / 255.0)[:, :, None]
    out = dark.reshape(1, 1, 3) * (1.0 - m) + light.reshape(1, 1, 3) * m
    return _clip8(out)


def _proc_photoscape_fast(img):
    color = _color_settings()
    bgr = _fast_work_resize(_apply_crop(_ensure_bgr_float(img)))
    gray = cv2.cvtColor(_clip8(bgr), cv2.COLOR_BGR2GRAY).astype(np.float32)
    if _prefers_text_mask_mode(color):
        return _proc_text_mask_fast(gray, color)

    shadow = _num(color.get("shadow", 0))
    remove_shadow_name = "remove-shadows" in PRESET_NAME.lower()
    if shadow > 0 or remove_shadow_name:
        sigma = 15.0 if remove_shadow_name else 10.0
        bg = _fast_gaussian_blur(gray, sigma)
        amount = (0.22 + 0.42 * np.clip(shadow / 100.0, 0, 1))
        if remove_shadow_name:
            amount += 0.18
        gray = gray + (float(np.mean(bg)) - bg) * amount

    bp, wp, gamma = _document_level_params(color)
    auto = max(_num(color.get("autoLevel", 0)), _num(color.get("autoContrast", 0)), _num(color.get("autoColor", 0))) / 3.0
    if auto > 0:
        sample = _sample_for_stats(gray)
        lo, hi = np.percentile(sample, [0.55, 99.45])
        bp = bp * (1.0 - 0.28 * auto) + lo * (0.28 * auto)
        wp = wp * (1.0 - 0.20 * auto) + hi * (0.20 * auto)
    if wp < bp + 36:
        wp = bp + 36
    gray = np.power(np.clip((gray - bp) / max(1.0, wp - bp), 0, 1), 1.0 / gamma) * 255.0
    gray = _apply_gray_curve(gray)

    detail = 0.05 + _num(color.get("contrast", 0)) * 0.0017 + _num(color.get("clarity", 0)) * 0.0021
    if color.get("hdr"):
        detail += 0.12 + _num(color.get("hdr/drago", 55)) * 0.0008
    if detail > 0:
        blur = _fast_gaussian_blur(gray, 1.15)
        gray = gray + (gray - blur) * detail

    if _num(color.get("magiccolor/amountDrk", 0)) and color.get("magiccolor"):
        dark_mask = (1.0 - np.clip(gray / 255.0, 0, 1)) ** 1.5
        gray -= dark_mask * (_num(color.get("magiccolor/amountDrk", 0)) * 0.18)
    gray = np.clip(gray, 0, 255)

    light, dark = _fast_light_dark_colors(color)
    mask = (gray / 255.0)[:, :, None]
    out = dark.reshape(1, 1, 3) * (1.0 - mask) + light.reshape(1, 1, 3) * mask
    return _clip8(out)



def _clip8(img):
    return np.clip(img, 0, 255).astype(np.uint8)


def _ensure_bgr_float(img):
    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        bgr = img[:, :, :3].astype(np.float32)
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        white = np.full_like(bgr, 255.0)
        bgr = bgr * alpha + white * (1.0 - alpha)
        return bgr.astype(np.float32)
    else:
        bgr = img[:, :, :3]
    return bgr.astype(np.float32)


def _color_settings():
    return ((SETTINGS.get("color") or {}).get("Color") or {})


def _num(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return float(default)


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


def _resize_target():
    resize = SETTINGS.get("resize") or {}
    size = str(resize.get("size") or "1280,1280")
    parts = [p.strip() for p in size.split(",") if p.strip()]
    if len(parts) == 2:
        try:
            return max(1, int(float(parts[0]))), max(1, int(float(parts[1])))
        except Exception:
            pass
    width = int(resize.get("width", 1280) or 1280)
    height = int(resize.get("height", 1280) or 1280)
    return max(1, width), max(1, height)


def _resize_to_max(img):
    max_w, max_h = _resize_target()
    h, w = img.shape[:2]
    scale = min(float(max_w) / float(w), float(max_h) / float(h))
    if scale <= 0:
        return img
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    if new_size == (w, h):
        return img
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(img, new_size, interpolation=interpolation)


def _luma(img):
    return 0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2]


def _blend(a, b, amount):
    amount = float(np.clip(amount, 0.0, 1.0))
    return a * (1.0 - amount) + b * amount


def _sample_for_stats(channel, max_samples=262144):
    flat = channel.reshape(-1)
    if flat.size <= max_samples:
        return flat
    step = max(1, flat.size // max_samples)
    return flat[::step]


def _auto_levels_channel(channel, clip_low=0.45, clip_high=99.55):
    sample = _sample_for_stats(channel)
    lo, hi = np.percentile(sample, [clip_low, clip_high])
    if hi <= lo + 1:
        return channel
    return np.clip((channel - lo) * 255.0 / (hi - lo), 0, 255)


def _apply_auto_levels(img, strength, per_channel=False):
    amount = np.clip(_num(strength) / 3.0, 0.0, 1.0)
    if amount <= 0:
        return img
    if per_channel:
        leveled = np.dstack([_auto_levels_channel(img[:, :, c]) for c in range(3)])
    else:
        lum = _luma(img)
        lum2 = _auto_levels_channel(lum)
        ratio = (lum2 + 1.0) / (lum + 1.0)
        leveled = img * ratio[:, :, None]
    return _blend(img, leveled, amount)


def _apply_auto_color(img, strength):
    amount = np.clip(_num(strength) / 3.0, 0.0, 1.0) * 0.75
    if amount <= 0:
        return img
    leveled = np.dstack([_auto_levels_channel(img[:, :, c], 0.2, 99.8) for c in range(3)])
    means = np.array([np.mean(leveled[:, :, c]) for c in range(3)], dtype=np.float32)
    target = float(np.mean(means))
    gain = np.clip(target / np.maximum(means, 1.0), 0.82, 1.18)
    balanced = leveled * gain.reshape(1, 1, 3)
    return _blend(img, balanced, amount)


def _apply_exposure_brightness_gamma(img, color):
    exposure = _num(color.get("exposure", 0))
    if exposure:
        img = img * (2.0 ** (exposure / 100.0))
    brightness = _num(color.get("brightness", 0))
    if brightness:
        img = img + brightness * 0.58
    gamma = _num(color.get("gamma", 0))
    if gamma:
        g = np.clip(1.0 - gamma / 180.0, 0.35, 2.6)
        img = np.power(np.clip(img / 255.0, 0, 1), g) * 255.0
    return img


def _apply_contrast(img, amount):
    amount = _num(amount)
    if not amount:
        return img
    factor = 1.0 + amount / 100.0 * 1.15
    return (img - 127.5) * factor + 127.5


def _apply_saturation_hue(img, saturation, hue):
    if saturation == 0 and hue == 0:
        return img
    u8 = _clip8(img)
    hsv = cv2.cvtColor(u8, cv2.COLOR_BGR2HSV).astype(np.float32)
    if saturation:
        sat_mul = max(0.0, 1.0 + _num(saturation) / 100.0)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_mul, 0, 255)
    if hue:
        hsv[:, :, 0] = (hsv[:, :, 0] + _num(hue) / 2.0) % 180
    return cv2.cvtColor(_clip8(hsv), cv2.COLOR_HSV2BGR).astype(np.float32)


def _apply_temperature_tint_channels(img, color):
    temp = _num(color.get("temperature", 6500), 6500)
    tint = _num(color.get("tint", 0)) / 100.0
    delta = np.clip((temp - 6500.0) / 8500.0, -1.0, 1.0)
    if delta >= 0:
        img[:, :, 0] += 48.0 * delta
        img[:, :, 1] += 12.0 * delta
        img[:, :, 2] -= 28.0 * delta
    else:
        warm = -delta
        img[:, :, 0] -= 42.0 * warm
        img[:, :, 1] += 18.0 * warm
        img[:, :, 2] += 46.0 * warm
    if tint:
        img[:, :, 1] += 38.0 * tint
        img[:, :, 0] -= 12.0 * tint
        img[:, :, 2] -= 12.0 * tint
    for idx, key in [(2, "red"), (1, "green"), (0, "blue")]:
        val = _num(color.get(key, 0)) / 100.0
        if val:
            img[:, :, idx] += 22.0 * val
            other = [0, 1, 2]
            other.remove(idx)
            img[:, :, other[0]] -= 5.0 * val
            img[:, :, other[1]] -= 5.0 * val
    return img


def _apply_shadow_highlight(img, color):
    shadow = _num(color.get("shadow", 0)) / 100.0
    highlight = _num(color.get("highlight", 0)) / 100.0
    if not shadow and not highlight:
        return img
    lum = np.clip(_luma(img) / 255.0, 0, 1)
    if shadow:
        mask = (1.0 - lum) ** 1.55
        img = img + (42.0 * shadow) * mask[:, :, None]
    if highlight:
        mask = lum ** 1.55
        img = img - (38.0 * highlight) * mask[:, :, None]
    return img


def _apply_black_white_amounts(img, color):
    black = _num(color.get("bw/blackAmount", 0)) / 100.0
    white = _num(color.get("bw/whiteAmount", 0)) / 100.0
    if not black and not white:
        return img
    lum = np.clip(_luma(img) / 255.0, 0, 1)
    dark = (1.0 - lum) ** 1.85
    light = lum ** 1.85
    if black > 0:
        img = img - (58.0 * black) * dark[:, :, None]
    elif black < 0:
        img = img + (50.0 * (-black)) * dark[:, :, None]
    if white > 0:
        img = img + (48.0 * white) * light[:, :, None]
    elif white < 0:
        img = img - (44.0 * (-white)) * light[:, :, None]
    return img


def _apply_dodge_burn_vivid(img, color):
    dodge = _num(color.get("dodge", 0)) / 100.0
    burn = _num(color.get("burn", 0)) / 100.0
    vivid = _num(color.get("vivid", 0)) / 100.0
    lum = np.clip(_luma(img) / 255.0, 0, 1)
    if dodge:
        img = img + 12.0 * dodge * ((1.0 - lum) ** 1.2)[:, :, None]
    if burn:
        img = img - 12.0 * burn * ((1.0 - lum) ** 1.9)[:, :, None]
    if vivid:
        img = _apply_saturation_hue(img, vivid * 12.0, 0)
    return img


def _fast_gaussian_blur(img, sigma):
    h, w = img.shape[:2]
    if max(h, w) > 900 and sigma >= 2.0:
        scale = 0.5 if sigma < 4.0 else 0.35
        small_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        small = cv2.resize(img, small_size, interpolation=cv2.INTER_AREA)
        blur_small = cv2.GaussianBlur(
            small,
            (0, 0),
            sigmaX=max(0.5, sigma * scale),
            sigmaY=max(0.5, sigma * scale),
        )
        return cv2.resize(blur_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)


def _apply_local_contrast(img, amount, sigma=2.2):
    amount = float(amount)
    if amount <= 0:
        return img
    blur = _fast_gaussian_blur(img, sigma)
    return img + (img - blur) * amount


def _apply_hdr_magic_clarity(img, color):
    clarity = max(0.0, _num(color.get("clarity", 0))) / 100.0
    if clarity:
        img = _apply_local_contrast(img, 0.38 * clarity, 1.7)
    if color.get("hdr"):
        drago = _num(color.get("hdr/drago", 55)) / 100.0
        ldr = _num(color.get("hdr/ldrtonemap", 100)) / 100.0
        img = _apply_local_contrast(img, 0.20 + 0.28 * drago, 5.0)
        lum = np.clip(_luma(img) / 255.0, 0, 1)
        img = img + (18.0 * ldr) * ((1.0 - lum) ** 1.4)[:, :, None]
    if color.get("magiccolor"):
        brt = _num(color.get("magiccolor/amountBrt", 100)) / 100.0
        drk = _num(color.get("magiccolor/amountDrk", 0)) / 100.0
        lum = np.clip(_luma(img) / 255.0, 0, 1)
        img = img + 12.0 * brt * (lum ** 1.6)[:, :, None]
        img = img - 28.0 * drk * ((1.0 - lum) ** 1.6)[:, :, None]
        img = _apply_saturation_hue(img, 10.0 * brt, 0)
    return img


def _parse_curve_points(s):
    vals = []
    for part in str(s or "").split(","):
        try:
            vals.append(float(part.strip()))
        except Exception:
            pass
    pts = []
    for i in range(0, len(vals) - 1, 2):
        pts.append((np.clip(vals[i], 0, 255), np.clip(vals[i + 1], 0, 255)))
    if not pts:
        pts = [(0, 0), (255, 255)]
    pts = sorted(set(pts))
    if pts[0][0] > 0:
        pts.insert(0, (0, 0))
    if pts[-1][0] < 255:
        pts.append((255, 255))
    return pts


def _curve_lut(curve_text):
    pts = _parse_curve_points(curve_text)
    xs = np.array([p[0] for p in pts], dtype=np.float32)
    ys = np.array([p[1] for p in pts], dtype=np.float32)
    return np.interp(np.arange(256, dtype=np.float32), xs, ys).astype(np.uint8)


def _apply_master_curve(img):
    curve = SETTINGS.get("curve") or {}
    if not curve.get("enabled"):
        return img
    params = curve.get("parameters") or {}
    curve_data = params.get("curve") or {}
    curves = curve_data.get("c") or []
    if not curves:
        return img
    lut = _curve_lut(curves[0])
    curved = cv2.LUT(_clip8(img), lut).astype(np.float32)
    amount = np.clip(_num(params.get("amount", 100)) / 100.0, 0, 1) * 0.42
    return _blend(img, curved, amount)


def _film_entries():
    items = []
    for item in SETTINGS.get("film") or []:
        if item.get("enabled"):
            params = item.get("parameters") or {}
            text = " ".join(str(x or "") for x in [item.get("actionName"), params.get("mode"), params.get("title"), params.get("path")]).lower()
            items.append((text, params, item.get("actionName") or ""))
    return items


def _tint_from_luma(img, light_bgr, dark_bgr=(4, 5, 5)):
    gray = np.clip(_luma(img) / 255.0, 0, 1)
    light = np.array(light_bgr, dtype=np.float32).reshape(1, 1, 3)
    dark = np.array(dark_bgr, dtype=np.float32).reshape(1, 1, 3)
    return dark * (1.0 - gray[:, :, None]) + light * gray[:, :, None]


def _film_colors(text):
    if "i04" in text or "i-04" in text:
        return (255, 255, 232), (0, 4, 8), 0.95
    if "primavera" in text:
        return (180, 246, 255), (8, 15, 8), 0.82
    if "cross" in text:
        return (232, 255, 220), (0, 16, 22), 0.78
    if "l05" in text or "l-05" in text:
        return (255, 246, 220), (5, 5, 8), 0.88
    if "b01" in text or "b-01" in text:
        return (248, 234, 214), (8, 6, 5), 0.88
    if "d00" in text or "d-00" in text:
        return (148, 245, 255), (5, 9, 4), 0.92
    if "delamere" in text:
        return (212, 238, 225), (5, 8, 6), 0.90
    if "vintage" in text:
        return (198, 228, 246), (8, 8, 12), 0.45
    return None, None, 0.0


def _apply_film(img):
    for text, params, action_name in _film_entries():
        light, dark, default_strength = _film_colors(text)
        if light is None:
            continue
        strength = params.get("strength", default_strength)
        strength = default_strength if strength is None else _num(strength, default_strength)
        strength = float(np.clip(strength, 0.0, 1.0))
        tinted = _tint_from_luma(img, light, dark)
        if "duotone" in text:
            amount = 0.92 * strength
        elif "overlay" in text:
            amount = 0.35 + 0.35 * strength
        else:
            amount = 0.55 * strength
        img = _blend(img, tinted, amount)
        if "cross" in text:
            img[:, :, 1] += 10.0 * strength
            img[:, :, 2] -= 6.0 * strength
        if "vintage" in text:
            h, w = img.shape[:2]
            y, x = np.ogrid[:h, :w]
            dist = ((x - w / 2) / max(w, 1)) ** 2 + ((y - h / 2) / max(h, 1)) ** 2
            vignette = np.clip(1.0 - dist * 0.9, 0.78, 1.0)
            img *= vignette[:, :, None]
    return img


def _document_level_params(color):
    auto = (_num(color.get("autoLevel", 0)) + _num(color.get("autoContrast", 0))) / 6.0
    contrast = _num(color.get("contrast", 0))
    clarity = _num(color.get("clarity", 0))
    black = _num(color.get("bw/blackAmount", 0))
    white = _num(color.get("bw/whiteAmount", 0))
    shadow = _num(color.get("shadow", 0))
    highlight = _num(color.get("highlight", 0))
    brightness = _num(color.get("brightness", 0))
    magic_drk = _num(color.get("magiccolor/amountDrk", 0)) if color.get("magiccolor") else 0.0
    magic_brt = _num(color.get("magiccolor/amountBrt", 0)) if color.get("magiccolor") else 0.0
    hdr = 1.0 if color.get("hdr") else 0.0
    curve_bonus = 8.0 if (SETTINGS.get("curve") or {}).get("enabled") else 0.0
    film_text = " ".join(t for t, _, _ in _film_entries())
    is_duotone = "duotone" in film_text

    bp = 68.0 + auto * 16.0 + contrast * 0.30 + clarity * 0.13 + max(black, 0) * 0.17
    bp += magic_drk * 0.05 + hdr * 5.0 + curve_bonus
    bp -= max(-black, 0) * 0.26 + shadow * 0.07

    wp = 246.0 - max(white, 0) * 0.17 + max(-white, 0) * 0.20 - brightness * 0.28
    wp += shadow * 0.045 + highlight * 0.10 - magic_brt * 0.035

    gamma = 0.82 - contrast * 0.0017 - clarity * 0.0009 - max(black, 0) * 0.0011
    gamma += max(-black, 0) * 0.0016 + shadow * 0.0007 + highlight * 0.00045
    gamma -= hdr * 0.018

    name = PRESET_NAME.lower()
    if "remove-shadows" in name:
        bp += 10.0
        wp -= 5.0
        gamma -= 0.025
    elif "shadows" in name:
        bp -= 6.0
        wp += 4.0
        gamma += 0.025
    if is_duotone:
        bp -= 8.0
        gamma += 0.035
    if "galben" in name:
        wp -= 4.0
    if "font albastru senin" in name or "i04" in film_text or "i-04" in film_text:
        bp += 12.0
        gamma -= 0.055
        wp += 2.0

    bp = float(np.clip(bp, 45.0, 155.0))
    wp = float(np.clip(wp, 182.0, 252.0))
    if wp < bp + 42:
        wp = min(252.0, bp + 42.0)
    gamma = float(np.clip(gamma, 0.46, 1.08))
    return bp, wp, gamma


def _apply_document_levels(img, color):
    bp, wp, gamma = _document_level_params(color)
    lum = _luma(img).astype(np.float32)
    norm = np.clip((lum - bp) / max(1.0, wp - bp), 0, 1)
    leveled = np.power(norm, 1.0 / gamma) * 255.0
    ratio = (leveled + 1.0) / (lum + 1.0)
    return img * ratio[:, :, None]


def _apply_photo_settings(img):
    color = _color_settings()
    if not ((SETTINGS.get("color") or {}).get("enabled", True)):
        return img

    img = _apply_auto_color(img, color.get("autoColor", 0))
    img = _apply_auto_levels(img, color.get("autoLevel", 0), per_channel=False)
    img = _apply_auto_levels(img, color.get("autoContrast", 0), per_channel=False)
    img = _apply_exposure_brightness_gamma(img, color)
    img = _apply_shadow_highlight(img, color)
    img = _apply_black_white_amounts(img, color)
    img = _apply_dodge_burn_vivid(img, color)
    img = _apply_contrast(img, color.get("contrast", 0))
    img = _apply_saturation_hue(img, color.get("saturation", 0), color.get("hue", 0))
    img = _apply_temperature_tint_channels(img, color)
    img = _apply_hdr_magic_clarity(img, color)
    img = _apply_document_levels(img, color)
    img = _apply_master_curve(img)
    img = _apply_film(img)
    return _clip8(img)


def proc_photoscape(img):
    """Aplica presetul PhotoScape; FAST_MODE este optimizat pentru documente scanate."""
    if FAST_MODE:
        return _proc_photoscape_fast(img)
    bgr = _resize_to_max(_apply_crop(_ensure_bgr_float(img)))
    out = _apply_photo_settings(bgr)
    return _clip8(out)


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
