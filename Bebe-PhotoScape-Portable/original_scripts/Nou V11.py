"""Nou V11 - text mai clar si mai inchis, cu tonuri de gri pastrate.

Creat pentru scanari de carte deja lizibile, dar cu cerneala gri/palida.
Nu binarizeaza: formulele, caracterele italice si contururile fine raman in
nuante de gri, iar fundalul este normalizat spre alb.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
PRESETS = {
    "soft": {"black": 78, "white": 248, "gamma": 1.12, "sharp": 0.70},
    "balanced": {"black": 92, "white": 248, "gamma": 1.28, "sharp": 1.05},
    "dark": {"black": 106, "white": 248, "gamma": 1.42, "sharp": 1.20},
}
NATIVE_RL_PRESETS = {
    "light": {"sigma": 0.65, "iterations": 5},
    "medium": {"sigma": 0.90, "iterations": 6},
    "strong": {"sigma": 1.15, "iterations": 7},
}


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def normalize_paper(gray: np.ndarray) -> np.ndarray:
    """Corecteaza diferentele lente de iluminare fara a sterge textul fin."""
    h, w = gray.shape[:2]
    sigma = max(25.0, min(h, w) * 0.035)
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    normalized = cv2.divide(gray, np.maximum(background, 12), scale=245)
    return cv2.medianBlur(normalized, 3)


def supersample_formula_detail(image: np.ndarray) -> np.ndarray:
    """Mareste intern 3x, accentueaza conturul, apoi revine la dimensiunea sursei.

    Lucreaza ca un zoom salvat: are mai mult spatiu pentru contururile subtiri
    ale formulelor, dar fisierul final pastreaza dimensiunea reala a paginii.
    """
    height, width = image.shape[:2]
    enlarged = cv2.resize(image, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_LANCZOS4)
    enlarged = cv2.createCLAHE(clipLimit=1.25, tileGridSize=(48, 48)).apply(enlarged)
    softened = cv2.GaussianBlur(enlarged, (0, 0), 1.35)
    enhanced = cv2.addWeighted(enlarged, 2.05, softened, -1.05, 0)
    return cv2.resize(enhanced, (width, height), interpolation=cv2.INTER_LANCZOS4)


def enhance(gray: np.ndarray, preset: str = "dark") -> tuple[np.ndarray, dict]:
    if preset not in PRESETS:
        raise ValueError(f"Preset necunoscut: {preset}")
    cfg = PRESETS[preset]
    normalized = normalize_paper(gray)

    # Nivelurile fixe protejeaza albul paginii; curba gamma inchide cerneala
    # fara prag dur, deci pastreaza formulele si marginile anti-aliased.
    levels = (normalized.astype(np.float32) - cfg["black"]) * 255.0 / (cfg["white"] - cfg["black"])
    levels = np.clip(levels, 0, 255) / 255.0
    toned = np.power(levels, cfg["gamma"]) * 255.0
    toned = np.clip(toned, 0, 255).astype(np.uint8)

    blurred = cv2.GaussianBlur(toned, (0, 0), 0.85)
    sharpened = cv2.addWeighted(toned, 1.0 + cfg["sharp"], blurred, -cfg["sharp"], 0)
    sharpened = supersample_formula_detail(sharpened)
    # Fundal alb curat, fara a reteza griul din caracterele foarte fine.
    sharpened[sharpened > 250] = 255

    stats = {
        "preset": preset,
        "median": round(float(np.median(sharpened)), 1),
        "dark_pixels_under_160": round(float(np.mean(sharpened < 160) * 100), 3),
        "dark_pixels_under_100": round(float(np.mean(sharpened < 100) * 100), 3),
        "internal_zoom": "3x -> dimensiunea sursei",
    }
    return sharpened, stats


def process(image: np.ndarray, preset: str = "dark", scale: float = 1.0) -> tuple[np.ndarray, dict]:
    gray = to_gray(image)
    output, stats = enhance(gray, preset)
    if scale != 1.0:
        output = cv2.resize(output, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
    stats["scale"] = scale
    return output, stats


def _gaussian_psf(sigma: float) -> np.ndarray:
    """PSF mica pentru deconvolutia nativa a contururilor neclare."""
    radius = max(1, round(sigma * 3))
    axis = np.arange(-radius, radius + 1, dtype=np.float32)
    x_coords, y_coords = np.meshgrid(axis, axis)
    kernel = np.exp(-(x_coords * x_coords + y_coords * y_coords) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def process_native(image: np.ndarray, variant: str = "light") -> tuple[np.ndarray, dict]:
    """V11 + deconvolutie Richardson-Lucy la rezolutia reala a sursei.

    Cele trei variante sunt pastrate intentionat aproape una de alta: Light
    protejeaza cel mai mult literele fragile, Medium este echilibrata, iar
    Strong este pentru formule sau cerneala foarte spalacita.
    """
    if variant not in NATIVE_RL_PRESETS:
        raise ValueError(f"Varianta native necunoscuta: {variant}")

    try:
        from skimage.restoration import richardson_lucy
    except ImportError as exc:
        raise RuntimeError(
            "Variantele Native necesita pachetul scikit-image. "
            "Instaleaza-l cu: pip install scikit-image"
        ) from exc

    base, stats = process(image, preset="dark", scale=1.0)
    config = NATIVE_RL_PRESETS[variant]
    restored = richardson_lucy(
        base.astype(np.float32) / 255.0,
        _gaussian_psf(config["sigma"]),
        num_iter=config["iterations"],
        clip=False,
    )
    restored = np.clip(restored * 255.0, 0, 255).astype(np.uint8)

    # Zoom intern suplimentar pentru rafinarea sub-pixelilor, apoi revenire
    # exact la dimensiunea sursei: fisierul ramane usor de deschis si salvat.
    height, width = restored.shape[:2]
    enlarged = cv2.resize(restored, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_LANCZOS4)
    softened = cv2.GaussianBlur(enlarged, (0, 0), 1.05)
    enlarged = cv2.addWeighted(enlarged, 1.35, softened, -0.35, 0)
    output = cv2.resize(enlarged, (width, height), interpolation=cv2.INTER_LANCZOS4)

    stats.update(
        {
            "native_variant": variant,
            "native_sigma": config["sigma"],
            "native_iterations": config["iterations"],
            "native_zoom": "3x -> dimensiunea sursei",
        }
    )
    return output, stats


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Nu pot citi {path}")
    return image


def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError(f"Nu pot salva {path}")
    data.tofile(str(path))


def main() -> int:
    parser = argparse.ArgumentParser(description="V11: claritate si ton mai inchis pentru scanari gri")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preset", choices=tuple(PRESETS), default="dark")
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()
    files = [args.input] if args.input.is_file() else sorted(
        p for p in args.input.iterdir() if p.suffix.lower() in EXTENSIONS
    )
    for index, source in enumerate(files, 1):
        output, stats = process(read_image(source), args.preset, args.scale)
        destination = args.output if args.output.suffix else args.output / f"{source.stem}_V11.png"
        write_png(destination, output)
        print(f"[{index}/{len(files)}] {source.name} -> {destination.name} | {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
