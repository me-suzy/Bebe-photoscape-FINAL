"""Nou V8 - restaurare la 3x pentru fotografii cu text foarte mic.

V8 lucreaza direct din fotografia originala. Corecteaza iluminarea la rezolutia
sursei, mareste cu Lanczos si abia apoi extrage textul prin prag local Sauvola.
Astfel nu mareste litere deja rupte de o binarizare anterioara.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "text_filter_app" / "TEST"
DEFAULT_OUTPUT = DEFAULT_INPUT / "Output_V8"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _odd(value: float, minimum: int = 3) -> int:
    value = max(minimum, int(round(value)))
    return value if value % 2 else value + 1


def _paper_normalize(gray: np.ndarray) -> np.ndarray:
    """Elimina culoarea hartiei, umbrele si diferentele lente de iluminare."""
    short_side = min(gray.shape[:2])
    kernel = _odd(short_side * 0.025, 31)
    background = cv2.morphologyEx(
        gray, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel)),
    )
    background = np.maximum(background, 8)
    normalized = cv2.divide(gray, background, scale=255)
    return cv2.normalize(normalized, None, 0, 255, cv2.NORM_MINMAX)


def _sauvola(gray: np.ndarray, window: int, k: float) -> np.ndarray:
    """Prag local rapid, sensibil la trasaturile fine si slab contrastate."""
    source = gray.astype(np.float32)
    mean = cv2.boxFilter(source, -1, (window, window), normalize=True,
                         borderType=cv2.BORDER_REPLICATE)
    square_mean = cv2.boxFilter(source * source, -1, (window, window),
                                normalize=True, borderType=cv2.BORDER_REPLICATE)
    deviation = np.sqrt(np.maximum(square_mean - mean * mean, 0.0))
    threshold = mean * (1.0 + k * (deviation / 128.0 - 1.0))
    return (source < threshold).astype(np.uint8)


def process(image: np.ndarray, scale: float = 3.0, sensitivity: float = 0.16) -> np.ndarray:
    """Intoarce imagine binara marita, optimizata pentru text fotografic mic."""
    if image.ndim == 2:
        gray = image
    else:
        # Canalul cel mai contrastant ajuta fotografiile cu hartie galbena.
        b, g, r = cv2.split(image)
        gray_luma = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = np.minimum(gray_luma, np.minimum(g, r))

    normalized = _paper_normalize(gray)
    normalized = cv2.bilateralFilter(normalized, 5, 24, 24)

    target = cv2.resize(normalized, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_LANCZOS4)
    # Deconvolutie usoara/unsharp dupa marire: separa trasaturile apropiate.
    smooth = cv2.GaussianBlur(target, (0, 0), 1.15)
    sharpened = cv2.addWeighted(target, 1.72, smooth, -0.72, 0)

    window = _odd(19.0 * scale, 41)
    local_ink = _sauvola(sharpened, window, sensitivity)

    # Recuperare sensibila numai in interiorul randurilor confirmate. Marginile
    # curbe ale paginii fac ultimele litere ale fiecarui rand mult mai palide;
    # un al doilea prag le vede, iar masca de context il impiedica sa transforme
    # petele din spatiile goale in text.
    recovery_ink = _sauvola(sharpened, window, max(0.06, sensitivity - 0.08))
    line_support = cv2.dilate(
        local_ink,
        cv2.getStructuringElement(
            cv2.MORPH_RECT, (_odd(14.0 * scale, 31), _odd(1.7 * scale, 5))
        ),
    )
    local_ink = np.maximum(local_ink, recovery_ink & line_support)
    # Completeaza numai nucleele foarte intunecate pe care pragul local le-ar rata.
    dark_core = (sharpened < 112).astype(np.uint8)
    ink = np.maximum(local_ink, dark_core)

    # Inchide fisuri de un pixel fara dilatare generala a literelor.
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))

    # Elimina numai particulele de un pixel; punctele, diacriticele si virgulele
    # reale au mai multi pixeli la scara 3x.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros(count, np.uint8)
    if count > 1:
        keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= 3).astype(np.uint8)
    return (255 - keep[labels] * 255).astype(np.uint8)


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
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
    parser = argparse.ArgumentParser(description="V8: restaurare 3x pentru text mic")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scale", type=float, default=3.0)
    parser.add_argument("--sensitivity", type=float, default=0.16)
    args = parser.parse_args()
    files = ([args.input] if args.input.is_file() else
             sorted(p for p in args.input.iterdir() if p.suffix.lower() in EXTENSIONS))
    output_file = args.input.is_file() and args.output.suffix.lower() in EXTENSIONS
    for index, source in enumerate(files, 1):
        destination = args.output if output_file else args.output / f"{source.stem}_V8.png"
        result = process(read_image(source), args.scale, args.sensitivity)
        write_png(destination.with_suffix(".png"), result)
        print(f"[{index}/{len(files)}] {source.name} -> {destination.with_suffix('.png').name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
