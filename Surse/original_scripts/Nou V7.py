"""Nou V7 - V6 + curatare contextuala pentru randuri si formule.

V7 pastreaza textul principal V6, dar elimina componentele mici izolate care nu
se afla intr-un rand/formula confirmata. Iesirea ramane binara si la 1.8x.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "text_filter_app" / "TEST"
DEFAULT_OUTPUT = DEFAULT_INPUT / "Output_V7"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _load_v6():
    path = Path(__file__).with_name("Nou V6.py")
    spec = importlib.util.spec_from_file_location("_nou_v6_for_v7", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Nu pot incarca {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V6 = _load_v6()


def _odd(value: float, minimum: int = 3) -> int:
    result = max(minimum, int(round(value)))
    return result if result % 2 else result + 1


def contextual_cleanup(v6_result: np.ndarray) -> np.ndarray:
    """Elimina praful izolat folosind geometria randurilor, nu doar aria."""
    gray = v6_result if v6_result.ndim == 2 else cv2.cvtColor(v6_result, cv2.COLOR_BGR2GRAY)
    ink = (gray < 128).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    if count <= 1:
        return 255 - ink * 255

    areas = stats[1:, cv2.CC_STAT_AREA]
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    widths = stats[1:, cv2.CC_STAT_WIDTH]
    glyph_like = (areas >= 18) & (areas <= 5000) & (heights >= 5) & (heights <= 160)
    if np.any(glyph_like):
        glyph_height = float(np.median(heights[glyph_like]))
        glyph_area = float(np.median(areas[glyph_like]))
    else:
        glyph_height, glyph_area = 22.0, 80.0

    # Ancore: litere/simboluri suficient de mari ca sa nu fie praf.
    anchor_min = max(14, int(0.20 * glyph_area))
    anchor_ids = np.where(
        (areas >= anchor_min) & (heights >= max(4, int(0.22 * glyph_height)))
        & (widths <= v6_result.shape[1] * 0.92)
    )[0] + 1
    anchor_lut = np.zeros(count, np.uint8)
    anchor_lut[anchor_ids] = 1
    anchors = anchor_lut[labels]

    # Uneste literele pe orizontala si extinde putin vertical pentru indici,
    # exponenti, puncte pe i/j si semne de punctuatie.
    line_width = _odd(glyph_height * 5.0, 31)
    lines = cv2.morphologyEx(
        anchors, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (line_width, 3)),
    )
    lines = cv2.dilate(
        lines,
        cv2.getStructuringElement(cv2.MORPH_RECT,
                                  (_odd(glyph_height * 1.2, 5),
                                   _odd(glyph_height * 1.05, 7))),
    )

    keep = np.zeros(count, np.uint8)
    tiny_limit = max(12, int(0.13 * glyph_area))
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area > tiny_limit:
            keep[index] = 1
            continue
        component = labels[y:y + h, x:x + w] == index
        in_text_context = np.any(lines[y:y + h, x:x + w][component] > 0)
        if in_text_context:
            keep[index] = 1

    cleaned = keep[labels]
    return 255 - cleaned * 255


def process_from_v6(v6_result: np.ndarray) -> np.ndarray:
    return contextual_cleanup(v6_result)


def process(image: np.ndarray, scale: float = 1.8) -> np.ndarray:
    return process_from_v6(V6.process(image, scale=scale, partner=None))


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
    parser = argparse.ArgumentParser(description="V7: V6 + curatare contextuala")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    files = ([args.input] if args.input.is_file() else
             sorted(p for p in args.input.iterdir() if p.suffix.lower() in EXTENSIONS))
    output_file = args.input.is_file() and args.output.suffix.lower() in EXTENSIONS
    for index, source in enumerate(files, 1):
        destination = args.output if output_file else args.output / f"{source.stem}_V7.png"
        result = process(read_image(source))
        write_png(destination.with_suffix(".png"), result)
        print(f"[{index}/{len(files)}] {source.name} -> {destination.with_suffix('.png').name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
