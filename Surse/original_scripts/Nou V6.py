"""Nou V6 - supersampling, deconvolutie si fuziune optionala a perechilor.

V6 produce implicit imagini la 1.8x. Nu face doar resize: separarea cernelii si
refacerea contururilor se executa la rezolutia marita. Fuziunea a doua fotografii
ale aceleiasi pagini este disponibila explicit cu --use-pairs.
"""
from __future__ import annotations

import argparse
import importlib.util
import re
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "text_filter_app" / "TEST"
DEFAULT_OUTPUT = DEFAULT_INPUT / "Output_V6"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Nu pot incarca {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V2 = _load("_nou_v2_for_v6", Path(__file__).with_name("Nou V2.py"))
V5 = _load("_nou_v5_for_v6", Path(__file__).with_name("Nou V5.py"))


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Nu pot citi: {path}")
    return image


def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError(f"Nu pot salva: {path}")
    data.tofile(str(path))


def richardson_lucy(response: np.ndarray, sigma: float = 1.0, iterations: int = 5) -> np.ndarray:
    observed = np.maximum(response.astype(np.float32), 0.0)
    estimate = observed.copy()
    temporary = np.empty_like(estimate)
    for _ in range(iterations):
        cv2.GaussianBlur(estimate, (0, 0), sigma, dst=temporary, borderType=cv2.BORDER_REFLECT)
        np.divide(observed, np.maximum(temporary, 1e-3), out=temporary)
        cv2.GaussianBlur(temporary, (0, 0), sigma, dst=temporary, borderType=cv2.BORDER_REFLECT)
        estimate *= temporary
        np.clip(estimate, 0, 255, out=estimate)
    return estimate


def ink_response(image: np.ndarray) -> np.ndarray:
    """Raspuns luminos pentru cerneala neutra, cu petele colorate respinse."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    responses = []
    for channel in cv2.split(image):
        background = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, kernel)
        responses.append(cv2.subtract(background, channel))
    return np.minimum.reduce(responses)


def fast_illumination_normalize(image: np.ndarray) -> np.ndarray:
    """Normalizare rapida: estimeaza doar fundalul pe o copie la 1/4."""
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(16, w // 4), max(16, h // 4)),
                       interpolation=cv2.INTER_AREA)
    normalized = []
    for channel, small_channel in zip(cv2.split(image), cv2.split(small)):
        small_bg = cv2.GaussianBlur(small_channel, (0, 0), 14.0)
        background = cv2.resize(small_bg, (w, h), interpolation=cv2.INTER_LINEAR)
        normalized.append(cv2.divide(channel, np.maximum(background, 1), scale=255))
    return cv2.medianBlur(np.maximum.reduce(normalized), 3)


def local_threshold(response: np.ndarray, color_source: np.ndarray, scale: float) -> np.ndarray:
    mean, std = V5.local_stats(response.astype(np.uint8), max(3, int(round(51 * scale)) | 1))
    saturation = cv2.cvtColor(color_source, cv2.COLOR_BGR2HSV)[:, :, 1]
    floor = 18.0 if float(np.median(saturation)) >= 18.0 else 28.0
    mask = (
        (response > np.maximum(floor, mean + 0.62 * std))
        & (response > floor)
    ).astype(np.uint8)
    return mask


def single_masks(image: np.ndarray, scale: float,
                 need_clean_anchor: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intoarce (ancora stricta V2, baza completa, candidat deconvoluat)."""
    h, w = image.shape[:2]
    size = (int(round(w * scale)), int(round(h * scale)))
    response = ink_response(image)
    response = cv2.resize(response, size, interpolation=cv2.INTER_LANCZOS4)
    response = richardson_lucy(response, sigma=max(0.75, 0.58 * scale), iterations=5)
    candidate = local_threshold(response, image, scale)

    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    v2 = V2.proc_nou_v2(image) if need_clean_anchor else None
    if float(np.median(saturation)) >= 18.0:
        # Fotografiile color palide contin formule pe care pragul strict V2 le
        # poate pierde complet. V5 fara ingrosare este ancora mai completa.
        base = V5.process(image, thicken=0)
    else:
        if v2 is None:
            v2 = V2.proc_nou_v2(image)
        base = v2
    anchor = cv2.resize((base < 128).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    if v2 is None:
        clean_anchor = anchor.copy()
    else:
        clean_anchor = cv2.resize((v2 < 128).astype(np.uint8), size,
                                  interpolation=cv2.INTER_NEAREST)
    if float(np.median(saturation)) >= 18.0:
        # Mod formule mici: intensitatea normalizata este mai sensibila decat
        # black-hat la indici si exponenti foarte palizi. Extinderea urmareste
        # predominant orizontal formulele/randurile deja confirmate.
        normalized = fast_illumination_normalize(image)
        normalized = cv2.resize(normalized, size, interpolation=cv2.INTER_LANCZOS4)
        signal = 255.0 - normalized.astype(np.float32)
        blurred = cv2.GaussianBlur(signal, (0, 0), 1.0)
        signal = np.clip(signal + 0.9 * (signal - blurred), 0, 255)
        mean = cv2.boxFilter(signal, -1, (71, 71))
        square = cv2.boxFilter(signal * signal, -1, (71, 71))
        std = np.sqrt(np.maximum(square - mean * mean, 0))
        sensitive = ((signal > np.maximum(7.0, mean + 0.27 * std))
                     & (signal > 7.0)).astype(np.uint8)
        support = cv2.dilate(
            anchor,
            cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (max(31, int(55 * scale) | 1), max(5, int(7 * scale) | 1)),
            ),
        )
        sensitive &= support
        # Mult mai rapid decat connectedComponents pe ~26 milioane de pixeli:
        # medianBlur gaseste nucleele reale, apoi dilatarea readauga marginile
        # subtiri ale indicilor/exponentilor, dar nu si punctele izolate.
        cores = cv2.medianBlur(sensitive * 255, 3) > 0
        neighborhood = cv2.dilate(cores.astype(np.uint8),
                                  cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        sensitive &= neighborhood
        candidate |= sensitive
    else:
        support = cv2.dilate(
            anchor,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (max(3, int(7 * scale) | 1),) * 2),
        )
    candidate &= support
    return clean_anchor, anchor, candidate


def align_to(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Aliniere afină ECC; revine la resize simplu daca fotografiile difera prea mult."""
    h, w = reference.shape[:2]
    moving = cv2.resize(moving, (w, h), interpolation=cv2.INTER_LANCZOS4)
    factor = min(1.0, 900.0 / max(h, w))
    size = (max(32, int(w * factor)), max(32, int(h * factor)))
    ref = cv2.resize(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), size).astype(np.float32) / 255.0
    mov = cv2.resize(cv2.cvtColor(moving, cv2.COLOR_BGR2GRAY), size).astype(np.float32) / 255.0
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cv2.findTransformECC(ref, mov, warp, cv2.MOTION_AFFINE,
                             (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5))
        warp[:, 2] /= factor
        return cv2.warpAffine(moving, warp, (w, h),
                              flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
    except cv2.error:
        return moving


def process(image: np.ndarray, scale: float = 1.8, partner: np.ndarray | None = None) -> np.ndarray:
    clean_anchor, anchor, candidate = single_masks(
        image, scale, need_clean_anchor=partner is not None,
    )
    if partner is not None:
        partner = align_to(image, partner)
        clean2, anchor2, candidate2 = single_masks(partner, scale)
        tolerance = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        common_base = (anchor & cv2.dilate(anchor2, tolerance)) | (
            anchor2 & cv2.dilate(anchor, tolerance)
        )
        confirmed = (candidate & cv2.dilate(candidate2, tolerance)) | (
            candidate2 & cv2.dilate(candidate, tolerance)
        )
        # V2 ramane plasa de siguranta; completarile V5/V6 trebuie confirmate
        # spatial de cealalta fotografie, ceea ce elimina umbrele nerepetate.
        candidate = confirmed
        anchor = clean_anchor | (clean2 & cv2.dilate(clean_anchor, tolerance)) | common_base

    ink = anchor | candidate
    # Inchidere subpixelara: leaga taieturi de 1 px aparute prin deconvolutie.
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))
    return 255 - ink * 255


def page_key(path: Path) -> str | None:
    numbers = re.findall(r"(?<!\d)(\d{2,4})(?!\d)", path.stem)
    return str(int(numbers[-1])) if numbers else None


def find_partner(path: Path, files: list[Path]) -> Path | None:
    key = page_key(path)
    if key is None:
        return None
    candidates = [p for p in files if p != path and page_key(p) == key]
    return candidates[0] if len(candidates) == 1 else None


def main() -> int:
    parser = argparse.ArgumentParser(description="V6: clarificare reala la rezolutie marita")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scale", type=float, default=1.8, choices=(1.5, 1.8, 2.0))
    parser.add_argument("--use-pairs", action="store_true",
                        help="Experimental: aliniaza si combina imaginile aceleiasi pagini")
    args = parser.parse_args()
    files = ([args.input] if args.input.is_file() else
             sorted(p for p in args.input.iterdir() if p.suffix.lower() in EXTENSIONS))
    if not files:
        print("Nu am gasit imagini.")
        return 1
    output_file = args.input.is_file() and args.output.suffix.lower() in EXTENSIONS
    for index, path in enumerate(files, 1):
        partner_path = find_partner(path, files) if args.use_pairs else None
        partner = read_image(partner_path) if partner_path else None
        result = process(read_image(path), args.scale, partner)
        destination = args.output if output_file else args.output / f"{path.stem}_V6.png"
        write_png(destination.with_suffix(".png"), result)
        pair_note = f" + {partner_path.name}" if partner_path else ""
        print(f"[{index}/{len(files)}] {path.name}{pair_note} -> {destination.with_suffix('.png').name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
