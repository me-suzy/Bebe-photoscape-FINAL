"""Variante de test pentru eliminarea umbrelor si a textului dublu.

Fiecare varianta A-I pastreaza textul original ca pixeli; nu foloseste OCR si
nu rescrie cuvinte. I foloseste optional o a doua scanare foarte asemanatoare
din acelasi folder, daca aceasta este gasita cu incredere mare.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VARIANTS = tuple("ABCDEFGHI")
_SIGNATURE_CACHE: dict[Path, np.ndarray] = {}


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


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


def normalize_paper(gray: np.ndarray) -> np.ndarray:
    """Uniformizeaza hartia fara praguri dure."""
    background = cv2.GaussianBlur(gray, (0, 0), 55)
    normalized = cv2.divide(gray, np.maximum(background, 12), scale=252)
    return cv2.medianBlur(normalized, 3)


def remove_tiny_components(binary: np.ndarray, minimum_area: int = 5) -> np.ndarray:
    """Sterge numai punctele izolate; textul este negru in rezultat."""
    inverse = 255 - binary
    count, labels, stats, _ = cv2.connectedComponentsWithStats(inverse, connectivity=8)
    keep = np.zeros(count, dtype=np.uint8)
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= minimum_area).astype(np.uint8)
    return 255 - (keep[labels] * 255).astype(np.uint8)


def thicken_gently(binary: np.ndarray) -> np.ndarray:
    """Readuce grosimea textului negru, dupa respingerea umbrei."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.erode(binary, kernel, iterations=1)


def _sauvola_strict(gray: np.ndarray) -> np.ndarray:
    float_gray = gray.astype(np.float32)
    window = 35
    mean = cv2.blur(float_gray, (window, window))
    variance = np.maximum(cv2.blur(float_gray * float_gray, (window, window)) - mean * mean, 0)
    threshold = mean * (1 + 0.38 * (np.sqrt(variance) / 128.0 - 1))
    return remove_tiny_components(np.where(float_gray < threshold, 0, 255).astype(np.uint8), 6)


def _core_rebuild(gray: np.ndarray, core_threshold: int, support_threshold: int,
                  halo_size: int) -> np.ndarray:
    """Pastreaza marginile apropiate de nucleul intunecat al literei.

    Umbra decalata ramane in afara acestei vecinatati si este eliminata.
    """
    core = (gray < core_threshold).astype(np.uint8) * 255
    support = (gray < support_threshold).astype(np.uint8) * 255
    halo = cv2.dilate(
        core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo_size, halo_size))
    )
    result = np.where((support > 0) & (halo > 0), 0, 255).astype(np.uint8)
    return thicken_gently(remove_tiny_components(result, 5))


def _gray_dilate_then_threshold(gray: np.ndarray) -> np.ndarray:
    """Albeste umbrele foarte subtiri inainte de binarizare."""
    lightened = cv2.dilate(
        gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    result = np.where(lightened < 158, 0, 255).astype(np.uint8)
    return thicken_gently(remove_tiny_components(result, 5))


def _natural_reduce(gray: np.ndarray) -> np.ndarray:
    """Varianta E: pastreaza tonuri de gri, dar face albe umbrele palide."""
    levels = np.clip((gray.astype(np.float32) - 92.0) * 255.0 / 126.0, 0, 255)
    result = np.power(levels / 255.0, 1.45) * 255.0
    result = np.clip(result, 0, 255).astype(np.uint8)
    result[result > 225] = 255
    blurred = cv2.GaussianBlur(result, (0, 0), 0.75)
    return cv2.addWeighted(result, 1.45, blurred, -0.45, 0)


def _signature(gray: np.ndarray) -> np.ndarray:
    """Semnatura rapida pentru a separa o copie a aceleiasi pagini de alta pagina."""
    resized = cv2.resize(gray, (240, 340), interpolation=cv2.INTER_AREA)
    resized = cv2.GaussianBlur(resized, (0, 0), 1.2).astype(np.float32)
    return (resized - resized.mean()) / (resized.std() + 1e-6)


def _signature_for_path(path: Path) -> np.ndarray | None:
    cached = _SIGNATURE_CACHE.get(path)
    if cached is not None:
        return cached
    try:
        gray = to_gray(read_image(path))
    except Exception:
        return None
    cached = _signature(gray)
    _SIGNATURE_CACHE[path] = cached
    return cached


def find_matching_scan(source_path: Path, source_gray: np.ndarray) -> Path | None:
    """Gaseste doar o copie aproape identica a paginii, nu o pagina invecinata."""
    if not source_path.is_file():
        return None
    source_signature = _signature(source_gray)
    best_score = -1.0
    best_path: Path | None = None
    for candidate in source_path.parent.iterdir():
        if candidate == source_path or not candidate.is_file() or candidate.suffix.lower() not in EXTENSIONS:
            continue
        candidate_signature = _signature_for_path(candidate)
        if candidate_signature is None:
            continue
        score = float(np.mean(source_signature * candidate_signature))
        if score > best_score:
            best_score, best_path = score, candidate
    # Prag ridicat: in test, copia aceleiasi pagini a obtinut 0.919, iar alte
    # pagini au ramas sub 0.61. In lipsa unei copii, folosim varianta G.
    return best_path if best_score >= 0.84 else None


def _align_second_scan(reference: np.ndarray, second_path: Path) -> np.ndarray | None:
    try:
        second = to_gray(read_image(second_path))
        second = cv2.resize(second, (reference.shape[1], reference.shape[0]),
                            interpolation=cv2.INTER_LANCZOS4)
        template = cv2.GaussianBlur(reference, (0, 0), 1.2).astype(np.float32) / 255.0
        moving = cv2.GaussianBlur(second, (0, 0), 1.2).astype(np.float32) / 255.0
        warp = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 180, 1e-7)
        score, warp = cv2.findTransformECC(template, moving, warp, cv2.MOTION_AFFINE,
                                           criteria, None, 5)
        if score < 0.84:
            return None
        return cv2.warpAffine(
            second, warp, (reference.shape[1], reference.shape[0]),
            flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT, borderValue=255,
        )
    except cv2.error:
        return None


def _two_scan_fusion(gray: np.ndarray, source_path: Path | None) -> np.ndarray:
    """I: foloseste cerneala confirmata in doua capturi ale aceleiasi pagini."""
    if source_path is None:
        return _core_rebuild(gray, 112, 162, 3)
    pair = find_matching_scan(source_path, gray)
    if pair is None:
        return _core_rebuild(gray, 112, 162, 3)
    aligned = _align_second_scan(gray, pair)
    if aligned is None:
        return _core_rebuild(gray, 112, 162, 3)

    first = normalize_paper(gray)
    second = normalize_paper(aligned)
    confirmed = ((first < 150) & (second < 150)).astype(np.uint8) * 255
    dark_core = ((first < 95) | (second < 95)).astype(np.uint8) * 255
    mask = cv2.bitwise_or(confirmed, dark_core)
    mask = remove_tiny_components(255 - mask, 5)
    return thicken_gently(mask)


def process(image: np.ndarray, variant: str, source_path: Path | None = None) -> np.ndarray:
    """Aplica una dintre variantele A-I si returneaza imaginea finala."""
    variant = variant.upper()
    if variant not in VARIANTS:
        raise ValueError(f"Varianta necunoscuta: {variant}")
    gray = to_gray(image)
    normalized = normalize_paper(gray)

    if variant == "A":
        return thicken_gently(remove_tiny_components(
            np.where(normalized < 145, 0, 255).astype(np.uint8), 5
        ))
    if variant == "B":
        return _sauvola_strict(normalized)
    if variant == "C":
        return _core_rebuild(normalized, 132, 182, 5)
    if variant == "D":
        detail = cv2.morphologyEx(
            normalized, cv2.MORPH_BLACKHAT,
            cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31)),
        )
        return thicken_gently(remove_tiny_components(
            np.where(detail > 52, 0, 255).astype(np.uint8), 6
        ))
    if variant == "E":
        return _natural_reduce(normalized)
    if variant == "F":
        return _core_rebuild(normalized, 98, 145, 3)
    if variant == "G":
        return _core_rebuild(normalized, 112, 162, 3)
    if variant == "H":
        return _gray_dilate_then_threshold(normalized)
    return _two_scan_fusion(gray, source_path)


def main(default_variant: str | None = None) -> int:
    parser = argparse.ArgumentParser(description="Elimina umbre/text dublu: variante Umbra A-I")
    parser.add_argument("--input", type=Path, required=True, help="Fisier sau folder de imagini")
    parser.add_argument("--output", type=Path, required=True, help="Fisier PNG sau folder rezultat")
    parser.add_argument("--variant", choices=VARIANTS, default=default_variant)
    args = parser.parse_args()
    variant = (default_variant or args.variant or "A").upper()
    files = [args.input] if args.input.is_file() else sorted(
        path for path in args.input.iterdir() if path.suffix.lower() in EXTENSIONS
    )
    if not files:
        raise ValueError("Nu am gasit imagini de procesat.")
    for index, source in enumerate(files, 1):
        result = process(read_image(source), variant, source)
        destination = args.output if args.output.suffix else args.output / f"{source.stem}_Umbra_{variant}.png"
        write_png(destination, result)
        print(f"[{index}/{len(files)}] {source.name} -> {destination.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
