"""Nou V5 - curata scanuri/fotografii de carte: text negru pe alb.

Pastreaza literele palide prin hysteresis (miez sigur + contur slab conectat),
elimina umbrele pe mai multe scari si salveaza implicit PNG fara pierderi.

Exemple:
  python "Nou V5.py" --input "C:\\scanuri" --output "C:\\scanuri\\Output_V5"
  python "Nou V5.py" --input "pagina.jpg" --output "rezultat.png"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


DEFAULT_INPUT = Path(
    r"e:\Carte\BB\17 - Site Leadership\alte\Ionel Balauta\Aryeht\Task 1 - Traduce tot site-ul"
    r"\Doar Google Web\Andreea\Meditatii\2023\inchide textul la imagini"
    r"\Bebe-PhotoScape-Portable\text_filter_app\TEST"
)
DEFAULT_OUTPUT = DEFAULT_INPUT / "Output_V5"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Imaginea nu poate fi citita: {path}")
    return image


def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError(f"Imaginea nu poate fi codificata: {path}")
    data.tofile(str(path))


def illumination_normalize(image: np.ndarray) -> np.ndarray:
    """Suprima hartia colorata si umbrele, fara a uniformiza literele fine.

    Normalizarea se face pe fiecare canal. Maximul canalelor normalizate elimina
    petele colorate (o pata nu este intunecata identic in toate canalele), in
    timp ce cerneala neagra ramane vizibila in toate.
    """
    channels = cv2.split(image)
    scale_results: list[np.ndarray] = []
    for sigma in (24.0, 55.0, 110.0):
        normalized_channels = []
        for channel in channels:
            background = cv2.GaussianBlur(channel, (0, 0), sigma)
            background = np.maximum(background, 1)
            normalized_channels.append(cv2.divide(channel, background, scale=255))
        scale_results.append(np.maximum.reduce(normalized_channels))

    # Scara care albeste cel mai bine fiecare pixel este cea mai rezistenta la
    # valurile late, umbrele marginale si urmele colorate.
    normalized = np.maximum.reduce(scale_results)
    return cv2.medianBlur(normalized, 3)


def local_stats(gray: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, cv2.CV_32F, (window, window), normalize=True)
    mean_sq = cv2.boxFilter(g * g, cv2.CV_32F, (window, window), normalize=True)
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    return mean, std


def recover_faint_strokes(normalized: np.ndarray) -> np.ndarray:
    """Binarizare cu hysteresis: recupereaza numai slabiciunile legate de text."""
    g = normalized.astype(np.float32)
    strong_all = np.zeros_like(normalized, dtype=np.uint8)
    weak_all = np.zeros_like(normalized, dtype=np.uint8)

    # Doua ferestre: una pentru litere/formule, alta pentru randuri in zone cu val.
    for window in (35, 71):
        mean, std = local_stats(normalized, window)
        strong = (g < mean - np.maximum(7.0, 0.38 * std)) & (g < 238)
        weak = (g < mean - np.maximum(2.2, 0.10 * std)) & (g < 250)
        strong_all |= strong.astype(np.uint8)
        weak_all |= weak.astype(np.uint8)

    # Otsu adauga miezurile foarte sigure in zonele cu contrast neobisnuit.
    otsu_value, _ = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    strong_all |= (normalized < min(float(otsu_value), 225.0)).astype(np.uint8)

    # Propagarea limitata reface marginile/rupturile, fara a traversa pete mari.
    current = strong_all.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(5):
        grown = cv2.dilate(current, kernel, iterations=1) & weak_all
        updated = current | grown
        if np.array_equal(updated, current):
            break
        current = updated
    return current * 255


def letter_scale_blackhat(image: np.ndarray) -> np.ndarray:
    """Extrage obiecte de grosimea literelor, nu umbrele/valurile late.

    Minimul celor trei raspunsuri pastreaza cerneala neutra (neagra in toate
    canalele) si respinge mare parte din petele colorate. Pragul este mai
    permisiv pentru hartia bruna, unde contrastul real al cernelii este mic.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    responses = []
    for channel in cv2.split(image):
        closed = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, kernel)
        responses.append(cv2.subtract(closed, channel))
    response = np.minimum.reduce(responses)
    response = cv2.GaussianBlur(response, (3, 3), 0)

    mean, std = local_stats(response, 51)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    median_saturation = float(np.median(hsv[:, :, 1]))
    absolute_floor = 20.0 if median_saturation >= 18.0 else 30.0
    ink = (
        (response.astype(np.float32) > np.maximum(absolute_floor, mean + 0.65 * std))
        & (response > absolute_floor)
    ).astype(np.uint8) * 255
    return ink


def remove_isolated_dust(mask: np.ndarray) -> np.ndarray:
    """Elimina doar praful cert; nu sterge puncte, diacritice sau semne matematice."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros(count, dtype=np.uint8)
    h, w = mask.shape
    for idx in range(1, count):
        x, y, cw, ch, area = stats[idx]
        # 1-2 pixeli sunt zgomot la rezolutiile testate. Componentele mici dar
        # reale (punct, virgula, accent) au de regula minimum 3 pixeli.
        is_shadow_streak = cw > max(180, int(w * 0.07)) and ch < 22
        if (area >= 3 and cw <= int(w * 0.95) and ch <= int(h * 0.95)
                and not is_shadow_streak):
            keep[idx] = 1
    return keep[labels] * 255


def thicken_fragile_text(mask: np.ndarray, amount: int = 1) -> np.ndarray:
    """Ingroasa controlat numai marginile; amount=0 dezactiveaza."""
    if amount <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    return cv2.dilate(mask, kernel, iterations=amount)


def process(image: np.ndarray, thicken: int = 1) -> np.ndarray:
    # Black-hat la scara literei este filtrul principal. Spre deosebire de un
    # prag simplu, el nu transforma fiecare margine a unei umbre intr-o dunga.
    ink = letter_scale_blackhat(image)
    ink = remove_isolated_dust(ink)
    ink = thicken_fragile_text(ink, thicken)
    return 255 - ink  # alb 255 perfect, cerneala 0 perfect


def collect_files(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    return sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def main() -> int:
    parser = argparse.ArgumentParser(description="Curata scanuri: text negru perfect pe alb perfect.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Imagine sau dosar de intrare")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Fisier sau dosar de iesire")
    parser.add_argument("--thicken", type=int, choices=(0, 1, 2), default=1, help="Ingroasare text (implicit 1)")
    args = parser.parse_args()

    files = collect_files(args.input)
    if not files:
        print(f"Nu am gasit imagini in: {args.input}")
        return 1
    output_is_file = len(files) == 1 and args.output.suffix.lower() in EXTENSIONS
    print(f"Procesez {len(files)} imagini...")
    for number, source in enumerate(files, 1):
        destination = args.output if output_is_file else args.output / f"{source.stem}_V5.png"
        result = process(read_image(source), args.thicken)
        write_png(destination.with_suffix(".png"), result)
        black_ratio = float(np.mean(result == 0)) * 100.0
        print(f"[{number}/{len(files)}] {source.name} -> {destination.with_suffix('.png').name} (negru {black_ratio:.2f}%)")
    print(f"Gata. Iesire: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
