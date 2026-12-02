"""Nou V9 - fotografie de carte -> pagini separate, drepte, marite si curatate.

V8 marea de 3x, dar litera PAREA la fel de mica: fotografia contine doua pagini
plus maini, masa si margini albe, asa ca textul ramane o farama din cadru. V9
scoate cate o imagine PE PAGINA, indreapta randurile si taie marginile, deci la
aceeasi latime de ecran litera apare de circa 3 ori mai mare.

Lantul:
  1. IZOLAREA HARTIEI  - dupa culoare (saturatie mica + luminozitate mare);
     mainile si masa cad. Exteriorul e umplut cu tonul hartiei INAINTE de
     normalizare, altfel apare inel negru pe contur.
  2. NORMALIZARE       - inchidere morfologica mai mare decat inaltimea textului
     da fundalul hartiei; impartirea scoate umbrele si ingalbenirea.
  3. TAIEREA COTORULUI - miezul intunecat al umbrei centrale separa paginile.
  4. INDREPTARE        - rotatie globala (profil de proiectie) urmata de dewarp
     pe coloane, care scoate arcuirea randurilor de langa indoitura.
  5. DECUPARE          - la caseta blocului de text, cu o margine mica.
  6. SUPERSAMPLING     - MARESTE de 4x, clarifica la scara aceea, apoi coboara
     la 3x. Coborarea cu INTER_AREA da margini netede in loc de pixeli duri.
  7. IESIRE GRI        - deblurare in doua raze + contrast local + niveluri.
     NU binarizeaza: fotografiile sunt usor defocalizate, iar un prag taie exact
     gradientele de gri dupa care ochiul recunoaste litera. Cu --binary se poate
     cere totusi alb-negru (Sauvola), util pe scanari clare.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "text_filter_app" / "TEST"
DEFAULT_OUTPUT = DEFAULT_INPUT / "Output_V9"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _odd(value: float, minimum: int = 3) -> int:
    value = max(minimum, int(round(value)))
    return value if value % 2 else value + 1


# --------------------------------------------------------------------------
# 1. Izolarea hartiei
# --------------------------------------------------------------------------
def page_mask(image: np.ndarray, min_area_ratio: float = 0.05,
              erode_ratio: float = 0.012) -> np.ndarray:
    """Hartia: saturatie mica + valoare mare. Mainile (piele) si masa cad."""
    if image.ndim == 2:
        return np.full(image.shape[:2], 255, np.uint8)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation, value = hsv[:, :, 1], hsv[:, :, 2]
    mask = ((saturation < 75) & (value > 105)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)

    height, width = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    filled = np.zeros_like(mask)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= min_area_ratio * height * width:
            component = (labels == index).astype(np.uint8) * 255
            contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    if not filled.any():
        return np.full_like(mask, 255)
    erode = _odd(min(height, width) * erode_ratio, 5)
    return cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode, erode)))


def usable_mask(paper: np.ndarray, background: np.ndarray, min_background: int,
                min_area_ratio: float = 0.02) -> np.ndarray:
    """Hartie SI fundal destul de luminos: taie umbrele adanci de la indoitura."""
    mask = ((paper > 0) & (background > min_background)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    height, width = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    kept = np.zeros_like(mask)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= min_area_ratio * height * width:
            kept[labels == index] = 255
    return kept if kept.any() else mask


# --------------------------------------------------------------------------
# 2. Normalizare
# --------------------------------------------------------------------------
def paper_background(gray: np.ndarray, kernel_ratio: float = 0.025) -> np.ndarray:
    kernel = _odd(min(gray.shape[:2]) * kernel_ratio, 31)
    background = cv2.morphologyEx(
        gray, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel)))
    return np.maximum(background, 8)


# --------------------------------------------------------------------------
# 3. Taierea cotorului
# --------------------------------------------------------------------------
def find_gutter(background: np.ndarray, usable: np.ndarray) -> tuple[int, int] | None:
    """Banda intunecata a cotorului (start, end). None daca nu exista cotor.

    Nu intoarce o singura coloana, ci toata valea de umbra: altfel bara neagra
    de langa indoitura ramane lipita de pagina din dreapta.
    """
    height, width = background.shape
    left, right = int(0.30 * width), int(0.70 * width)
    profile = background[:, left:right].astype(np.float32).mean(axis=0)
    profile = cv2.GaussianBlur(profile.reshape(-1, 1), (1, 31), 0).ravel()
    page_level = (float(np.median(background[usable > 0]))
                  if (usable > 0).any() else float(np.median(background)))
    if profile.min() > 0.86 * page_level:
        return None                       # o singura pagina in cadru

    centre = int(np.argmin(profile))
    limit = 0.80 * page_level             # doar miezul intunecat al umbrei
    span = max(6, int(0.012 * width))     # si cel mult ~1% din latime de fiecare parte
    start = centre
    while start > 0 and profile[start] < limit and centre - start < span:
        start -= 1
    end = centre
    while end < len(profile) - 1 and profile[end] < limit and end - centre < span:
        end += 1
    return left + start, left + end


# --------------------------------------------------------------------------
# 4. Indreptarea randurilor
# --------------------------------------------------------------------------
def estimate_skew(gray: np.ndarray, limit: float = 8.0, step: float = 0.25) -> float:
    """Unghiul care face profilul de proiectie orizontala cel mai 'dintat'."""
    scale = 700.0 / max(gray.shape[1], 1)
    small = cv2.resize(gray, None, fx=min(1.0, scale), fy=min(1.0, scale),
                       interpolation=cv2.INTER_AREA)
    # Pragul se calculeaza DOAR pe pixelii care nu sunt hartie goala; altfel, pe o
    # pagina aproape alba, percentila cade in alb si "cerneala" devine toata pagina.
    body = small[small < 245]
    if body.size < 200:
        return 0.0
    level, _ = cv2.threshold(body.reshape(-1, 1), 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = (small < level).astype(np.float32)
    if ink.sum() < 50:
        return 0.0
    height, width = ink.shape
    centre = (width / 2.0, height / 2.0)
    best_angle, best_score = 0.0, -1.0
    angle = -limit
    while angle <= limit + 1e-9:
        matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
        rotated = cv2.warpAffine(ink, matrix, (width, height), flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        profile = rotated.sum(axis=1)
        score = float(((profile[1:] - profile[:-1]) ** 2).sum())
        if score > best_score:
            best_score, best_angle = score, angle
        angle += step
    return best_angle


def dewarp_columns(page: np.ndarray, strips: int = 28, limit: int = 34):
    """Indreapta randurile CURBATE (pagina ridicata langa cotor).

    Rotatia globala nu ajunge cand randurile sunt arcuite: sus se inclina mult,
    jos aproape deloc. Modelam distorsiunea ca o deplasare verticala s(x) - buna
    aproximare pentru o pagina indoita cilindric - si o estimam corelan   d
    profilul de proiectie al fiecarei fasii verticale cu al vecinei.
    Intoarce harta de deplasare pe coloane (sau None daca nu se poate estima).
    """
    height, width = page.shape
    if width < strips * 8 or height < 80:
        return None
    body = page[page < 245]
    if body.size < 500:
        return None
    level, _ = cv2.threshold(body.reshape(-1, 1), 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = (page < level).astype(np.float32)

    edges = np.linspace(0, width, strips + 1).astype(int)
    profiles = []
    for index in range(strips):
        chunk = ink[:, edges[index]:edges[index + 1]]
        profile = chunk.sum(axis=1)
        profile -= profile.mean()
        profiles.append(profile)

    shifts = [0.0]
    for index in range(1, strips):
        previous, current = profiles[index - 1], profiles[index]
        if previous.std() < 1e-3 or current.std() < 1e-3:
            shifts.append(shifts[-1])
            continue
        best_delta, best_score = 0, -1e18
        for delta in range(-limit, limit + 1):
            shifted = np.roll(current, -delta)
            score = float(np.dot(previous, shifted))
            if score > best_score:
                best_score, best_delta = score, delta
        shifts.append(shifts[-1] + best_delta)

    shifts = np.asarray(shifts, np.float64)
    centres = (edges[:-1] + edges[1:]) / 2.0

    # Regularizare: o pagina indoita cilindric da o curba lina, deci potrivim o
    # parabola. Fara ea, micile erori de corelatie se aduna si pagina iese
    # "evantai" - exact defectul vazut la fotografiile cu pagina ridicata.
    coefficients = np.polyfit(centres, shifts, 2)
    fitted = np.polyval(coefficients, centres)
    residual = float(np.abs(shifts - fitted).mean())
    if residual > 6.0:                    # estimare nesigura: mai bine deloc
        return None

    fitted -= fitted.mean()
    if np.abs(fitted).max() < 1.0:
        return None
    dense = np.polyval(coefficients, np.arange(width, dtype=np.float64))
    dense -= dense.mean()
    return np.clip(dense, -limit * 2, limit * 2).astype(np.float32)


def apply_dewarp(image: np.ndarray, shift: np.ndarray, border: int) -> np.ndarray:
    height, width = image.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32),
                                 np.arange(height, dtype=np.float32))
    grid_y = grid_y + shift[None, :]
    return cv2.remap(image, grid_x, grid_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def rotate_keep(image: np.ndarray, angle: float, border: int) -> np.ndarray:
    if abs(angle) < 0.05:
        return image
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    return cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


# --------------------------------------------------------------------------
# 5. Binarizare
# --------------------------------------------------------------------------
def _sauvola(gray: np.ndarray, window: int, k: float) -> np.ndarray:
    source = gray.astype(np.float32)
    mean = cv2.boxFilter(source, -1, (window, window), normalize=True,
                         borderType=cv2.BORDER_REPLICATE)
    square_mean = cv2.boxFilter(source * source, -1, (window, window),
                                normalize=True, borderType=cv2.BORDER_REPLICATE)
    deviation = np.sqrt(np.maximum(square_mean - mean * mean, 0.0))
    threshold = mean * (1.0 + k * (deviation / 128.0 - 1.0))
    return (source < threshold).astype(np.uint8)


def _reopen_counters(ink: np.ndarray, max_hole: int) -> np.ndarray:
    """Redeschide ochiurile mici de alb astupate accidental (a, e, o, bucle)."""
    holes = (ink == 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes, 4)
    if count <= 1:
        return ink
    areas = stats[:, cv2.CC_STAT_AREA]
    background_label = 1 + int(np.argmax(areas[1:]))
    reopen = (areas >= 2) & (areas <= max_hole)
    reopen[0] = False
    reopen[background_label] = False
    result = ink.copy()
    result[reopen[labels]] = 0
    return result


def binarize(normalized: np.ndarray, scale: float, sensitivity: float,
             adaptive_core: bool = True, core_percentile: float = 1.2,
             reopen: bool = True, despeckle: int = 3) -> np.ndarray:
    smooth = cv2.GaussianBlur(normalized, (0, 0), 1.15)
    sharpened = cv2.addWeighted(normalized, 1.72, smooth, -0.72, 0)

    window = _odd(19.0 * scale, 41)
    ink = _sauvola(sharpened, window, sensitivity)
    recovery = _sauvola(sharpened, window, max(0.06, sensitivity - 0.08))
    line_support = cv2.dilate(
        ink, cv2.getStructuringElement(
            cv2.MORPH_RECT, (_odd(14.0 * scale, 31), _odd(1.7 * scale, 5))))
    ink = np.maximum(ink, recovery & line_support)

    if adaptive_core:
        level = float(np.percentile(sharpened[::4, ::4], core_percentile))
        ink = np.maximum(ink, (sharpened <= min(level, 110.0)).astype(np.uint8))

    if despeckle > 1:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
        keep = np.zeros(count, np.uint8)
        if count > 1:
            keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= despeckle).astype(np.uint8)
        ink = keep[labels].astype(np.uint8)

    if reopen:
        ink = _reopen_counters(ink, max_hole=int(round(2.2 * scale * scale)))
    return (255 - ink * 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Procesarea unei pagini deja decupate din cadru
# --------------------------------------------------------------------------
def _text_bbox(normalized: np.ndarray, usable: np.ndarray) -> tuple[int, int, int, int]:
    """Caseta blocului de text (ignora firimiturile de pe margine)."""
    rough = ((normalized < 190) & (usable > 0)).astype(np.uint8)
    rough = cv2.morphologyEx(rough, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (25, 9)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(rough, 8)
    if count <= 1:
        ys, xs = np.where(usable > 0)
        if len(xs) == 0:
            h, w = normalized.shape
            return 0, 0, w, h
        return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.where(areas >= max(60, 0.00004 * normalized.size))[0]
    if keep.size == 0:
        keep = np.array([1 + int(np.argmax(areas))])
    x0 = int(stats[keep, cv2.CC_STAT_LEFT].min())
    y0 = int(stats[keep, cv2.CC_STAT_TOP].min())
    x1 = int((stats[keep, cv2.CC_STAT_LEFT] + stats[keep, cv2.CC_STAT_WIDTH]).max())
    y1 = int((stats[keep, cv2.CC_STAT_TOP] + stats[keep, cv2.CC_STAT_HEIGHT]).max())
    return x0, y0, x1, y1


def enhance_gray(normalized: np.ndarray, zoom: float, final: float,
                 black_point: int = 70, white_point: int = 205,
                 gamma: float = 0.75) -> np.ndarray:
    """Varianta GRI: mareste, clarifica, coboara partial. NU binarizeaza.

    Pe fotografii usor defocalizate binarizarea strica lizibilitatea: taie exact
    gradientele de gri dupa care ochiul recunoaste litera, iar semnele apropiate
    se contopesc intr-o pata. Aici pastram tonurile si doar le intarim.
    """
    big = cv2.resize(normalized, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LANCZOS4)

    # Deblurare in doua raze: una larga pentru forma literei, una fina pentru muchii.
    wide = cv2.GaussianBlur(big, (0, 0), 1.1 * zoom / 2.0)
    big = cv2.addWeighted(big, 1.85, wide, -0.85, 0)
    fine = cv2.GaussianBlur(big, (0, 0), 0.5 * zoom / 2.0)
    big = cv2.addWeighted(big, 1.35, fine, -0.35, 0)

    # Contrast local moderat: scoate textul palid fara sa scoata si fantoma verso.
    big = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(16, 16)).apply(big)

    # Niveluri: cerneala spre negru, hartia spre alb pur, midtonurile pastrate.
    values = np.arange(256, dtype=np.float32)
    values = np.clip((values - black_point) / float(white_point - black_point), 0, 1)
    table = np.clip(np.power(values, 1.0 / gamma) * 255.0, 0, 255).astype(np.uint8)
    big = cv2.LUT(big, table)

    ratio = final / zoom
    out = cv2.resize(big, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    micro = cv2.GaussianBlur(out, (0, 0), 0.6)
    return cv2.addWeighted(out, 1.3, micro, -0.3, 0)


def supersample(normalized: np.ndarray, zoom: float, final: float,
                sensitivity: float, contrast: bool = True) -> np.ndarray:
    """Nucleul V9: MARESTE -> curata la scara mare -> readuce partial inapoi.

    Binarizarea la 4x prinde trasaturi pe care la 1x le-ar rata, iar coborarea
    la 2x cu INTER_AREA transforma pixelii duri in tonuri intermediare: literele
    capata margini netede si raman mai mari decat in fotografie.
    """
    big = cv2.resize(normalized, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LANCZOS4)
    ink = binarize(big, zoom, sensitivity)
    ratio = final / zoom
    out = cv2.resize(ink, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    if contrast:
        # Adanceste negrul si albeste hartia, pastrand antialiasingul de la margini.
        table = np.clip((np.arange(256, dtype=np.float32) - 40.0) * (255.0 / 175.0), 0, 255)
        out = cv2.LUT(out, table.astype(np.uint8))
    return out


def _crop_to_text(page: np.ndarray, usable: np.ndarray, margin_ratio: float):
    x0, y0, x1, y1 = _text_bbox(page, usable)
    if x1 - x0 < 40 or y1 - y0 < 40:
        return None, None
    margin = int(round(margin_ratio * max(x1 - x0, y1 - y0)))
    height, width = page.shape
    x0 = max(0, x0 - margin); y0 = max(0, y0 - margin)
    x1 = min(width, x1 + margin); y1 = min(height, y1 + margin)
    return page[y0:y1, x0:x1], usable[y0:y1, x0:x1]


def _finish_page(normalized: np.ndarray, usable: np.ndarray, zoom: float, final: float,
                 sensitivity: float, deskew: bool, dewarp: bool, crop: bool,
                 margin_ratio: float, binary: bool) -> np.ndarray | None:
    """Decupeaza grosier -> indreapta -> decupeaza fin -> supersampling.

    Ordinea conteaza: unghiul se masoara DUPA ce marginile albe si umbra
    cotorului au fost scoase, altfel estimarea e trasa de ele si iese prea mica.
    """
    page = np.where(usable > 0, normalized, 255).astype(np.uint8)

    if crop:
        page, usable = _crop_to_text(page, usable, margin_ratio * 2)
        if page is None:
            return None

    if deskew:
        angle = estimate_skew(page)
        if abs(angle) >= 0.05:
            page = rotate_keep(page, angle, 255)
            usable = rotate_keep(usable, angle, 0)
        shift = dewarp_columns(page) if dewarp else None
        if shift is not None:
            page = apply_dewarp(page, shift, 255)
            usable = apply_dewarp(usable, shift, 0)
        if crop:
            page, usable = _crop_to_text(page, usable, margin_ratio)
            if page is None:
                return None

    out = (supersample(page, zoom, final, sensitivity) if binary
           else enhance_gray(page, zoom, final))
    mask = cv2.resize(usable, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST)
    out[mask == 0] = 255
    return out


# --------------------------------------------------------------------------
# Punctul de intrare
# --------------------------------------------------------------------------
def process(image: np.ndarray, zoom: float = 4.0, final: float = 3.0,
            sensitivity: float = 0.20, split: bool = True, deskew: bool = True,
            dewarp: bool = True, crop: bool = True, min_background: int = 95,
            margin_ratio: float = 0.02, binary: bool = False) -> list[np.ndarray]:
    """Intoarce lista de pagini gata de citit (una, sau doua daca split=True)."""
    if image.ndim == 2:
        gray, colour = image, None
    else:
        blue, green, red = cv2.split(image)
        gray = np.minimum(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), np.minimum(green, red))
        colour = image

    if colour is not None:
        paper = page_mask(colour)
        inside = paper > 0
        fill = int(np.median(gray[inside])) if inside.any() else 220
        gray = np.where(inside, gray, fill).astype(np.uint8)
    else:
        paper = np.full(gray.shape, 255, np.uint8)

    background = paper_background(gray)
    normalized = cv2.divide(gray, background, scale=255)
    normalized = cv2.normalize(normalized, None, 0, 255, cv2.NORM_MINMAX)
    normalized = cv2.bilateralFilter(normalized, 5, 24, 24)
    usable = usable_mask(paper, background, min_background)

    band = find_gutter(background, usable) if split else None
    width = normalized.shape[1]
    cuts = [(0, width)] if band is None else [(0, band[0]), (band[1], width)]

    pages = []
    for x0, x1 in cuts:
        page = _finish_page(normalized[:, x0:x1], usable[:, x0:x1], zoom, final,
                            sensitivity, deskew, dewarp, crop, margin_ratio, binary)
        if page is not None:
            pages.append(page)
    return pages or [(supersample(normalized, zoom, final, sensitivity) if binary
                      else enhance_gray(normalized, zoom, final))]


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
    parser = argparse.ArgumentParser(
        description="V9: zoom -> curatare la scara mare -> revenire partiala")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--zoom", type=float, default=4.0,
                        help="marirea la care se face curatarea")
    parser.add_argument("--final", type=float, default=3.0,
                        help="marimea finala fata de fotografie (3.0 = triplu)")
    parser.add_argument("--sensitivity", type=float, default=0.20)
    parser.add_argument("--no-split", action="store_true", help="nu taia la cotor")
    parser.add_argument("--no-deskew", action="store_true", help="nu roti pagina")
    parser.add_argument("--no-dewarp", action="store_true",
                        help="nu indrepta arcuirea randurilor (foloseste daca iese strambat)")
    parser.add_argument("--no-crop", action="store_true", help="nu taia marginile albe")
    parser.add_argument("--min-background", type=int, default=95)
    parser.add_argument("--binary", action="store_true",
                        help="iesire alb-negru (Sauvola). Implicit: gri, mai lizibil pe foto neclare")
    args = parser.parse_args()

    files = ([args.input] if args.input.is_file() else
             sorted(p for p in args.input.iterdir() if p.suffix.lower() in EXTENSIONS))
    for index, source in enumerate(files, 1):
        pages = process(read_image(source), args.zoom, args.final, args.sensitivity,
                        split=not args.no_split, deskew=not args.no_deskew,
                        dewarp=not args.no_dewarp,
                        crop=not args.no_crop, min_background=args.min_background,
                        binary=args.binary)
        for number, page in enumerate(pages, 1):
            suffix = f"_V9_p{number}" if len(pages) > 1 else "_V9"
            write_png(args.output / f"{source.stem}{suffix}.png", page)
        print(f"[{index}/{len(files)}] {source.name} -> {len(pages)} pagina(i) "
              f"{pages[0].shape[1]}x{pages[0].shape[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
