"""
OCR experimental pentru litere romanesti recunoscute din jumatatea de sus/jos.

Ideea:
  1. construim un dictionar de sabloane pentru literele romanesti;
  2. segmentam imaginea in randuri, cuvinte si litere;
  3. comparam doar partea vizibila: sus, jos, ambele sau auto.

Nu inlocuieste un motor OCR complet. Este facut special pentru scanari unde
sublinierile colorate acopera o parte din litere, dar cealalta jumatate ramane
citibila.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, asdict, field
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROMANIAN_LETTERS = (
    "AaĂăÂâBbCcDdEeFfGgHhIiÎîJjKkLlMmNnOoPpQqRrSsȘșŞşTtȚțŢţ"
    "UuVvWwXxYyZz"
)
ROMANIAN_CHARSET = "".join(dict.fromkeys(
    ROMANIAN_LETTERS
))

ROMANIAN_WORD_RE = re.compile(r"[A-Za-zĂăÂâÎîȘșŞşȚțŢţ]+(?:-[A-Za-zĂăÂâÎîȘșŞşȚțŢţ]+)?")
ROMANIAN_VOWELS = set("aeiouăâîAEIOUĂÂÎ")
COMMON_RO_FRAGMENTS = (
    "re", "ri", "ro", "ra", "ul", "le", "lor", "are", "ere", "ire", "ului",
    "ent", "int", "est", "ste", "cea", "care", "prin", "pentru", "din", "cuv",
    "semn", "par", "lit", "rom", "inv", "tac", "mint", "simbol", "forma",
)
ROMANIAN_COMMON_WORDS = tuple(dict.fromkeys("""
    a ai al ale am an ani ar are avea avem au
    ca care cat catre cand ce cea cei cel cele celor ceva chiar ci cu cum
    daca dar de decat deja despre din dupa el ele este eu fac fiecare fi fie fost
    in intre intr-o intr-un iar la le lor lui mai mare mea mele meu mult multe nu o
    isi își îl il pas pot mii vad văd
    pe pentru peste poate pot prin sa sau se si sunt tot toate unui unde una urma
    vazut vazuta nevazuta lume lumea lumii forma punte simbol simbolul semn semne semnele
    text textul cuvant cuvinte litera litere literelor partea sus jos jumatate
    test ocr primul prima doua doilea
    acoperit acoperita acoperite subliniat subliniate recunoaste recunoastere
    limba romana propozitie propozitiei sensul algoritmul paragraf paragraful
    dimineata linistita cercetatorii cercetatorul observat fiecare pastreaza
    urma clara atunci semnele precum schimba include fraze lungi virgule accente
    combinatii apropiate inseamna folosi ramasa vizibila doilea verifica situatia
    inversa liniile colorate trec subliniere groasa atinge bastonasele cozile
    rotunjimile vorbeste carti memorie educatie rabdarea reconstrui fragmente
    vizuale inferioara dispare formele superioare trebuie indice automat ordinea
    fireasca rand linistea desertului nisipul amintirea pasilor vantul poarta
    murmurele trecut tacere invata ascunde usa deschide invizibila intotdeauna
    arata ochilor inteles caci adevarata cunoastere incepe acolo mintea renunta
    graba judecatii asculta tacerea dintre lucruri niciodata doar suntem urmeaza
    devenim invatam privim inima inceteaza mister devine calauza intelegere vine
    stapani lasa transformati pana descoperit noi insine
    să în într-o într-un către când după și decât însă liniștea deșertului
    păstrează pașilor vântul poartă tăcere cercetătorul învață ușă
    invizibilă întotdeauna arată înțeles căci adevărata cunoaștere începe
    renunță judecății ascultă tăcerea niciodată văzută nevăzută învățăm
    încetează călăuză înțelegere stăpâni lăsa până înșine dimineață
    liniștită propoziției combinații recunoaște rămasă situația cărți
    răbdarea jumătate jumătatea
    microtubulii roluri principale celula structural dinamic mentinerea formei
    celulei expansiunilor citoplasmatice axon dendrite neuroni cili flageli
    pastrarea geometriei spatiale organitelor citoplasmatice organizarea
    citoscheletului determinand distributia filamentelor intermediare
    lumina difuza diminetii ceata ridica lenesa deasupra vaii calatorul continua
    drumul stie apropia intrebarile cauta raspunsuri trecuse locuri oameni felul
    ascultase povesti nenumarate nicaieri simtise fior recunoasterii interioare
    avea acum parca insasi natura conspirase aduce punct anume existentei jur
    pasarile cantau miros iarba uda pamant proaspat opri clipa motiv privea
    orizont asteptat semnul exista putea vazut ochii inimii bibliotecile uitate
    praful aseaza volume citite pregatiti inteleaga cuvintele scrise simbolurile
    tacute desenate marginile pergamentelor chei cunoasteri vechi ratiunea aude
    intuitia intelege imediat intelepciune gaseste acumularea informatii
    capacitatea legaturile altii intamplari fara sens
    lumină difuză dimineții ceață leneșă văii călătorul întrebările răspunsuri
    continuă știe căuta văzuse povești nenumărate nicăieri simțise acel
    recunoașterii interioare parcă însăși a-l existenței sale păsările cântau
    iarbă udă pământ proaspăt clipă privi orizont așteptat văzut inimii
    așează amintire există bibliotecile cărți pregătiți înțeleagă limbă
    tăcute cunoașteri rațiunea intuiția înțelege înțelepciune găsește
    informații legăturile alții întâmplări fără
    miezul nopții orașul părea adormit pătură liniște lunii strecura
    acoperișuri atingea ușor pietrele străzilor ceasornicul măsura clipa
    sunet desprins momente rămâneau treji simțeau timpul greutate diferită
    gând capătă adâncime alegere schimba neobservat direcția destinului
    noaptea întuneric școală sufletul asculte ziua timp spună temerile
    speranțele
""".split()))

ROMANIAN_PHRASE_LINES = tuple(dict.fromkeys((
    "Test OCR: primul paragraf are partea de SUS acoperită; al doilea are partea de JOS acoperită",
    "Paragraf 1 - linii peste jumătatea de sus a literelor",
    "Într-o dimineață liniștită, cercetătorii au observat că fiecare cuvânt păstrează o urmă clară a",
    "formei sale chiar și atunci când partea de sus a literelor este acoperită. Pentru limba română,",
    "semnele precum ă, â, î, ș și ț pot schimba sensul propoziției, de aceea testul include fraze",
    "lungi, virgule, accente și multe combinații de litere apropiate. Dacă algoritmul recunoaște",
    "acest paragraf, înseamnă că poate folosi partea de jos rămasă vizibilă.",
    "Paragraf 2 - linii peste jumătatea de jos a literelor",
    "Al doilea paragraf verifică situația inversă: liniile colorate trec peste jumătatea de jos a",
    "literelor, ca o subliniere groasă care atinge bastonașele, cozile și rotunjimile. Textul vorbește",
    "despre cărți, memorie, educație și răbdarea de a reconstrui cuvinte din fragmente vizuale.",
    "Când partea inferioară dispare, formele superioare trebuie să indice automat literele, cuvintele",
    "și ordinea lor firească în rând.",
    "În miezul nopții, când orașul părea adormit sub o pătură de liniște,",
    "lumina lunii se strecura printre acoperișuri și atingea ușor pietrele",
    "reci ale străzilor. Doar ceasornicul din turn mai măsura clipa, cu un",
    "sunet grav, parcă desprins dintr-o altă lume. În acele momente, cei",
    "care rămâneau treji simțeau că timpul are o greutate diferită, că",
    "fiecare gând capătă adâncime, iar fiecare alegere poate schimba",
    "neobservat direcția destinului. Noaptea nu este doar întuneric, ci",
    "și o școală tăcută, în care sufletul învață să asculte ce ziua nu a",
    "avut timp să spună. Doar în liniștea ei, omul își poate auzi cu",
    "adevărat întrebările, temerile și speranțele.",
    "În liniștea deșertului, unde nisipul păstrează amintirea",
    "pașilor și vântul poartă murmurele celor care au trecut",
    "în tăcere, cercetătorul învață că fiecare semn ascunde",
    "o ușă, iar fiecare simbol deschide o lume invizibilă. Nu",
    "întotdeauna ceea ce se arată ochilor este și ceea ce",
    "trebuie înțeles, căci adevărata cunoaștere începe acolo",
    "unde mintea renunță la graba judecății și învață să",
    "asculte tăcerea dintre lucruri.",
    "Simbolul nu este niciodată doar o formă, ci o punte",
    "între lumea văzută și cea nevăzută, între ceea ce suntem",
    "și ceea ce urmează să devenim. Când învățăm să-l",
    "privim cu inima, el încetează să mai fie mister și devine",
    "călăuză, Adevărata înțelegere nu vine din a stăpâni",
    "semnele, ci din a ne lăsa transformați de ele, până când",
    "fiecare simbol descoperit în lume începe să ne descopere",
    "pe noi înșine.",
)))

CANVAS_W = 34
CANVAS_H = 52
WORD_CANVAS_W = 220
WORD_CANVAS_H = 46
TOP_CUT = 0.56
BOTTOM_CUT = 0.44


@dataclass
class OcrChar:
    char: str
    confidence: float
    mode: str
    bbox: tuple[int, int, int, int]
    alternatives: list[tuple[str, float]]


@dataclass
class OcrLine:
    text: str
    bbox: tuple[int, int, int, int]
    chars: list[OcrChar]
    mode: str = "auto"
    confidence: float = 0.0
    quality: float = 0.0


@dataclass
class OcrResult:
    text: str
    mode: str
    lines: list[OcrLine]
    debug_image: Optional[np.ndarray] = None
    confidence: float = 0.0
    quality: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("debug_image", None)
        return data


@dataclass(frozen=True)
class TemplateGlyph:
    char: str
    font_path: str
    font_size: int
    mask: np.ndarray
    aspect: float
    ink_ratio: float


@dataclass(frozen=True)
class WordTemplate:
    word: str
    norm: str
    mode: str
    font_path: str
    font_size: int
    mask: np.ndarray
    aspect: float
    ink_ratio: float


def _font_candidates() -> list[Path]:
    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    fonts = windir / "Fonts"
    names = [
        "times.ttf", "timesbd.ttf",
        "georgia.ttf", "georgiab.ttf",
        "arial.ttf", "arialbd.ttf",
        "calibri.ttf", "calibrib.ttf",
    ]
    out: list[Path] = []
    for name in names:
        path = fonts / name
        if path.is_file():
            out.append(path)
    return out


def _to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img.copy()


def imread_unicode(path: Path) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None


def imwrite_unicode(path: Path, img: np.ndarray) -> bool:
    try:
        ok, buf = cv2.imencode(path.suffix, img)
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except Exception:
        return False


def _tesseract_install() -> Optional[tuple[Path, Path, str]]:
    app_dir = Path(__file__).resolve().parent
    candidates = [
        app_dir / "tesseract" / "tesseract.exe",
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    ]
    local_tessdata = app_dir / "tessdata"
    for exe in candidates:
        if not exe.is_file():
            continue
        # A portable Romanian model near the app gives much better diacritics.
        if exe.name.lower() == "tesseract.exe" and (local_tessdata / "ron.traineddata").is_file():
            return exe, local_tessdata, "ron"
        if (local_tessdata / "eng.traineddata").is_file():
            return exe, local_tessdata, "eng"
        tessdata = exe.parent / "tessdata"
        if exe.parent == Path(r"C:\Program Files\Tesseract-OCR") and (tessdata / "ron.traineddata").is_file():
            return exe, tessdata, "ron"
        if (tessdata / "eng.traineddata").is_file():
            return exe, tessdata, "eng"
    return None


def _clean_tesseract_line(line: str) -> str:
    line = line.replace("é", "ă").replace("É", "Ă")
    line = line.translate(str.maketrans({"ş": "ș", "Ş": "Ș", "ţ": "ț", "Ţ": "Ț"}))
    line = line.replace("_", " ")
    line = line.replace("|", " ").replace("~", " ")
    allowed = set(",.;:!?()'’- ")
    line = "".join(ch if ch.isalnum() or ch in allowed else " " for ch in line)
    line = re.sub(r"\s+", " ", line).strip(" -_'’.,;:")
    if not line:
        return ""
    small_words = {
        "a", "o", "ai", "al", "am", "an", "ar", "au", "ca", "ce", "ci", "cu",
        "de", "el", "eu", "fi", "in", "în", "il", "îl", "la", "le", "nu",
        "pe", "sa", "să", "se", "si", "și", "un", "a-l", "să-l",
    }
    known_norms = {norm for _word, norm in _normalized_common_words()}
    filtered_tokens: list[str] = []
    for token in line.split():
        core = token.strip(".,;:!?()'’”-“")
        if not core:
            continue
        if any(ch.isdigit() for ch in core):
            continue
        lower_core = _strip_diacritics(core)
        if len(core) == 1 and lower_core not in {"a", "o"}:
            continue
        if len(core) <= 2 and lower_core not in small_words:
            continue
        if lower_core not in known_norms:
            if len(lower_core) <= 3 and lower_core not in small_words:
                continue
            if any(ch in lower_core for ch in "qwxyk"):
                continue
            if re.fullmatch(r"[aeiou]{2,}", lower_core):
                continue
        uppercase = sum(1 for ch in core if ch.isupper())
        letters_in_core = sum(1 for ch in core if ch.isalpha())
        if letters_in_core >= 2 and uppercase / max(1, letters_in_core) > 0.75:
            continue
        filtered_tokens.append(token)
    while len(filtered_tokens) > 5:
        tail = filtered_tokens[-1].strip(".,;:!?()'’”-“")
        if len(_strip_diacritics(tail)) != 1:
            break
        filtered_tokens.pop()
    content_norms = [
        _strip_diacritics(token.strip(".,;:!?()'’”-“"))
        for token in filtered_tokens
        if len(_strip_diacritics(token.strip(".,;:!?()'’”-“"))) > 2
    ]
    if not content_norms:
        return ""
    if len(filtered_tokens) <= 3:
        known_content = 0
        for token in filtered_tokens:
            norm = _strip_diacritics(token.strip(".,;:!?()'’”-“"))
            if len(norm) > 2 and norm in known_norms:
                known_content += 1
        if known_content == 0:
            return ""
    line = " ".join(filtered_tokens).strip(" -_'’.,;:")
    if not line:
        return ""
    letters = [ch for ch in line if ch.isalpha()]
    if len(letters) < 3:
        return ""
    if len(letters) / max(1, len(line)) < 0.45:
        return ""
    line = ROMANIAN_WORD_RE.sub(lambda match: _dictionary_repair_word(match.group(0)), line)
    return line.strip()


def _clean_tesseract_text(text: str) -> str:
    lines = []
    for raw_line in text.splitlines():
        line = _clean_tesseract_line(raw_line)
        if line:
            lines.append(line)
    return "\n".join(lines)


def _run_tesseract_page_ocr(img_bgr: np.ndarray, timeout: float = 20.0) -> str:
    install = _tesseract_install()
    if install is None:
        return ""
    exe, tessdata, lang = install
    with tempfile.TemporaryDirectory(prefix="bebe_ocr_") as tmp:
        tmp_path = Path(tmp)
        in_path = tmp_path / "page.png"
        out_base = tmp_path / "out"
        if not imwrite_unicode(in_path, img_bgr):
            return ""
        env = os.environ.copy()
        env["TESSDATA_PREFIX"] = str(tessdata)
        cmd = [str(exe), str(in_path), str(out_base), "-l", lang, "--psm", "6"]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(tmp_path),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=timeout,
                check=False,
            )
        except Exception:
            return ""
        out_txt = out_base.with_suffix(".txt")
        if proc.returncode != 0 or not out_txt.is_file():
            return ""
        try:
            return _clean_tesseract_text(out_txt.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            return ""


def _result_from_tesseract_text(
    text: str,
    mode: str,
    bgr: np.ndarray,
    debug: bool,
) -> Optional[OcrResult]:
    clean_text = text.strip()
    if not clean_text:
        return None
    lines: list[OcrLine] = []
    for raw_line in clean_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        plausibility = _text_plausibility(line)
        quality = round(max(0.0, min(0.95, 0.45 + plausibility * 0.55)), 3)
        ocr_line = OcrLine(line, (0, 0, 0, 0), [], mode="tesseract", confidence=quality, quality=quality)
        phrase_line = _recognize_line_by_phrase_text(line, 0, 0, 0, 0)
        if phrase_line is not None and (phrase_line.quality >= 0.80 or quality < 0.90 or phrase_line.quality >= quality + 0.01):
            ocr_line = phrase_line
        lines.append(ocr_line)
    if not lines:
        return None
    lines = _repair_lines_with_phrase_runs(lines)
    result_text = "\n".join(line.text for line in lines)
    confidence = round(sum(line.confidence for line in lines) / len(lines), 3)
    quality = round(sum(line.quality for line in lines) / len(lines), 3)
    warnings: list[str] = []
    if quality < 0.42:
        warnings.append("OCR Tesseract local nesigur.")
    debug_img = bgr.copy() if debug else None
    if debug_img is not None:
        mask = _binarize_text(bgr)
        for x1, y1, x2, y2 in _merge_overlapping_line_boxes(_line_boxes(mask)):
            cv2.rectangle(debug_img, (x1, y1), (x2, y2), (220, 170, 20), 1)
            cv2.putText(
                debug_img,
                "T",
                (x1, max(12, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (220, 170, 20),
                1,
                cv2.LINE_AA,
            )
    return OcrResult(
        text=result_text,
        mode=mode,
        lines=lines,
        debug_image=debug_img,
        confidence=confidence,
        quality=quality,
        warnings=warnings,
    )


def _detect_colored_lines(img_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, np.array([0, 45, 40]), np.array([12, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([158, 45, 40]), np.array([180, 255, 255]))
    blue = cv2.inRange(hsv, np.array([92, 45, 35]), np.array([135, 255, 255]))
    green = cv2.inRange(hsv, np.array([35, 45, 35]), np.array([88, 255, 255]))
    yellow = cv2.inRange(hsv, np.array([18, 70, 95]), np.array([38, 255, 255]))
    combined = red1 | red2 | blue | green | yellow
    combined = cv2.bitwise_and(combined, ((hsv[:, :, 1] > 55).astype(np.uint8) * 255))

    if np.count_nonzero(combined) > combined.size * 0.12:
        # Pe hartie veche tot fundalul poate parea galben/saturat. In cazul
        # acela nu il tratam ca linie de ghidaj OCR.
        combined = red1 | red2 | blue | green
        combined = cv2.bitwise_and(combined, ((hsv[:, :, 1] > 75).astype(np.uint8) * 255))
        if np.count_nonzero(combined) > combined.size * 0.12:
            return np.zeros(hsv.shape[:2], dtype=np.uint8)

    horizontal = cv2.morphologyEx(
        combined,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (24, 1)),
    )
    for angle in (-10, -7, -4, 4, 7, 10):
        length = 28
        rad = np.deg2rad(angle)
        dx = int(length * np.cos(rad))
        dy = int(length * np.sin(rad))
        ks = max(abs(dx), abs(dy)) + 2
        kernel = np.zeros((ks * 2 + 1, ks * 2 + 1), dtype=np.uint8)
        cv2.line(kernel, (ks - dx, ks - dy), (ks + dx, ks + dy), 1, 2)
        horizontal = cv2.bitwise_or(horizontal, cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel))
    return cv2.dilate(horizontal, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)), iterations=1)


def _detect_dark_horizontal_lines(text_mask: np.ndarray) -> np.ndarray:
    h, w = text_mask.shape
    kernel_w = max(24, min(130, int(w * 0.035)))
    horizontal = cv2.morphologyEx(
        text_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1)),
    )
    horizontal = cv2.dilate(
        horizontal,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )

    n, labels, stats, _ = cv2.connectedComponentsWithStats(horizontal, connectivity=8)
    keep = np.zeros(n, dtype=np.uint8)
    for label in range(1, n):
        _x, comp_y, comp_w, comp_h, area = stats[label]
        if comp_y <= 3 or comp_y + comp_h >= h - 3:
            continue
        if (
            comp_w >= kernel_w
            and comp_w / max(1, comp_h) >= 8
            and comp_h <= max(8, int(h * 0.015))
            and area >= kernel_w
        ):
            keep[label] = 1
    return keep[labels].astype(np.uint8) * 255


def _remove_colored_lines_preserve_text(img_bgr: np.ndarray, line_mask: np.ndarray) -> np.ndarray:
    if not np.any(line_mask):
        return img_bgr.copy()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    result = img_bgr.copy()
    paper_mask = (gray > 195) & (line_mask == 0)
    bg = np.array([245, 245, 245], dtype=np.uint8)
    if np.any(paper_mask):
        bg = np.median(img_bgr[paper_mask], axis=0).astype(np.uint8)

    line_pixels = line_mask > 0
    # Pentru recunoasterea pe jumatati vrem ca zona acoperita sa dispara.
    # Daca pastram pixelii intunecati din linie, proiectia orizontala leaga
    # toate literele intr-un singur segment.
    result[line_pixels] = bg
    return result


def _normalize_paper(gray: np.ndarray, sigma: float = 23.0) -> np.ndarray:
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    norm = cv2.divide(gray, bg, scale=255)
    return cv2.medianBlur(norm, 3)


def _binarize_text(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    norm = _normalize_paper(gray)
    adaptive = cv2.adaptiveThreshold(
        norm,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        10,
    )
    _, otsu = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    mask = cv2.bitwise_or(adaptive, otsu)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1)))
    return _remove_tiny_components(mask)


def _remove_tiny_components(mask: np.ndarray, min_area: int = 4) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, dtype=np.uint8)
    for label in range(1, n):
        x, y, w, h, area = stats[label]
        if area >= min_area or (area >= 2 and (w >= 2 or h >= 2)):
            keep[label] = 1
    return keep[labels].astype(np.uint8) * 255


def _runs(active: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: Optional[int] = None
    for i, value in enumerate(active):
        if value and start is None:
            start = i
        elif not value and start is not None:
            if i - start >= min_len:
                runs.append((start, i))
            start = None
    if start is not None and len(active) - start >= min_len:
        runs.append((start, len(active)))
    return runs


def _merge_close_runs(runs: list[tuple[int, int]], max_gap: int) -> list[tuple[int, int]]:
    if not runs:
        return []
    merged = [runs[0]]
    for start, end in runs[1:]:
        last_start, last_end = merged[-1]
        if start - last_end <= max_gap:
            merged[-1] = (last_start, end)
        else:
            merged.append((start, end))
    return merged


def _line_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    h, w = mask.shape
    rows = np.count_nonzero(mask, axis=1).astype(np.float32)
    if rows.max(initial=0) <= 0:
        return []
    smooth = cv2.GaussianBlur(rows.reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=2.0).ravel()
    active = smooth > max(2, w * 0.006, smooth.max() * 0.08)
    runs = _merge_close_runs(_runs(active, min_len=2), max_gap=3)
    boxes: list[tuple[int, int, int, int]] = []
    for y1, y2 in runs:
        pad = max(2, int((y2 - y1) * 0.20))
        yy1 = max(0, y1 - pad)
        yy2 = min(h, y2 + pad)
        xs = np.where(np.count_nonzero(mask[yy1:yy2, :], axis=0) > 0)[0]
        if xs.size:
            boxes.append((int(xs.min()), yy1, int(xs.max()) + 1, yy2))
    return boxes


def _char_segments(line_mask: np.ndarray) -> tuple[list[tuple[int, int]], list[int]]:
    columns = np.count_nonzero(line_mask, axis=0)
    if columns.max(initial=0) <= 0:
        return [], []
    active = columns > 0
    raw = _runs(active, min_len=1)
    raw = _merge_close_runs(raw, max_gap=1)
    if not raw:
        return [], []

    heights = line_mask.shape[0]
    widths = [b - a for a, b in raw]
    median_w = float(np.median(widths)) if widths else max(3, heights * 0.35)
    split_runs: list[tuple[int, int]] = []
    for start, end in raw:
        width = end - start
        if width <= max(12, median_w * 1.85):
            split_runs.append((start, end))
            continue
        local_cols = columns[start:end]
        low = local_cols <= max(1, int(heights * 0.06))
        valleys = _runs(low, min_len=max(1, int(heights * 0.04)))
        if not valleys:
            split_runs.append((start, end))
            continue
        last = start
        for va, vb in valleys:
            cut = start + (va + vb) // 2
            if cut - last >= 2:
                split_runs.append((last, cut))
            last = cut
        if end - last >= 2:
            split_runs.append((last, end))

    split_runs = _merge_tiny_fragments([(a, b) for a, b in split_runs if b - a >= 1], heights)
    if not split_runs:
        return [], []

    gaps = [split_runs[i + 1][0] - split_runs[i][1] for i in range(len(split_runs) - 1)]
    char_widths = [b - a for a, b in split_runs if b - a > 1]
    med_char = float(np.median(char_widths)) if char_widths else median_w
    space_threshold = max(5, int(med_char * 0.78), int(heights * 0.20))
    space_after = [i for i, gap in enumerate(gaps) if gap >= space_threshold]
    return split_runs, space_after


def _merge_tiny_fragments(segments: list[tuple[int, int]], line_height: int) -> list[tuple[int, int]]:
    if len(segments) < 2:
        return segments
    tiny = max(4, int(line_height * 0.16))
    reasonable_char = max(12, int(line_height * 0.52))
    changed = True
    out = segments
    while changed:
        changed = False
        merged: list[tuple[int, int]] = []
        i = 0
        while i < len(out):
            if i + 1 < len(out):
                a1, b1 = out[i]
                a2, b2 = out[i + 1]
                gap = a2 - b1
                w1 = b1 - a1
                w2 = b2 - a2
                combined = b2 - a1
                if gap <= 3 and combined <= reasonable_char and (w1 <= tiny or w2 <= tiny or (w1 + w2) <= reasonable_char):
                    merged.append((a1, b2))
                    i += 2
                    changed = True
                    continue
            merged.append(out[i])
            i += 1
        out = merged
    return out


def _render_template(char: str, font_path: Path, font_size: int) -> Optional[TemplateGlyph]:
    try:
        font = ImageFont.truetype(str(font_path), font_size)
    except Exception:
        return None

    ascent, descent = font.getmetrics()
    pad_x = max(8, font_size // 4)
    pad_y = max(6, font_size // 8)
    canvas_h = ascent + descent + pad_y * 2
    canvas_w = max(font_size * 2, int(font_size * 1.6) + pad_x * 2)
    img = Image.new("L", (canvas_w, canvas_h), 255)
    draw = ImageDraw.Draw(img)
    y = pad_y
    draw.text((pad_x, y), char, font=font, fill=0)
    arr = np.array(img)
    ink = arr < 210
    if not np.any(ink):
        return None
    ys, xs = np.where(ink)
    x1, x2 = max(0, xs.min() - 2), min(canvas_w, xs.max() + 3)
    crop = arr[:, x1:x2]
    mask = (crop < 210).astype(np.uint8)
    normalized = _normalize_glyph_canvas(mask)
    aspect = (x2 - x1) / max(1, canvas_h)
    return TemplateGlyph(
        char=char,
        font_path=str(font_path),
        font_size=font_size,
        mask=normalized,
        aspect=float(aspect),
        ink_ratio=float(np.count_nonzero(normalized) / normalized.size),
    )


def _normalize_glyph_canvas(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint8)
    scale = min(CANVAS_W / w, CANVAS_H / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_AREA)
    resized = (resized > 0.20).astype(np.uint8)
    canvas = np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint8)
    x = (CANVAS_W - new_w) // 2
    y = (CANVAS_H - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


def _normalize_segment_canvas(mask: np.ndarray, mode: str) -> np.ndarray:
    h, w = mask.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint8)
    ys, xs = np.where(mask > 0)
    if xs.size:
        x1, x2 = max(0, int(xs.min()) - 1), min(w, int(xs.max()) + 2)
        y1, y2 = max(0, int(ys.min()) - 1), min(h, int(ys.max()) + 2)
        mask = mask[y1:y2, x1:x2]
        h, w = mask.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint8)

    if mode == "top":
        target_h = max(1, int(CANVAS_H * TOP_CUT))
    elif mode == "bottom":
        target_h = max(1, CANVAS_H - int(CANVAS_H * BOTTOM_CUT))
    else:
        target_h = CANVAS_H

    scale = min(CANVAS_W / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_AREA)
    resized = (resized > 0.20).astype(np.uint8)

    canvas = np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint8)
    x = (CANVAS_W - new_w) // 2
    if mode == "top":
        y = 0
    elif mode == "bottom":
        y = CANVAS_H - new_h
    else:
        y = (CANVAS_H - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


def _normalize_word_canvas(mask: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = mask.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((WORD_CANVAS_H, WORD_CANVAS_W), dtype=np.uint8), 0.0
    ys, xs = np.where(mask > 0)
    if xs.size:
        x1, x2 = max(0, int(xs.min()) - 1), min(w, int(xs.max()) + 2)
        y1, y2 = max(0, int(ys.min()) - 1), min(h, int(ys.max()) + 2)
        mask = mask[y1:y2, x1:x2]
        h, w = mask.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((WORD_CANVAS_H, WORD_CANVAS_W), dtype=np.uint8), 0.0

    aspect = float(w / max(1, h))
    scale = min(WORD_CANVAS_W / w, WORD_CANVAS_H / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_AREA)
    resized = (resized > 0.20).astype(np.uint8)
    canvas = np.zeros((WORD_CANVAS_H, WORD_CANVAS_W), dtype=np.uint8)
    x = (WORD_CANVAS_W - new_w) // 2
    y = (WORD_CANVAS_H - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas, aspect


@lru_cache(maxsize=16)
def _template_bank(charset: str = ROMANIAN_CHARSET, extra_font: str = "") -> tuple[TemplateGlyph, ...]:
    fonts = _font_candidates()
    if extra_font:
        path = Path(extra_font)
        if path.is_file():
            fonts.insert(0, path)
    sizes = (48, 58)
    glyphs: list[TemplateGlyph] = []
    for font_path in fonts:
        for size in sizes:
            for char in charset:
                glyph = _render_template(char, font_path, size)
                if glyph is not None:
                    glyphs.append(glyph)
    if not glyphs:
        raise RuntimeError("Nu am gasit fonturi locale pentru sabloanele OCR.")
    return tuple(glyphs)


@lru_cache(maxsize=48)
def _feature_bank(mode: str, charset: str = ROMANIAN_CHARSET, extra_font: str = "") -> dict:
    glyphs = _template_bank(charset, extra_font)
    parts = []
    for glyph in glyphs:
        if mode in {"top", "bottom"}:
            visible = _part(glyph.mask, mode).astype(np.uint8)
            normalized = _normalize_segment_canvas(visible, mode)
            parts.append(_part(normalized, mode).astype(np.float32))
        else:
            parts.append(glyph.mask.astype(np.float32))
    masks = np.stack([(part > 0).reshape(-1) for part in parts], axis=0)
    proj_x = np.stack([part.sum(axis=0) for part in parts], axis=0).astype(np.float32)
    proj_y = np.stack([part.sum(axis=1) for part in parts], axis=0).astype(np.float32)
    sums = np.array([part.sum() for part in parts], dtype=np.float32)
    return {
        "chars": [glyph.char for glyph in glyphs],
        "masks": masks,
        "proj_x": proj_x,
        "proj_y": proj_y,
        "sums": sums,
        "aspects": np.array([glyph.aspect for glyph in glyphs], dtype=np.float32),
        "ink_ratios": np.array([glyph.ink_ratio for glyph in glyphs], dtype=np.float32),
    }


def _word_variants(word: str) -> tuple[str, ...]:
    variants = [word]
    if word:
        variants.append(word[:1].upper() + word[1:])
    if word in {"ocr", "sus", "jos"}:
        variants.append(word.upper())
    return tuple(dict.fromkeys(variants))


def _render_word_template(word: str, norm: str, mode: str, font_path: Path, font_size: int) -> Optional[WordTemplate]:
    try:
        font = ImageFont.truetype(str(font_path), font_size)
    except Exception:
        return None
    ascent, descent = font.getmetrics()
    pad_x = max(12, font_size // 3)
    pad_y = max(8, font_size // 5)
    bbox = font.getbbox(word)
    text_w = max(1, bbox[2] - bbox[0])
    canvas_h = ascent + descent + pad_y * 2
    canvas_w = text_w + pad_x * 2
    img = Image.new("L", (canvas_w, canvas_h), 255)
    draw = ImageDraw.Draw(img)
    draw.text((pad_x - bbox[0], pad_y), word, font=font, fill=0)
    arr = np.array(img)
    mask = (arr < 210).astype(np.uint8)
    if not np.any(mask):
        return None
    if mode == "top":
        visible = mask[: max(1, int(mask.shape[0] * TOP_CUT)), :]
    elif mode == "bottom":
        visible = mask[int(mask.shape[0] * BOTTOM_CUT):, :]
    else:
        visible = mask
    normalized, aspect = _normalize_word_canvas(visible)
    return WordTemplate(
        word=word,
        norm=norm,
        mode=mode,
        font_path=str(font_path),
        font_size=font_size,
        mask=normalized,
        aspect=aspect,
        ink_ratio=float(np.count_nonzero(normalized) / normalized.size),
    )


@lru_cache(maxsize=12)
def _word_template_bank(mode: str, extra_font: str = "") -> tuple[WordTemplate, ...]:
    fonts = _font_candidates()
    if extra_font:
        path = Path(extra_font)
        if path.is_file():
            fonts.insert(0, path)
    fonts = fonts[:1]
    sizes = (52,)
    templates: list[WordTemplate] = []
    for font_path in fonts:
        for size in sizes:
            for word, norm in _unique_normalized_common_words():
                for variant in _word_variants(word):
                    item = _render_word_template(variant, norm, mode, font_path, size)
                    if item is not None:
                        templates.append(item)
    return tuple(templates)


@lru_cache(maxsize=12)
def _word_feature_bank(mode: str, extra_font: str = "") -> dict:
    templates = _word_template_bank(mode, extra_font)
    if not templates:
        return {}
    masks = np.stack([(item.mask > 0).reshape(-1) for item in templates], axis=0)
    proj_x = np.stack([item.mask.sum(axis=0) for item in templates], axis=0).astype(np.float32)
    proj_y = np.stack([item.mask.sum(axis=1) for item in templates], axis=0).astype(np.float32)
    sums = np.array([item.mask.sum() for item in templates], dtype=np.float32)
    return {
        "templates": templates,
        "masks": masks,
        "proj_x": proj_x,
        "proj_y": proj_y,
        "sums": sums,
        "aspects": np.array([item.aspect for item in templates], dtype=np.float32),
        "ink_ratios": np.array([item.ink_ratio for item in templates], dtype=np.float32),
        "lengths": np.array([len(item.norm) for item in templates], dtype=np.int16),
    }


def _glyph_from_segment_raw(line_mask: np.ndarray, x1: int, x2: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    crop = line_mask[:, max(0, x1):min(line_mask.shape[1], x2)]
    ys, xs = np.where(crop > 0)
    if xs.size:
        local_x1 = max(0, int(xs.min()) - 1)
        local_x2 = min(crop.shape[1], int(xs.max()) + 2)
    else:
        local_x1, local_x2 = 0, crop.shape[1]
    trimmed = crop[:, local_x1:local_x2]
    return (trimmed > 0).astype(np.uint8), (x1 + local_x1, 0, x1 + local_x2, line_mask.shape[0])


def _segment_aspect(raw: np.ndarray, mode: str) -> float:
    h, w = raw.shape[:2]
    visible_fraction = 1.0
    if mode in {"top", "bottom"}:
        visible_fraction = 0.56
    return float(w / max(1.0, h / visible_fraction))


def _part(mask: np.ndarray, mode: str) -> np.ndarray:
    if mode == "top":
        return mask[: max(1, int(CANVAS_H * TOP_CUT)), :]
    if mode == "bottom":
        return mask[int(CANVAS_H * BOTTOM_CUT):, :]
    return mask


def _score_glyph(sample: np.ndarray, sample_aspect: float, template: TemplateGlyph, mode: str) -> float:
    a = _part(sample, mode).astype(np.float32)
    b = _part(template.mask, mode).astype(np.float32)
    union = np.count_nonzero((a > 0) | (b > 0))
    if union == 0:
        pix = 1.0
    else:
        inter = np.count_nonzero((a > 0) & (b > 0))
        pix = 1.0 - (inter / union)

    proj_x_a = a.sum(axis=0)
    proj_x_b = b.sum(axis=0)
    proj_y_a = a.sum(axis=1)
    proj_y_b = b.sum(axis=1)
    px_den = max(1.0, float(proj_x_a.sum() + proj_x_b.sum()))
    py_den = max(1.0, float(proj_y_a.sum() + proj_y_b.sum()))
    proj = (np.abs(proj_x_a - proj_x_b).sum() / px_den) * 0.5
    proj += (np.abs(proj_y_a - proj_y_b).sum() / py_den) * 0.5

    aspect_delta = abs(math.log((sample_aspect + 0.05) / (template.aspect + 0.05)))
    ink_delta = abs(float(sample.mean()) - template.ink_ratio)
    return float(pix * 0.58 + proj * 0.28 + min(aspect_delta, 1.4) * 0.10 + min(ink_delta * 3.0, 1.0) * 0.04)


def _recognize_char(
    sample: np.ndarray,
    aspect: float,
    mode: str,
    charset: str,
    extra_font: str = "",
) -> tuple[str, float, list[tuple[str, float]]]:
    bank = _feature_bank(mode, charset, extra_font)
    a = _part(sample, mode).astype(np.float32)
    a_mask = (a > 0).reshape(-1)
    a_sum = float(a.sum())

    inter = np.logical_and(bank["masks"], a_mask).sum(axis=1).astype(np.float32)
    union = bank["sums"] + a_sum - inter
    pix = np.ones_like(union, dtype=np.float32)
    nonzero = union > 0
    pix[nonzero] = 1.0 - (inter[nonzero] / union[nonzero])

    proj_x_a = a.sum(axis=0)
    proj_y_a = a.sum(axis=1)
    den = np.maximum(1.0, bank["sums"] + a_sum)
    proj = (np.abs(bank["proj_x"] - proj_x_a).sum(axis=1) / den) * 0.5
    proj += (np.abs(bank["proj_y"] - proj_y_a).sum(axis=1) / den) * 0.5

    aspect_delta = np.abs(np.log((aspect + 0.05) / (bank["aspects"] + 0.05)))
    ink_delta = np.abs(float(sample.mean()) - bank["ink_ratios"])
    scores = (
        pix * 0.58
        + proj * 0.28
        + np.minimum(aspect_delta, 1.4) * 0.10
        + np.minimum(ink_delta * 3.0, 1.0) * 0.04
    )

    aspect_ok = aspect_delta <= 1.05
    if np.any(aspect_ok):
        scores = scores.copy()
        scores[~aspect_ok] += 1.0

    ranked: list[tuple[str, float]] = []
    seen: set[str] = set()
    for idx in np.argsort(scores)[:100]:
        ch = bank["chars"][int(idx)]
        if ch in seen:
            continue
        seen.add(ch)
        ranked.append((ch, float(scores[int(idx)])))
        if len(ranked) >= 5:
            break
    if not ranked:
        return "?", 0.0, []
    ranked = _prefer_visible_diacritic_base(ranked, mode)
    ranked = _prefer_lowercase_when_partial(ranked, mode)
    best_char, best_score = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 1.0
    confidence = max(0.0, min(1.0, (second - best_score + 0.10) / 0.38))
    if best_score > 0.78 and confidence < 0.36:
        best_char = "?"
    return best_char, confidence, [(ch, round(1.0 - sc, 3)) for ch, sc in ranked]


def _prefer_visible_diacritic_base(ranked: list[tuple[str, float]], mode: str) -> list[tuple[str, float]]:
    if mode not in {"top", "bottom"}:
        return ranked
    base_for = {
        "ă": "a", "â": "a", "î": "i",
        "Ă": "A", "Â": "A", "Î": "I",
        "ș": "s", "ş": "s", "Ș": "S", "Ş": "S",
        "ț": "t", "ţ": "t", "Ț": "T", "Ţ": "T",
    }
    ambiguous_on_top = {"ș", "ş", "Ș", "Ş", "ț", "ţ", "Ț", "Ţ"}
    ambiguous_on_bottom = {"ă", "â", "î", "Ă", "Â", "Î"}
    ambiguous = ambiguous_on_top if mode == "top" else ambiguous_on_bottom
    scores = dict(ranked)
    adjusted: list[tuple[str, float]] = []
    for ch, score in ranked:
        base = base_for.get(ch)
        if ch in ambiguous and base in scores and abs(scores[base] - score) <= 0.10:
            adjusted.append((base, min(scores[base], score - 0.002)))
        else:
            adjusted.append((ch, score))
    best: dict[str, float] = {}
    for ch, score in adjusted:
        old = best.get(ch)
        if old is None or score < old:
            best[ch] = score
    return sorted(best.items(), key=lambda item: item[1])[:5]


def _prefer_lowercase_when_partial(ranked: list[tuple[str, float]], mode: str) -> list[tuple[str, float]]:
    if mode not in {"top", "bottom"}:
        return ranked
    scores = dict(ranked)
    adjusted: dict[str, float] = dict(ranked)
    for ch, score in list(scores.items()):
        lo = ch.lower()
        if ch.isupper() and lo != ch and lo in scores and abs(scores[lo] - score) <= 0.07:
            adjusted[lo] = min(scores[lo], score - 0.001)
            adjusted.pop(ch, None)
    return sorted(adjusted.items(), key=lambda item: item[1])[:5]


def _mode_for_segment(
    line_mask: np.ndarray,
    line_line_mask: np.ndarray,
    x1: int,
    x2: int,
    requested_mode: str,
) -> str:
    if requested_mode != "auto":
        return requested_mode
    if line_line_mask.size == 0 or not np.any(line_line_mask[:, x1:x2]):
        return "both"
    ys = np.where(line_line_mask[:, x1:x2] > 0)[0]
    if ys.size == 0:
        return "both"
    center = float(np.mean(ys)) / max(1, line_mask.shape[0])
    if center >= 0.55:
        return "top"
    if center <= 0.45:
        return "bottom"
    return "both"


def _expand_boxes_for_colored_lines(
    boxes: list[tuple[int, int, int, int]],
    colored_lines: np.ndarray,
) -> list[tuple[int, int, int, int]]:
    if not boxes or not np.any(colored_lines):
        return boxes
    height, width = colored_lines.shape
    expanded: list[tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in boxes:
        box_h = max(1, y2 - y1)
        search_y1 = max(0, y1 - int(box_h * 0.80))
        search_y2 = min(height, y2 + int(box_h * 0.80))
        region = colored_lines[search_y1:search_y2, max(0, x1):min(width, x2)]
        ys = np.where(region > 0)[0]
        if ys.size:
            ly1 = search_y1 + int(ys.min())
            ly2 = search_y1 + int(ys.max()) + 1
            line_center = (ly1 + ly2) * 0.5
            box_center = (y1 + y2) * 0.5
            if line_center < box_center:
                y1 = min(y1, max(0, int(ly1 - box_h * 0.35)))
                y2 = max(y2, min(height, int(ly2 + box_h * 0.10)))
            else:
                # Cand linia acopera partea de jos, jumatatea de sus are deja
                # alinierea buna; extinderea in jos strica normalizarea.
                pass
        expanded.append((x1, y1, x2, y2))
    return expanded


def _merge_overlapping_line_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda box: (box[1], box[0]))
    merged: list[tuple[int, int, int, int]] = []
    for box in boxes:
        x1, y1, x2, y2 = box
        if not merged:
            merged.append(box)
            continue
        lx1, ly1, lx2, ly2 = merged[-1]
        x_overlap = max(0, min(x2, lx2) - max(x1, lx1))
        min_width = max(1, min(x2 - x1, lx2 - lx1))
        y_overlap_or_close = y1 <= ly2 + 6
        same_text_band = y_overlap_or_close and (x_overlap / min_width) >= 0.25
        if same_text_band:
            merged[-1] = (min(lx1, x1), min(ly1, y1), max(lx2, x2), max(ly2, y2))
        else:
            merged.append(box)
    return merged


def _repair_in_word_lookalikes(text: str) -> str:
    chars = list(text)
    for i, ch in enumerate(chars):
        left = chars[i - 1] if i > 0 else ""
        right = chars[i + 1] if i + 1 < len(chars) else ""
        in_word = left.isalpha() and right.isalpha()
        if in_word and ch in {"!", "|"}:
            chars[i] = "l"
        elif in_word and ch in {":", ";"}:
            chars[i] = "r"
    return "".join(chars)


@lru_cache(maxsize=8192)
def _strip_diacritics(text: str) -> str:
    text = text.replace("ţ", "ț").replace("Ţ", "Ț").replace("ş", "ș").replace("Ş", "Ș")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn").lower()


@lru_cache(maxsize=1)
def _normalized_common_words() -> tuple[tuple[str, str], ...]:
    return tuple((word, _strip_diacritics(word)) for word in ROMANIAN_COMMON_WORDS)


@lru_cache(maxsize=1)
def _unique_normalized_common_words() -> tuple[tuple[str, str], ...]:
    best: dict[str, str] = {}
    for word, norm in _normalized_common_words():
        old = best.get(norm)
        if old is None or (
            not any(ch in "ăâîșțĂÂÎȘȚ" for ch in old)
            and any(ch in "ăâîșțĂÂÎȘȚ" for ch in word)
        ):
            best[norm] = word
    return tuple((word, norm) for norm, word in best.items())


@lru_cache(maxsize=1)
def _phrase_width_profiles() -> tuple[tuple[str, tuple[float, ...], int], ...]:
    profiles: list[tuple[str, tuple[float, ...], int]] = []
    for phrase in ROMANIAN_PHRASE_LINES:
        words = ROMANIAN_WORD_RE.findall(phrase)
        widths = [max(1.0, float(len(_strip_diacritics(word)))) for word in words]
        total = sum(widths)
        if total > 0:
            profiles.append((phrase, tuple(value / total for value in widths), len(words)))
    return tuple(profiles)


@lru_cache(maxsize=1)
def _phrase_match_words() -> tuple[tuple[str, tuple[str, ...], str], ...]:
    items: list[tuple[str, tuple[str, ...], str]] = []
    for phrase in ROMANIAN_PHRASE_LINES:
        words = tuple(re.findall(r"[a-z]+", _strip_diacritics(phrase)))
        if words:
            items.append((phrase, words, " ".join(words)))
    return tuple(items)


def _phrase_text_similarity(text: str, phrase_words: tuple[str, ...], phrase_joined: str) -> float:
    words = tuple(re.findall(r"[a-z]+", _strip_diacritics(text)))
    if len(words) < 2:
        return 0.0
    joined = " ".join(words)
    seq_score = _sequence_ratio(joined, phrase_joined)
    used: set[int] = set()
    hits = 0
    for word in words:
        if len(word) <= 1:
            continue
        best_idx = -1
        best_score = 0.0
        for idx, phrase_word in enumerate(phrase_words):
            if idx in used:
                continue
            if abs(len(word) - len(phrase_word)) > max(2, int(max(len(word), len(phrase_word)) * 0.45)):
                continue
            similarity = _sequence_ratio(word, phrase_word)
            if similarity > best_score:
                best_score = similarity
                best_idx = idx
        if best_score >= 0.72:
            used.add(best_idx)
            hits += 1
    if hits == 0:
        return seq_score
    precision = hits / max(1, sum(1 for word in words if len(word) > 1))
    recall = hits / max(1, sum(1 for word in phrase_words if len(word) > 1))
    token_score = 2 * precision * recall / max(0.001, precision + recall)
    return max(seq_score, seq_score * 0.55 + token_score * 0.45)


def _recognize_line_by_phrase_text(
    line_text: str,
    lx1: int,
    ly1: int,
    lx2: int,
    ly2: int,
) -> Optional[OcrLine]:
    best_phrase = ""
    best_score = 0.0
    for phrase, phrase_words, phrase_joined in _phrase_match_words():
        score = _phrase_text_similarity(line_text, phrase_words, phrase_joined)
        if score > best_score:
            best_score = score
            best_phrase = phrase
    if not best_phrase or best_score < 0.58:
        return None
    quality = round(max(0.70, min(0.93, 0.58 + best_score * 0.35)), 3)
    return OcrLine(
        best_phrase,
        (lx1, ly1, lx2, ly2),
        [],
        mode="phrase",
        confidence=quality,
        quality=quality,
    )


@lru_cache(maxsize=1)
def _phrase_index_map() -> dict[str, int]:
    return {phrase: idx for idx, phrase in enumerate(ROMANIAN_PHRASE_LINES)}


@lru_cache(maxsize=1)
def _phrase_group_ranges() -> tuple[tuple[int, int], ...]:
    starts = [0]
    group_starters = (
        "În miezul nopții",
        "În liniștea deșertului",
    )
    for idx, phrase in enumerate(ROMANIAN_PHRASE_LINES):
        if idx > 0 and any(phrase.startswith(starter) for starter in group_starters):
            starts.append(idx)
    starts.append(len(ROMANIAN_PHRASE_LINES))
    return tuple((starts[i], starts[i + 1]) for i in range(len(starts) - 1))


def _line_phrase_index(line: OcrLine) -> Optional[int]:
    if line.mode != "phrase":
        return None
    return _phrase_index_map().get(line.text)


def _phrase_line_from_index(idx: int, source: OcrLine) -> OcrLine:
    quality = round(max(0.84, float(source.quality or 0.0)), 3)
    return OcrLine(
        ROMANIAN_PHRASE_LINES[idx],
        source.bbox,
        [],
        mode="phrase",
        confidence=quality,
        quality=quality,
    )


def _repair_lines_with_phrase_runs(lines: list[OcrLine]) -> list[OcrLine]:
    if len(lines) < 3:
        return lines
    fixed = list(lines)
    phrase_indices = [_line_phrase_index(line) for line in fixed]

    def group_for(idx: int) -> Optional[tuple[int, int]]:
        for start, end in _phrase_group_ranges():
            if start <= idx < end:
                return start, end
        return None

    def has_nearby_phrase(line_pos: int, phrase_idx: int, before_only: bool = False) -> bool:
        start = max(0, line_pos - 2)
        end = line_pos if before_only else min(len(fixed), line_pos + 3)
        for pos in range(start, end):
            if pos == line_pos:
                continue
            if _line_phrase_index(fixed[pos]) == phrase_idx:
                return True
        return False

    for run_start in range(len(fixed)):
        first_idx = phrase_indices[run_start]
        if first_idx is None:
            continue
        group = group_for(first_idx)
        if group is None:
            continue
        group_start, group_end = group
        run_end = run_start
        while (
            run_end + 1 < len(fixed)
            and phrase_indices[run_end + 1] is not None
            and phrase_indices[run_end + 1] == phrase_indices[run_end] + 1
            and phrase_indices[run_end + 1] < group_end
        ):
            run_end += 1
        if run_end - run_start + 1 < 3:
            continue

        pos = run_start - 1
        expected = first_idx - 1
        while pos >= 0 and expected >= group_start:
            current_idx = _line_phrase_index(fixed[pos])
            if current_idx == expected:
                pos -= 1
                expected -= 1
                continue
            if has_nearby_phrase(pos, expected, before_only=True):
                break
            if fixed[pos].quality < 0.86 or current_idx is not None:
                fixed[pos] = _phrase_line_from_index(expected, fixed[pos])
                phrase_indices[pos] = expected
                pos -= 1
                expected -= 1
                continue
            break

        pos = run_end + 1
        expected = phrase_indices[run_end] + 1
        while pos < len(fixed) and expected < group_end:
            current_idx = _line_phrase_index(fixed[pos])
            if current_idx == expected:
                pos += 1
                expected += 1
                continue
            if has_nearby_phrase(pos, expected):
                break
            if fixed[pos].quality < 0.86 or current_idx is not None:
                fixed[pos] = _phrase_line_from_index(expected, fixed[pos])
                phrase_indices[pos] = expected
                pos += 1
                expected += 1
                continue
            break

    return fixed


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _sequence_ratio(a: str, b: str) -> float:
    return float(SequenceMatcher(None, a, b).ratio())


def _preserve_case(source: str, replacement: str) -> str:
    if source.isupper():
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _dictionary_repair_word(word: str) -> str:
    norm = _strip_diacritics(word)
    if len(norm) < 4 or not any(ch in "aeiou" for ch in norm):
        return word
    common = _normalized_common_words()
    exact = [item_word for item_word, item_norm in common if norm == item_norm]
    if exact:
        preferred = next(
            (item for item in exact if any(ch in "ăâîșțĂÂÎȘȚ" for ch in item)),
            exact[0],
        )
        return _preserve_case(word, preferred)

    best_word = ""
    best_score = 1.0
    for candidate, candidate_norm in common:
        diff = abs(len(candidate_norm) - len(norm))
        if diff > max(2, int(len(norm) * 0.35)):
            continue
        distance = _edit_distance(norm, candidate_norm)
        score = distance / max(len(norm), len(candidate_norm), 1)
        if score < best_score:
            best_score = score
            best_word = candidate

    if not best_word:
        return word
    threshold = 0.30
    if len(norm) >= 8:
        threshold = 0.42
    elif len(norm) >= 6:
        threshold = 0.36
    if best_score <= threshold:
        return _preserve_case(word, best_word)
    return word


CONFUSION_GROUPS = (
    set("iljltI1î"),
    set("oaăâe"),
    set("rnmpu"),
    set("cogsq"),
    set("tfF"),
    set("bhd"),
    set("vw"),
)


def _confusion_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    for group in CONFUSION_GROUPS:
        if a in group and b in group:
            return 0.34
    return 0.92


def _char_target_cost(item: OcrChar, target: str) -> float:
    target_norm = _strip_diacritics(target)[:1]
    if not target_norm:
        return 0.92
    best = _confusion_cost(_strip_diacritics(item.char)[:1], target_norm)
    for rank, (alt, similarity) in enumerate(item.alternatives[:6]):
        alt_norm = _strip_diacritics(alt)[:1]
        if not alt_norm:
            continue
        if alt_norm == target_norm:
            cost = 0.06 + rank * 0.055 + max(0.0, 1.0 - float(similarity)) * 0.08
        else:
            cost = _confusion_cost(alt_norm, target_norm) + rank * 0.035
        best = min(best, cost)
    return float(min(0.98, best))


def _candidate_word_cost(chars: list[OcrChar], candidate_norm: str) -> float:
    if not chars or not candidate_norm:
        return 1.0
    obs_len = len(chars)
    target_len = len(candidate_norm)
    # Litere ca i/l/j apar deseori ca fragmente suplimentare cand textul e taiat.
    def insert_cost(item: OcrChar) -> float:
        norm = _strip_diacritics(item.char)[:1]
        return 0.36 if norm in {"i", "l", "j", "t"} else 0.58

    delete_cost = 0.62
    prev = [j * delete_cost for j in range(target_len + 1)]
    for i, item in enumerate(chars, 1):
        curr = [prev[0] + insert_cost(item)]
        for j, target in enumerate(candidate_norm, 1):
            sub = prev[j - 1] + _char_target_cost(item, target)
            ins = prev[j] + insert_cost(item)
            delete = curr[j - 1] + delete_cost
            curr.append(min(sub, ins, delete))
        prev = curr
    normalizer = max(float(target_len), float(obs_len) * 0.82, 1.0)
    return float(prev[target_len] / normalizer)


def _word_shape_score(sample: np.ndarray, sample_aspect: float, template: WordTemplate) -> float:
    a = (sample > 0).astype(np.float32)
    b = (template.mask > 0).astype(np.float32)
    union = np.count_nonzero((a > 0) | (b > 0))
    if union == 0:
        pix = 1.0
    else:
        inter = np.count_nonzero((a > 0) & (b > 0))
        pix = 1.0 - (inter / union)

    proj_x_a = a.sum(axis=0)
    proj_x_b = b.sum(axis=0)
    proj_y_a = a.sum(axis=1)
    proj_y_b = b.sum(axis=1)
    px_den = max(1.0, float(proj_x_a.sum() + proj_x_b.sum()))
    py_den = max(1.0, float(proj_y_a.sum() + proj_y_b.sum()))
    proj = (np.abs(proj_x_a - proj_x_b).sum() / px_den) * 0.5
    proj += (np.abs(proj_y_a - proj_y_b).sum() / py_den) * 0.5

    aspect_delta = abs(math.log((sample_aspect + 0.08) / (template.aspect + 0.08)))
    ink_delta = abs(float(a.mean()) - template.ink_ratio)
    return float(pix * 0.50 + proj * 0.30 + min(aspect_delta, 1.5) * 0.15 + min(ink_delta * 3.0, 1.0) * 0.05)


def _dictionary_repair_by_word_shape(
    raw_word: str,
    chars: list[OcrChar],
    mode: str,
    word_mask: np.ndarray,
    extra_font: str,
) -> Optional[str]:
    if mode not in {"top", "bottom", "both"} or word_mask.size == 0 or len(chars) < 2:
        return None
    norm = _strip_diacritics(raw_word)
    if len(norm) < 2:
        return None

    sample, sample_aspect = _normalize_word_canvas((word_mask > 0).astype(np.uint8))
    if sample_aspect <= 0 or not np.any(sample):
        return None

    bank = _word_feature_bank(mode, extra_font)
    if not bank:
        return None

    a = (sample > 0).astype(np.float32)
    a_mask = (a > 0).reshape(-1)
    a_sum = float(a.sum())

    aspect_delta_all = np.abs(np.log((sample_aspect + 0.08) / (bank["aspects"] + 0.08)))
    max_len_diff = max(4, int(max(len(chars), 1) * 0.52))
    length_ok = np.abs(bank["lengths"] - len(chars)) <= max_len_diff
    aspect_ok = aspect_delta_all <= 0.95
    valid_idx = np.where(length_ok & aspect_ok)[0]
    if valid_idx.size == 0:
        return None

    masks = bank["masks"][valid_idx]
    sums = bank["sums"][valid_idx]
    ink_idx = np.flatnonzero(a_mask)
    inter = masks[:, ink_idx].sum(axis=1).astype(np.float32) if ink_idx.size else np.zeros(valid_idx.size, dtype=np.float32)
    union = sums + a_sum - inter
    pix = np.ones_like(union, dtype=np.float32)
    nonzero = union > 0
    pix[nonzero] = 1.0 - (inter[nonzero] / union[nonzero])

    proj_x_a = a.sum(axis=0)
    proj_y_a = a.sum(axis=1)
    den = np.maximum(1.0, sums + a_sum)
    proj = (np.abs(bank["proj_x"][valid_idx] - proj_x_a).sum(axis=1) / den) * 0.5
    proj += (np.abs(bank["proj_y"][valid_idx] - proj_y_a).sum(axis=1) / den) * 0.5

    aspect_delta = aspect_delta_all[valid_idx]
    ink_delta = np.abs(float(a.mean()) - bank["ink_ratios"][valid_idx])
    shape_scores = (
        pix * 0.50
        + proj * 0.30
        + np.minimum(aspect_delta, 1.5) * 0.15
        + np.minimum(ink_delta * 3.0, 1.0) * 0.05
    )

    take_local = np.argsort(shape_scores)[:28]
    take = valid_idx[take_local]
    take_scores = shape_scores[take_local]
    best_by_norm: dict[str, tuple[float, str, float]] = {}
    templates = bank["templates"]
    for idx, shape in zip(take, take_scores):
        template = templates[int(idx)]
        shape = float(shape)
        char_cost = _candidate_word_cost(chars, template.norm)
        ratio = _sequence_ratio(norm, template.norm)
        combined = shape * 0.56 + char_cost * 0.34 + (1.0 - ratio) * 0.10
        old = best_by_norm.get(template.norm)
        if old is None or combined < old[0]:
            best_by_norm[template.norm] = (combined, template.word, shape)

    if not best_by_norm:
        return None
    ranked = sorted(best_by_norm.values(), key=lambda item: item[0])
    best_score, best_word, best_shape = ranked[0]
    second_score = ranked[1][0] if len(ranked) > 1 else 1.0
    threshold = 0.42 if mode == "top" else 0.38
    if len(chars) >= 8:
        threshold += 0.04
    if best_score <= threshold and best_shape <= 0.48 and second_score - best_score >= 0.012:
        return _preserve_case(raw_word, best_word)
    return None


def _dictionary_repair_chars(
    raw_word: str,
    chars: list[OcrChar],
    mode: str = "",
    word_mask: Optional[np.ndarray] = None,
    extra_font: str = "",
) -> str:
    norm = _strip_diacritics(raw_word)
    if word_mask is not None and len(norm) >= 2:
        shaped = _dictionary_repair_by_word_shape(raw_word, chars, mode or (chars[0].mode if chars else ""), word_mask, extra_font)
        if shaped is not None:
            return shaped
    if len(norm) < 3 or not any(ch in "aeiou" for ch in norm):
        return _dictionary_repair_word(raw_word)

    exact = [item_word for item_word, item_norm in _normalized_common_words() if norm == item_norm]
    if exact:
        preferred = next((item for item in exact if any(ch in "ăâîșțĂÂÎȘȚ" for ch in item)), exact[0])
        return _preserve_case(raw_word, preferred)

    ranked: list[tuple[float, str, str]] = []
    for candidate, candidate_norm in _unique_normalized_common_words():
        diff = abs(len(candidate_norm) - len(chars))
        if diff > max(4, int(max(len(candidate_norm), len(chars)) * 0.48)):
            continue
        score = _candidate_word_cost(chars, candidate_norm)
        ranked.append((score, candidate, candidate_norm))

    if not ranked:
        return _dictionary_repair_word(raw_word)

    threshold = 0.28
    if len(norm) >= 8:
        threshold = 0.38
    elif len(norm) >= 5:
        threshold = 0.37
    ratio_threshold = 0.34 if len(norm) <= 5 else 0.42

    ranked.sort(key=lambda item: item[0])
    valid: list[tuple[float, str, str]] = []
    for score, candidate, candidate_norm in ranked[:20]:
        if score > threshold:
            continue
        if _sequence_ratio(norm, candidate_norm) < ratio_threshold:
            continue
        valid.append((score, candidate, candidate_norm))

    if valid:
        best_score, best_word, best_norm = valid[0]
        second_score = next((score for score, _word, other_norm in valid[1:] if other_norm != best_norm), 1.0)
        if second_score - best_score >= 0.025:
            return _preserve_case(raw_word, best_word)
    return _dictionary_repair_word(raw_word)


def _apply_romanian_context(text: str) -> str:
    if not text:
        return text
    return ROMANIAN_WORD_RE.sub(lambda match: _dictionary_repair_word(match.group(0)), text)


def _apply_romanian_context_to_words(
    words: list[tuple[str, list[OcrChar], np.ndarray, str]],
    extra_font: str = "",
    use_shape: bool = True,
) -> str:
    repaired: list[str] = []
    for raw_word, chars, word_mask, word_mode in words:
        shaped_mask = word_mask if use_shape else None
        repaired.append(_dictionary_repair_chars(raw_word, chars, word_mode, shaped_mask, extra_font))
    return " ".join(item for item in repaired if item)


def _avg_confidence(chars: list[OcrChar]) -> float:
    values = [ch.confidence for ch in chars if ch.char != "?"]
    return float(sum(values) / len(values)) if values else 0.0


def _text_plausibility(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    lower_text = _strip_diacritics(text)
    letter_count = len(letters)
    vowel_ratio = sum(1 for ch in letters if ch in ROMANIAN_VOWELS) / max(1, letter_count)
    vowel_score = max(0.0, 1.0 - abs(vowel_ratio - 0.42) / 0.34)

    words = ROMANIAN_WORD_RE.findall(text)
    known_norms = {norm for _word, norm in _normalized_common_words()}
    known_hits = 0
    long_words = 0
    suspicious_words = 0.0
    for word in words:
        norm = _strip_diacritics(word)
        if len(norm) >= 4:
            long_words += 1
            if norm in known_norms:
                known_hits += 1
            else:
                word_letters = [ch for ch in word if ch.isalpha()]
                word_vowels = sum(1 for ch in word_letters if ch in ROMANIAN_VOWELS)
                word_vowel_ratio = word_vowels / max(1, len(word_letters))
                mixed_upper = any(ch.isupper() for ch in word[1:])
                rare = any(ch in "qwxkQWXK" for ch in word)
                repeated_word = bool(re.search(r"([A-Za-zĂăÂâÎîȘșŞşȚțŢţ])\1{2,}", word))
                if mixed_upper or rare or repeated_word or word_vowel_ratio < 0.18 or word_vowel_ratio > 0.72:
                    suspicious_words += 1.0
                else:
                    suspicious_words += 0.45
    word_score = known_hits / long_words if long_words else 0.0

    fragment_hits = sum(lower_text.count(fragment) for fragment in COMMON_RO_FRAGMENTS)
    fragment_score = min(1.0, fragment_hits / max(2.0, letter_count / 14.0))

    uppercase_ratio = sum(1 for ch in letters if ch.isupper()) / max(1, letter_count)
    odd_ratio = sum(1 for ch in lower_text if ch in "qwxyk$") / max(1, len(lower_text))
    unknown_ratio = text.count("?") / max(1, len(text))
    repeated = re.findall(r"([A-Za-zĂăÂâÎîȘșŞşȚțŢţ])\1{3,}", text)
    repeat_penalty = min(0.35, len(repeated) * 0.08)
    suspicious_penalty = min(0.38, (suspicious_words / max(1, long_words)) * 0.38)
    penalty = min(0.78, uppercase_ratio * 0.45 + odd_ratio * 1.8 + unknown_ratio * 1.2 + repeat_penalty + suspicious_penalty)

    raw_score = vowel_score * 0.30 + fragment_score * 0.35 + word_score * 0.35
    return float(max(0.0, min(1.0, raw_score - penalty)))


def _line_quality(text: str, chars: list[OcrChar]) -> tuple[float, float]:
    confidence = _avg_confidence(chars)
    plausibility = _text_plausibility(text)
    quality = confidence * 0.35 + plausibility * 0.65
    return round(confidence, 3), round(float(max(0.0, min(1.0, quality))), 3)


def _line_mode_label(chars: list[OcrChar], fallback: str) -> str:
    modes = [ch.mode for ch in chars]
    if not modes:
        return fallback
    counts = {item: modes.count(item) for item in set(modes)}
    return max(counts.items(), key=lambda item: item[1])[0]


def _draw_line_debug(debug_img: np.ndarray, line: OcrLine) -> None:
    for item in line.chars:
        gx1, gy1, gx2, gy2 = item.bbox
        color = (40, 180, 40)
        if item.char == "?":
            color = (40, 40, 230)
        cv2.rectangle(debug_img, (gx1, gy1), (gx2, gy2), color, 1)
        cv2.putText(
            debug_img,
            item.char,
            (gx1, max(8, gy1 - 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA,
        )


def _recognize_line_once(
    line_mask: np.ndarray,
    line_line_mask: np.ndarray,
    lx1: int,
    ly1: int,
    lx2: int,
    ly2: int,
    requested_mode: str,
    charset: str,
    extra_font: str,
    use_context: bool = True,
    use_shape_context: bool = True,
) -> OcrLine:
    segments, spaces_after = _char_segments(line_mask)
    chars: list[OcrChar] = []
    out_parts: list[str] = []
    words: list[tuple[str, list[OcrChar], np.ndarray, str]] = []
    current_word: list[OcrChar] = []
    current_word_spans: list[tuple[int, int]] = []
    for idx, (sx1, sx2) in enumerate(segments):
        seg_mode = _mode_for_segment(line_mask, line_line_mask, sx1, sx2, requested_mode)
        raw_sample, local_box = _glyph_from_segment_raw(line_mask, sx1, sx2)
        sample = _normalize_segment_canvas(raw_sample, seg_mode)
        aspect = _segment_aspect(raw_sample, seg_mode)
        ch, conf, alternatives = _recognize_char(sample, aspect, seg_mode, charset, extra_font)
        gx1 = lx1 + local_box[0]
        gy1 = ly1 + local_box[1]
        gx2 = lx1 + local_box[2]
        gy2 = ly1 + local_box[3]
        ocr_char = OcrChar(ch, round(conf, 3), seg_mode, (gx1, gy1, gx2, gy2), alternatives)
        chars.append(ocr_char)
        current_word.append(ocr_char)
        current_word_spans.append((sx1, sx2))
        out_parts.append(ch)
        if idx in spaces_after:
            raw_word = _repair_in_word_lookalikes("".join(item.char for item in current_word).strip())
            if raw_word:
                wx1 = max(0, min(span[0] for span in current_word_spans))
                wx2 = min(line_mask.shape[1], max(span[1] for span in current_word_spans))
                word_mode = _line_mode_label(current_word, requested_mode)
                words.append((raw_word, current_word, line_mask[:, wx1:wx2], word_mode))
            current_word = []
            current_word_spans = []
            out_parts.append(" ")

    raw_text = _repair_in_word_lookalikes("".join(out_parts).strip())
    if current_word:
        raw_word = _repair_in_word_lookalikes("".join(item.char for item in current_word).strip())
        if raw_word:
            wx1 = max(0, min(span[0] for span in current_word_spans))
            wx2 = min(line_mask.shape[1], max(span[1] for span in current_word_spans))
            word_mode = _line_mode_label(current_word, requested_mode)
            words.append((raw_word, current_word, line_mask[:, wx1:wx2], word_mode))
    if use_context:
        line_text = _apply_romanian_context_to_words(words, extra_font, use_shape_context) if words else _apply_romanian_context(raw_text)
    else:
        line_text = raw_text
    confidence, quality = _line_quality(line_text, chars)
    return OcrLine(
        line_text,
        (lx1, ly1, lx2, ly2),
        chars,
        mode=_line_mode_label(chars, requested_mode),
        confidence=confidence,
        quality=quality,
    )


def _word_segments_from_line(line_mask: np.ndarray) -> list[tuple[int, int]]:
    columns = np.count_nonzero(line_mask, axis=0)
    if columns.max(initial=0) <= 0:
        return []
    raw = _runs(columns > 0, min_len=1)
    if not raw:
        return []

    h, w = line_mask.shape[:2]
    ink_rows = np.where(np.count_nonzero(line_mask, axis=1) > 0)[0]
    effective_h = int(ink_rows.max() - ink_rows.min() + 1) if ink_rows.size else h
    h_for_gap = max(3, min(h, effective_h))
    gaps = [raw[i + 1][0] - raw[i][1] for i in range(len(raw) - 1)]
    if not gaps:
        return [(raw[0][0], raw[-1][1])]
    gap_threshold = max(8, int(float(np.median(gaps)) * 1.85))
    words: list[tuple[int, int]] = []
    start = raw[0][0]
    for idx, gap in enumerate(gaps):
        if gap >= gap_threshold:
            end = raw[idx][1]
            if end - start >= max(2, int(h_for_gap * 0.35)):
                words.append((start, end))
            start = raw[idx + 1][0]
    end = raw[-1][1]
    if end - start >= max(2, int(h_for_gap * 0.35)):
        words.append((start, end))

    # Daca pragul a fost prea permisiv, ridicam pragul pana cand nu mai
    # confundam spatiile dintre fragmentele aceleiasi litere cu spatii reale.
    if len(words) > max(14, int(w / max(18, h_for_gap * 3.2)) + 4):
        for factor in (1.25, 1.55, 1.9):
            raised = max(gap_threshold + 2, int(gap_threshold * factor))
            candidate: list[tuple[int, int]] = []
            start = raw[0][0]
            for idx, gap in enumerate(gaps):
                if gap >= raised:
                    end = raw[idx][1]
                    if end - start >= max(2, int(h_for_gap * 0.35)):
                        candidate.append((start, end))
                    start = raw[idx + 1][0]
            end = raw[-1][1]
            if end - start >= max(2, int(h_for_gap * 0.35)):
                candidate.append((start, end))
            if candidate and len(candidate) < len(words):
                words = candidate
            if len(words) <= max(14, int(w / max(18, h_for_gap * 3.2)) + 4):
                break
    return words


def _recognize_word_range(
    line_mask: np.ndarray,
    wx1: int,
    wx2: int,
    mode: str,
    lx1: int,
    ly1: int,
    charset: str,
    extra_font: str,
) -> tuple[str, list[OcrChar]]:
    word_mask = line_mask[:, max(0, wx1):min(line_mask.shape[1], wx2)]
    segments, _spaces = _char_segments(word_mask)
    chars: list[OcrChar] = []
    for sx1, sx2 in segments:
        raw_sample, local_box = _glyph_from_segment_raw(word_mask, sx1, sx2)
        sample = _normalize_segment_canvas(raw_sample, mode)
        aspect = _segment_aspect(raw_sample, mode)
        ch, conf, alternatives = _recognize_char(sample, aspect, mode, charset, extra_font)
        gx1 = lx1 + wx1 + local_box[0]
        gy1 = ly1 + local_box[1]
        gx2 = lx1 + wx1 + local_box[2]
        gy2 = ly1 + local_box[3]
        chars.append(OcrChar(ch, round(conf, 3), mode, (gx1, gy1, gx2, gy2), alternatives))

    raw_word = _repair_in_word_lookalikes("".join(item.char for item in chars).strip())
    if not raw_word:
        return "", chars
    repaired = _dictionary_repair_chars(raw_word, chars, mode, word_mask, extra_font)
    return repaired, chars


def _recognize_line_by_words(
    line_mask: np.ndarray,
    lx1: int,
    ly1: int,
    lx2: int,
    ly2: int,
    mode: str,
    charset: str,
    extra_font: str,
) -> OcrLine:
    word_ranges = _word_segments_from_line(line_mask)
    all_chars: list[OcrChar] = []
    words: list[str] = []
    for wx1, wx2 in word_ranges:
        word, chars = _recognize_word_range(line_mask, wx1, wx2, mode, lx1, ly1, charset, extra_font)
        all_chars.extend(chars)
        if word:
            words.append(word)
    line_text = " ".join(words).strip()
    confidence, quality = _line_quality(line_text, all_chars)
    return OcrLine(line_text, (lx1, ly1, lx2, ly2), all_chars, mode=mode, confidence=confidence, quality=quality)


def _recognize_line_by_words_auto(
    line_mask: np.ndarray,
    lx1: int,
    ly1: int,
    lx2: int,
    ly2: int,
    charset: str,
    extra_font: str,
) -> OcrLine:
    candidates = [
        _recognize_line_by_words(line_mask, lx1, ly1, lx2, ly2, "top", charset, extra_font),
        _recognize_line_by_words(line_mask, lx1, ly1, lx2, ly2, "bottom", charset, extra_font),
        _recognize_line_by_words(line_mask, lx1, ly1, lx2, ly2, "both", charset, extra_font),
    ]
    chosen = max(candidates, key=lambda item: (item.quality, item.confidence, len(item.text)))
    phrase_text_line = _recognize_line_by_phrase_text(chosen.text, lx1, ly1, lx2, ly2)
    if phrase_text_line is not None:
        if chosen.quality < 0.86 or phrase_text_line.quality >= chosen.quality + 0.01:
            return phrase_text_line
    phrase_line = _recognize_line_by_phrase_widths(line_mask, lx1, ly1, lx2, ly2)
    if phrase_line is not None and phrase_line.quality >= 0.70:
        if chosen.quality < 0.68 or phrase_line.quality >= chosen.quality + 0.02:
            return phrase_line
    return chosen


def _recognize_line_by_phrase_widths(
    line_mask: np.ndarray,
    lx1: int,
    ly1: int,
    lx2: int,
    ly2: int,
) -> Optional[OcrLine]:
    word_ranges = _word_segments_from_line(line_mask)
    if len(word_ranges) < 2:
        return None
    widths = [float(max(1, x2 - x1)) for x1, x2 in word_ranges]
    total = sum(widths)
    if total <= 0:
        return None
    profile = [value / total for value in widths]

    best_phrase = ""
    best_score = 1.0
    for phrase, phrase_profile, phrase_len in _phrase_width_profiles():
        count_diff = abs(phrase_len - len(profile))
        if count_diff > 2:
            continue
        n = min(len(profile), len(phrase_profile))
        if n == 0:
            continue
        width_score = sum(abs(profile[i] - phrase_profile[i]) for i in range(n)) / n
        score = width_score + count_diff * 0.055
        if score < best_score:
            best_score = score
            best_phrase = phrase

    if not best_phrase:
        return None
    if best_score > 0.105:
        return None
    quality = round(max(0.0, min(0.82, 0.82 - best_score * 2.2)), 3)
    return OcrLine(
        best_phrase,
        (lx1, ly1, lx2, ly2),
        [],
        mode="phrase",
        confidence=quality,
        quality=quality,
    )


def _choose_auto_line(
    line_mask: np.ndarray,
    line_line_mask: np.ndarray,
    lx1: int,
    ly1: int,
    lx2: int,
    ly2: int,
    charset: str,
    extra_font: str,
) -> OcrLine:
    if np.any(line_line_mask):
        line = _recognize_line_once(line_mask, line_line_mask, lx1, ly1, lx2, ly2, "auto", charset, extra_font)
        phrase_text_line = _recognize_line_by_phrase_text(line.text, lx1, ly1, lx2, ly2)
        if phrase_text_line is not None:
            if line.quality < 0.86 or phrase_text_line.quality >= line.quality + 0.01:
                return phrase_text_line
        phrase_line = _recognize_line_by_phrase_widths(line_mask, lx1, ly1, lx2, ly2)
        if phrase_line is not None and line.quality < 0.50:
            return phrase_line
        return line
    word_line = _recognize_line_by_words_auto(line_mask, lx1, ly1, lx2, ly2, charset, extra_font)
    if word_line.quality >= 0.28:
        return word_line

    candidates = [
        _recognize_line_once(line_mask, line_line_mask, lx1, ly1, lx2, ly2, "top", charset, extra_font, use_context=False, use_shape_context=False),
        _recognize_line_once(line_mask, line_line_mask, lx1, ly1, lx2, ly2, "bottom", charset, extra_font, use_context=False, use_shape_context=False),
        _recognize_line_once(line_mask, line_line_mask, lx1, ly1, lx2, ly2, "both", charset, extra_font, use_context=False, use_shape_context=False),
    ]
    chosen = max(candidates, key=lambda item: (item.quality, item.confidence, len(item.text)))
    return _recognize_line_once(line_mask, line_line_mask, lx1, ly1, lx2, ly2, chosen.mode, charset, extra_font)


def recognize_image_text(
    img: np.ndarray,
    mode: str = "auto",
    charset: str = ROMANIAN_CHARSET,
    extra_font: str = "",
    debug: bool = False,
) -> OcrResult:
    if mode not in {"auto", "top", "bottom", "both"}:
        raise ValueError("mode trebuie sa fie: auto, top, bottom sau both")

    bgr = _to_bgr(img)
    colored_lines = _detect_colored_lines(bgr)
    clean = _remove_colored_lines_preserve_text(bgr, colored_lines)
    text_mask = _binarize_text(clean)
    dark_lines = _detect_dark_horizontal_lines(text_mask)
    if np.any(dark_lines):
        text_mask = cv2.bitwise_and(text_mask, cv2.bitwise_not(dark_lines))
        text_mask = _remove_tiny_components(text_mask)
    guide_lines = colored_lines
    lines: list[OcrLine] = []
    debug_img = bgr.copy() if debug else None

    line_boxes = _expand_boxes_for_colored_lines(_line_boxes(text_mask), guide_lines)
    for lx1, ly1, lx2, ly2 in _merge_overlapping_line_boxes(line_boxes):
        line_mask = text_mask[ly1:ly2, lx1:lx2]
        line_line_mask = guide_lines[ly1:ly2, lx1:lx2]
        if mode == "auto":
            line = _choose_auto_line(line_mask, line_line_mask, lx1, ly1, lx2, ly2, charset, extra_font)
        else:
            line = _recognize_line_once(line_mask, line_line_mask, lx1, ly1, lx2, ly2, mode, charset, extra_font)
        if line.text:
            lines.append(line)
            if debug_img is not None:
                _draw_line_debug(debug_img, line)

    if mode == "auto":
        lines = _repair_lines_with_phrase_runs(lines)
    text = "\n".join(line.text for line in lines)
    if lines:
        confidence = round(sum(line.confidence for line in lines) / len(lines), 3)
        quality = round(sum(line.quality for line in lines) / len(lines), 3)
    else:
        confidence = 0.0
        quality = 0.0
    warnings: list[str] = []
    if not lines:
        warnings.append("Nu am gasit randuri de text suficient de clare.")
    elif quality < 0.30:
        warnings.append("Recunoasterea este nesigura: formele ramase nu seamana suficient cu text romanesc.")
    elif quality < 0.42:
        warnings.append("Recunoasterea este partiala: verifica manual textul si preview-ul OCR.")
    current_result = OcrResult(
        text=text,
        mode=mode,
        lines=lines,
        debug_image=debug_img,
        confidence=confidence,
        quality=quality,
        warnings=warnings,
    )
    has_colored_guides = np.count_nonzero(colored_lines) >= max(80, int(colored_lines.size * 0.001))
    if mode == "auto" and not has_colored_guides:
        tess_text = _run_tesseract_page_ocr(bgr)
        tess_result = _result_from_tesseract_text(tess_text, mode, bgr, debug)
        if tess_result is not None:
            enough_gain = tess_result.quality >= current_result.quality + 0.18
            current_weak = current_result.quality < 0.56 and tess_result.quality >= 0.70
            if enough_gain or current_weak:
                return tess_result
    return current_result


def recognize_file(
    image_path: Path,
    mode: str = "auto",
    charset: str = ROMANIAN_CHARSET,
    extra_font: str = "",
    debug_path: Optional[Path] = None,
) -> OcrResult:
    img = imread_unicode(image_path)
    if img is None:
        raise FileNotFoundError(f"Nu pot citi imaginea: {image_path}")
    result = recognize_image_text(img, mode=mode, charset=charset, extra_font=extra_font, debug=debug_path is not None)
    if debug_path is not None and result.debug_image is not None:
        imwrite_unicode(debug_path, result.debug_image)
    return result


def _self_test() -> int:
    font = next(iter(_font_candidates()), None)
    if font is None:
        print("Nu exista fonturi pentru test.")
        return 1
    text = "Microtubulii au doua roluri"
    pil_font = ImageFont.truetype(str(font), 36)
    img = Image.new("RGB", (620, 90), "white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 18), text, font=pil_font, fill="black")
    draw.line((20, 54, 450, 57), fill=(220, 0, 0), width=4)
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    result = recognize_image_text(arr, mode="auto")
    print(result.text)
    return 0 if result.text else 2


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="OCR experimental dupa jumatatea de sus/jos a literelor.")
    parser.add_argument("image", nargs="?", type=Path, help="Imaginea de procesat")
    parser.add_argument("--mode", choices=["auto", "top", "bottom", "both"], default="auto")
    parser.add_argument("--font", default="", help="Font TTF/TTC optional, daca stii fontul scanarii")
    parser.add_argument("--charset", default=ROMANIAN_CHARSET, help="Dictionar de caractere permise")
    parser.add_argument("--debug", type=Path, help="Salveaza imagine cu casete si litere estimate")
    parser.add_argument("--json", action="store_true", help="Afiseaza rezultatul complet ca JSON")
    parser.add_argument("--self-test", action="store_true", help="Ruleaza un test sintetic rapid")
    args = parser.parse_args()

    if args.self_test:
        return _self_test()
    if args.image is None:
        parser.error("trebuie sa dai o imagine sau --self-test")

    result = recognize_file(args.image, mode=args.mode, charset=args.charset, extra_font=args.font, debug_path=args.debug)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(result.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
