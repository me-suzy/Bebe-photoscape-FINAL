# -*- coding: utf-8 -*-
"""
Rosu Bold.py - scoate fundalul rosu (si derivatele: roz, rosu inchis, caramiziu,
portocaliu) de sub text, pastrand literele.
Literele ies putin mai groase pe toata pagina.

JPEG-ul tine culoarea la jumatate de rezolutie, dar luminanta la rezolutie
intreaga. De aceea citim luminanta direct din fisier si o impartim la luminanta
fundalului rosu din jur: rosul devine alb, litera ramane neagra si clara.

Folosire:
    python "Rosu Bold.py"                            -> folderul INPUT
    python "Rosu Bold.py" <fisier|folder> [iesire]
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

INPUT = r"G:\Colectia EMINESCIANA"
OUTPUT = ""            # gol = subfolderul "Rosu Bold" langa imagini
MIN_CROMA = 30         # cat de colorat trebuie sa fie un pixel ca sa fie "rosu"
GROSIME = 0.55         # 0 = fara ingrosare, 1 = maxim
JPEG_QUALITY = 95
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def citeste(path, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), flag)


def luminanta(bgr, path=None):
    """Luminanta reala din JPEG. Recalculata din BGR ar fi gresita pe rosu, unde
    valorile negative de G si B au fost taiate la 0."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if path is not None and Path(path).suffix.lower() in {".jpg", ".jpeg"} and Path(path).is_file():
        for flag in (cv2.IMREAD_GRAYSCALE, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION):
            y = citeste(path, flag)
            # doar daca fisierul este chiar imaginea primita (nerotita, nemodificata)
            if y is not None and y.shape == g.shape and cv2.absdiff(y, g).mean() < 6:
                return y
    return g


def masca_rosu(bgr):
    """Pixelii din familia rosu + cat de colorati sunt."""
    croma = cv2.subtract(bgr.max(axis=2), bgr.min(axis=2))
    h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 0]
    m = ((h <= 17) | (h >= 160)) & (croma >= MIN_CROMA)
    return m.astype(np.uint8), croma


def luminanta_fond(y, m, croma):
    """Luminanta locala a fundalului rosu; conteaza mai ales pixelii cei mai
    colorati. Pe pagini foarte mari se calculeaza pe o copie redusa."""
    lut = ((np.arange(256, dtype=np.float32) / 255.0) ** 4)
    w = lut[croma] * m * (0.02 + cv2.erode(m, np.ones((3, 3), np.uint8)).astype(np.float32))
    yw = y * w
    H, W = y.shape
    if W > 2500:
        dim = (1650, max(1, round(H * 1650 / W)))
        w = cv2.resize(w, dim, interpolation=cv2.INTER_AREA)
        yw = cv2.resize(yw, dim, interpolation=cv2.INTER_AREA)
    sig = max(6.0, w.shape[1] / 200.0)
    num = cv2.GaussianBlur(yw, (0, 0), sig)
    den = cv2.GaussianBlur(w, (0, 0), sig)
    fond = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 255.0).astype(np.float32)
    return fond if fond.shape == y.shape else cv2.resize(fond, (W, H), interpolation=cv2.INTER_LINEAR)


def fara_firicele(x, zona, miez=0.35):
    """Sterge resturile JPEG din jurul fostelor casete: o pata ramane doar daca
    are un miez cu adevarat negru (punctele si diacriticele au, zgomotul nu)."""
    _, lbl = cv2.connectedComponents((x < 0.97).astype(np.uint8), connectivity=8)
    bun = np.zeros(lbl.max() + 1, bool)
    bun[lbl[x < miez]] = True
    jur = cv2.dilate(zona.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    x[jur & ~bun[lbl]] = 1.0
    return x


def contrast(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)


def u8(x):
    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def scoate_rosu(bgr, path=None):
    """-> pagina 0..1, cu rosul devenit alb si literele la fel de negre ca restul."""
    y = luminanta(bgr, path)
    m, croma = masca_rosu(bgr)
    pag = y.astype(np.float32) / 255.0
    if not m.any():
        return pag
    fond = luminanta_fond(y, m, croma)
    # caseta intreaga: umplem gaurile literelor, plus marginea de 1 px
    zona = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    zona = cv2.dilate(zona, np.ones((3, 3), np.uint8)).astype(bool)
    curat = np.minimum(y[zona] / np.maximum(fond[zona], 20.0), 1.0)
    pag[zona] = contrast(curat, 0.25, 0.75)
    return fara_firicele(pag, zona)


def process(bgr, path=None):
    """Imagine BGR uint8 -> pagina gri uint8. 'path' = fisierul sursa (optional)."""
    g = u8(contrast(scoate_rosu(bgr, path), 0.1, 0.9))
    # 1 px pe pagini obisnuite, proportional mai mult pe scanari foarte mari
    r = max(1, bgr.shape[1] // 1650)
    forma = cv2.MORPH_CROSS if r == 1 else cv2.MORPH_ELLIPSE
    gros = cv2.erode(g, cv2.getStructuringElement(forma, (2 * r + 1, 2 * r + 1)))
    return cv2.addWeighted(g, 1.0 - GROSIME, gros, GROSIME, 0)



def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else INPUT)
    files = [src] if src.is_file() else sorted(
        p for p in src.iterdir() if p.suffix.lower() in EXT)
    baza = src.parent if src.is_file() else src
    out = Path(sys.argv[2] if len(sys.argv) > 2 else (OUTPUT or baza / "Rosu Bold"))
    out.mkdir(parents=True, exist_ok=True)

    def una(p):
        img = citeste(p)
        if img is None:
            return f"Nu pot citi: {p.name}"
        _, buf = cv2.imencode(".jpg", process(img, p), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        buf.tofile(str(out / (p.stem + ".jpg")))
        return f"OK {p.name}"

    with ThreadPoolExecutor(3) as ex:
        for i, r in enumerate(ex.map(una, files), 1):
            print(f"[{i}/{len(files)}] {r}")
    print("Gata:", out)


if __name__ == "__main__":
    main()
