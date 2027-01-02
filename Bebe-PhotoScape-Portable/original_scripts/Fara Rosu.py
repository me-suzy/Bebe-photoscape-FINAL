# -*- coding: utf-8 -*-
"""
Fara Rosu.py - scoate fundalul rosu (si derivatele: roz, rosu inchis, caramiziu,
portocaliu) de sub text, pastrand literele.

De ce nu ajunge canalul R: JPEG-ul tine culoarea la jumatate de rezolutie, deci
in canalul R literele de pe rosu ies gri si neclare, cu chenar in jurul casetei.
LUMINANTA este insa la rezolutie intreaga. Aici o citim direct din fisier si o
impartim la luminanta fundalului rosu din jur: rosul devine alb, litera ramane neagra.

Folosire:
    python "Fara Rosu.py"                          -> INPUT, toate variantele
    python "Fara Rosu.py" <fisier|folder> [iesire] [varianta]

Variante:
    1_simplu    canalul R, metoda clasica (pentru comparatie)
    2_fidel     luminanta corectata, tonuri naturale
    3_clar      ca 2, dar literele de pe rosu au acelasi negru ca restul paginii
    4_alb_negru toata pagina strict alb / negru
    5_bold      ca 3, cu literele putin mai groase pe toata pagina
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

INPUT = r"G:\Colectia EMINESCIANA"
OUTPUT = ""            # gol = subfolderul "Fara Rosu" langa imagini
VARIANTE = ["1_simplu", "2_fidel", "3_clar", "4_alb_negru", "5_bold"]
MIN_CROMA = 30         # cat de colorat trebuie sa fie un pixel ca sa fie "rosu"
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def citeste(path, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), flag)


def luminanta(bgr, path=None):
    """Luminanta reala din JPEG. Recalculata din BGR ar fi gresita pe rosu, unde
    valorile negative de G si B au fost taiate la 0."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if path is not None and Path(path).is_file():
        y = citeste(path, cv2.IMREAD_GRAYSCALE)
        # doar daca fisierul este chiar imaginea primita (nerotita, nemodificata)
        if y is not None and y.shape == g.shape and cv2.absdiff(y, g).mean() < 6:
            return y
    return g


def masca_rosu(bgr):
    """Pixelii din familia rosu + cat de colorati sunt."""
    mx, mn = bgr.max(axis=2), bgr.min(axis=2)
    croma = cv2.subtract(mx, mn)
    h = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 0]
    m = ((h <= 17) | (h >= 160)) & (croma >= MIN_CROMA)
    return m.astype(np.uint8), croma


def scoate_rosu(bgr, path=None):
    """-> (pagina 0..1 cu rosul devenit alb, zona corectata)"""
    y = luminanta(bgr, path).astype(np.float32)
    m, croma = masca_rosu(bgr)
    if not m.any():
        return y / 255.0, np.zeros(y.shape, bool)
    k3 = np.ones((3, 3), np.uint8)
    # luminanta fundalului rosu, locala: conteaza mai ales pixelii cei mai colorati
    w = (croma.astype(np.float32) / 255.0) ** 4 * m * (0.02 + cv2.erode(m, k3))
    sig = max(6.0, bgr.shape[1] / 200.0)
    num = cv2.GaussianBlur(y * w, (0, 0), sig)
    den = cv2.GaussianBlur(w, (0, 0), sig)
    fond = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 255.0)
    # caseta intreaga: umplem gaurile literelor, plus marginea de 1 px
    zona = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    zona = cv2.dilate(zona, k3).astype(bool)
    out = y / 255.0
    out[zona] = np.minimum(y[zona] / np.maximum(fond[zona], 20.0), 1.0)
    return out, zona


def contrast(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0, 1)


def fara_firicele(x, zona, miez=0.35):
    """Sterge resturile JPEG din jurul fostelor casete: o pata ramane doar daca
    are un miez cu adevarat negru (punctele si diacriticele au, zgomotul nu)."""
    _, lbl = cv2.connectedComponents((x < 0.97).astype(np.uint8), connectivity=8)
    bun = np.zeros(lbl.max() + 1, bool)
    bun[lbl[x < miez]] = True
    jur = cv2.dilate(zona.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    x[jur & ~bun[lbl]] = 1.0
    return x


def u8(x):
    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def proc_fara_rosu(bgr, path=None, varianta="3_clar"):
    if varianta == "1_simplu":
        m, _ = masca_rosu(bgr)
        zona = cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0
        return np.where(zona, bgr[..., 2], cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    pag, zona = scoate_rosu(bgr, path)
    if varianta == "2_fidel":
        return u8(pag)
    clar = pag.copy()
    clar[zona] = contrast(pag[zona], 0.25, 0.75)
    if zona.any():
        clar = fara_firicele(clar, zona)
    if varianta == "3_clar":
        return u8(clar)
    if varianta == "4_alb_negru":
        return np.where(clar < 0.5, 0, 255).astype(np.uint8)
    if varianta == "5_bold":
        g = u8(contrast(clar, 0.1, 0.9))
        gros = cv2.erode(g, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        return cv2.addWeighted(g, 0.45, gros, 0.55, 0)
    raise ValueError("Varianta necunoscuta: " + varianta)


def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else INPUT)
    files = [src] if src.is_file() else sorted(
        p for p in src.iterdir() if p.suffix.lower() in EXT)
    baza = src.parent if src.is_file() else src
    out = Path(sys.argv[2] if len(sys.argv) > 2 else (OUTPUT or baza / "Fara Rosu"))
    variante = [sys.argv[3]] if len(sys.argv) > 3 else VARIANTE
    for v in variante:
        (out / v).mkdir(parents=True, exist_ok=True)

    def una(p):
        img = citeste(p)
        if img is None:
            return f"Nu pot citi: {p.name}"
        for v in variante:
            ok, buf = cv2.imencode(".jpg", proc_fara_rosu(img, p, v),
                                   [cv2.IMWRITE_JPEG_QUALITY, 95])
            buf.tofile(str(out / v / (p.stem + ".jpg")))
        return f"OK {p.name}"

    with ThreadPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(una, files), 1):
            print(f"[{i}/{len(files)}] {r}")
    print("Gata:", out)


if __name__ == "__main__":
    main()
