import cv2
import numpy as np
from pathlib import Path

INPUT_DIR = Path(r"g:\Colectia EMINESCIANA")
OUTPUT_DIR = Path(r"g:\Colectia EMINESCIANA\Output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def procesare_rapida(img_path):
    # 1. Citire imagine
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None: return

    # 2. Threshold Otsu (detectează automat pragul dintre text și fundalul negru)
    # Folosim THRESH_BINARY deoarece textul e mai deschis decât fundalul
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 3. Eliminare zgomot "purici" (Deschidere morfologică)
    # Folosim un kernel mic de 2x2 pentru a nu șterge literele subțiri
    kernel = np.ones((2,2), np.uint8)
    clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # 4. Inversare pentru a avea text negru pe fundal alb pur
    final = cv2.bitwise_not(clean)

    return final

# Procesare în buclă
for path in INPUT_DIR.glob("*.jpg"): # sau *.png
    print(f"Procesez: {path.name}")
    rezultat = procesare_rapida(path)
    if rezultat is not None:
        cv2.imwrite(str(OUTPUT_DIR / path.name), rezultat)

print("Gata!")
