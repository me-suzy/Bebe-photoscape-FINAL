# -*- coding: utf-8 -*-
import cv2
import numpy as np
from pathlib import Path
import sys
import io

# Fix encoding pentru output în Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')


def detect_red_lines(img):
    """
    Detecteaza liniile rosii de subliniere folosind mai multe metode.
    Returneaza o masca binara unde 255 = linie rosie detectata.
    """
    # Convertim in HSV pentru detectare mai precisa
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Definim intervalele pentru rosu in HSV (rosu apare la 0-10 si 160-180)
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    
    # Cream masti pentru ambele intervale de rosu
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(mask1, mask2)
    
    # Detectare bazata pe saturatie (liniile colorate au saturatie mare)
    s = hsv[:, :, 1]
    saturation_mask = (s > 60).astype(np.uint8) * 255
    
    # Combinam mastile
    combined_mask = cv2.bitwise_and(red_mask, saturation_mask)
    
    # Detectăm liniile orizontale folosind morfologie
    # Kernel orizontal pentru a detecta liniile
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
    lines_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, h_kernel)
    
    # Detectăm și liniile la unghiuri mici
    for angle in [-8, -5, -3, 3, 5, 8]:
        length = 50
        rad = np.deg2rad(angle)
        dx = int(length * np.cos(rad))
        dy = int(length * np.sin(rad))
        kernel_size = max(abs(dx), abs(dy)) + 1
        kernel = np.zeros((kernel_size * 2 + 1, kernel_size * 2 + 1), dtype=np.uint8)
        cv2.line(kernel, (kernel_size - dx, kernel_size - dy), 
                 (kernel_size + dx, kernel_size + dy), 1, 2)
        lines_angle = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        lines_mask = cv2.bitwise_or(lines_mask, lines_angle)
    
    # Dilatam masca pentru a acoperi complet liniile (inclusiv marginile)
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 8))
    lines_mask = cv2.dilate(lines_mask, dilate_kernel, iterations=2)
    
    return lines_mask


def remove_red_lines_inpaint(img, lines_mask):
    """
    Elimina liniile rosii folosind inpainting - inlocuieste pixelii rosii
    cu pixelii din jurul lor (background).
    """
    # Inpainting pentru a umple zonele cu linii roșii
    result = cv2.inpaint(img, lines_mask, 3, cv2.INPAINT_TELEA)
    return result


def remove_red_lines_replace(img, lines_mask):
    """
    Elimina liniile rosii prin inlocuirea lor cu culoarea de fundal.
    Foloseste mediana pixelilor din jur pentru a determina culoarea de fundal.
    """
    result = img.copy()
    lines_mask_bool = lines_mask > 0
    
    # Pentru fiecare pixel marcat ca linie rosie, inlocuim cu mediana din jur
    # Folosim un kernel pentru a calcula mediana pixelilor vecini
    kernel_size = 5
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    
    # Calculăm mediana pentru fiecare canal
    for c in range(3):
        channel = result[:, :, c]
        # Mediana filtrată pentru a obține culoarea de fundal
        median = cv2.medianBlur(channel, kernel_size)
        result[:, :, c][lines_mask_bool] = median[lines_mask_bool]
    
    return result


def remove_shadows(img, gamma=2.5, threshold=170):
    """
    Elimina shadow/ghost text prin gamma correction.
    Gamma > 1 impinge tonurile intermediare (shadow) spre alb.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
    gamma_corrected = cv2.LUT(gray, table)
    
    _, result = cv2.threshold(gamma_corrected, threshold, 255, cv2.THRESH_BINARY)
    return result


def process_image(image_path, output_path=None, method='inpaint'):
    """
    Proceseaza imaginea: elimina umbrele si liniile rosii de subliniere.
    
    Args:
        image_path: Calea catre imaginea de procesat
        output_path: Calea pentru salvare (None = auto-generat)
        method: 'inpaint' sau 'replace' - metoda de eliminare a liniilor rosii
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Nu s-a putut încărca: {image_path}")
    
    print(f"Procesare: {Path(image_path).name}")
    
    # Pasul 1: Eliminam liniile rosii PRIMA DATA (inainte de eliminarea umbrelor)
    print("  -> Detectare si eliminare liniilor rosii...")
    lines_mask = detect_red_lines(img)
    
    if np.any(lines_mask > 0):
        if method == 'inpaint':
            img_no_red = remove_red_lines_inpaint(img, lines_mask)
        else:
            img_no_red = remove_red_lines_replace(img, lines_mask)
        print(f"    Detectate si eliminate liniile rosii (metoda: {method})")
    else:
        img_no_red = img
        print("    Nu s-au detectat linii rosii")
    
    # Pasul 2: Eliminam umbrele
    print("  -> Eliminare umbre...")
    result = remove_shadows(img_no_red, gamma=2.5, threshold=170)
    
    if output_path is None:
        p = Path(image_path)
        output_path = p.parent / f"{p.stem}_processed{p.suffix}"
    
    cv2.imwrite(str(output_path), result)
    print(f"  [OK] Salvat: {output_path}")
    
    return result


if __name__ == "__main__":
    import sys
    
    # Calea catre imaginea specificata
    image_path = r"e:\Carte\BB\17 - Site Leadership\alte\Ionel Balauta\Aryeht\Task 1 - Traduce tot site-ul\Doar Google Web\Andreea\Meditatii\2023\Edit Text Images (Remove shadows + Remove red LInes)\imagine_noua.jpg"
    
    # Verificăm dacă există argumente din linia de comandă
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    
    # Metoda de eliminare: 'inpaint' sau 'replace'
    method = 'inpaint'
    if len(sys.argv) > 2:
        method = sys.argv[2]
    
    print("=" * 60)
    print("PROCESARE IMAGINE - Eliminare umbre si linii rosii")
    print("=" * 60)
    
    try:
        process_image(image_path, method=method)
        print("\n" + "=" * 60)
        print("GATA! Imaginea a fost procesata cu succes.")
        print("=" * 60)
    except Exception as e:
        print(f"\nEROARE: {e}")
        import traceback
        traceback.print_exc()

