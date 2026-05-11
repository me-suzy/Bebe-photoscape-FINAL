# -*- coding: utf-8 -*-
import cv2
import numpy as np
from pathlib import Path
import sys

try:
    if sys.platform == 'win32' and hasattr(sys.stdout, 'buffer'):
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except:
    pass


def detect_colored_lines(img):
    """Detecteaza liniile colorate"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    mask_red1 = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([10, 255, 255]))
    mask_red2 = cv2.inRange(hsv, np.array([160, 50, 50]), np.array([180, 255, 255]))
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)
    
    mask_blue = cv2.inRange(hsv, np.array([100, 50, 50]), np.array([130, 255, 255]))
    mask_green = cv2.inRange(hsv, np.array([35, 50, 50]), np.array([85, 255, 255]))
    mask_yellow = cv2.inRange(hsv, np.array([20, 50, 50]), np.array([35, 255, 255]))
    
    combined_mask = cv2.bitwise_or(mask_red, mask_blue)
    combined_mask = cv2.bitwise_or(combined_mask, mask_green)
    combined_mask = cv2.bitwise_or(combined_mask, mask_yellow)
    
    s = hsv[:, :, 1]
    saturation_mask = (s > 40).astype(np.uint8) * 255
    combined_mask = cv2.bitwise_and(combined_mask, saturation_mask)
    
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 1))
    lines_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, h_kernel)
    
    for angle in [-10, -7, -5, -3, 3, 5, 7, 10]:
        length = 30
        rad = np.deg2rad(angle)
        dx = int(length * np.cos(rad))
        dy = int(length * np.sin(rad))
        kernel_size = max(abs(dx), abs(dy)) + 1
        kernel = np.zeros((kernel_size * 2 + 1, kernel_size * 2 + 1), dtype=np.uint8)
        cv2.line(kernel, (kernel_size - dx, kernel_size - dy), 
                 (kernel_size + dx, kernel_size + dy), 1, 2)
        lines_angle = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        lines_mask = cv2.bitwise_or(lines_mask, lines_angle)
    
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
    lines_mask = cv2.dilate(lines_mask, dilate_kernel, iterations=1)
    
    return lines_mask


def remove_lines_preserve_text(img, lines_mask):
    """Elimina liniile colorate PASTRAND textul intact"""
    result = img.copy()
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    text_mask = gray < 100
    
    bg_mask = (gray > 200) & (lines_mask == 0)
    if np.any(bg_mask):
        bg_color = np.mean(img[bg_mask], axis=0).astype(np.uint8)
    else:
        bg_color = np.array([240, 240, 240], dtype=np.uint8)
    
    lines_bool = lines_mask > 0
    replace_mask = lines_bool & (~text_mask)
    result[replace_mask] = bg_color
    
    overlap_mask = lines_bool & text_mask
    if np.any(overlap_mask):
        gray_value = gray[overlap_mask]
        result[overlap_mask, 0] = gray_value
        result[overlap_mask, 1] = gray_value
        result[overlap_mask, 2] = gray_value
    
    return result


def apply_photoscape_settings(img):
    """Aplica setarile PhotoScape X pentru text clar"""
    img_float = img.astype(np.float32) / 255.0
    
    # Temperature 3000
    img_float[:, :, 0] = img_float[:, :, 0] * 0.6
    img_float[:, :, 2] = np.clip(img_float[:, :, 2] * 1.2, 0, 1)
    
    # Whites -100
    white_threshold = 0.85
    white_mask = np.mean(img_float, axis=2) > white_threshold
    for c in range(3):
        channel = img_float[:, :, c]
        channel[white_mask] = channel[white_mask] * 0.9
        img_float[:, :, c] = channel
    
    # Darken Highlights 100
    highlights = np.mean(img_float, axis=2) > 0.7
    for c in range(3):
        channel = img_float[:, :, c]
        channel[highlights] = channel[highlights] * 0.85
        img_float[:, :, c] = channel
    
    # Contrast 100
    mean_val = 0.5
    contrast_factor = 1.5
    img_float = (img_float - mean_val) * contrast_factor + mean_val
    img_float = np.clip(img_float, 0, 1)
    
    # Burn 100
    burn_mask = np.mean(img_float, axis=2) < 0.6
    for c in range(3):
        channel = img_float[:, :, c]
        channel[burn_mask] = channel[burn_mask] * 0.7
        img_float[:, :, c] = channel
    
    # Saturation
    hsv = cv2.cvtColor((img_float * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.3, 0, 255)
    img_float = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    
    result = (np.clip(img_float, 0, 1) * 255).astype(np.uint8)
    return result


def make_text_bold_and_sharp(img):
    """Face textul mai gros (bold) si mai clar (sharp)"""
    
    # 1. SHARPENING - margini mai clare
    # Unsharp mask: original + (original - blur) * amount
    blur = cv2.GaussianBlur(img, (0, 0), 2)
    sharpened = cv2.addWeighted(img, 1.5, blur, -0.5, 0)
    
    # 2. BOLD - ingroasam textul negru
    # Convertim la LAB pentru a lucra pe luminozitate
    lab = cv2.cvtColor(sharpened, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0]
    
    # Detectam textul (zonele intunecate)
    text_threshold = 80  # pixeli cu L < 80 sunt text
    text_mask = l_channel < text_threshold
    
    # Dilatam masca textului pentru efect bold
    bold_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    text_mask_dilated = cv2.dilate(text_mask.astype(np.uint8), bold_kernel, iterations=1)
    
    # Aplicam textul bold: unde e text dilated, facem mai inchis
    # Pastram culoarea originala dar reducem luminozitatea
    new_l = l_channel.copy()
    
    # Zonele noi de text (din dilatare) le facem la fel de inchise ca textul original
    new_text_pixels = (text_mask_dilated > 0) & (~text_mask)
    if np.any(new_text_pixels):
        # Media luminozitatii textului original
        avg_text_l = np.mean(l_channel[text_mask]) if np.any(text_mask) else 30
        new_l[new_text_pixels] = avg_text_l
    
    # Facem textul existent putin mai inchis
    new_l[text_mask] = np.clip(l_channel[text_mask] * 0.8, 0, 255).astype(np.uint8)
    
    lab[:, :, 0] = new_l
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    # 3. CONTRAST FINAL pe text
    # Crestem contrastul doar pe zonele de text
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    dark_mask = gray < 120
    
    result_float = result.astype(np.float32)
    result_float[dark_mask] = result_float[dark_mask] * 0.85  # mai inchis
    result = np.clip(result_float, 0, 255).astype(np.uint8)
    
    return result


def process_image(image_path, output_path):
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Nu s-a putut incarca: {image_path}")
    
    print(f"  Procesare: {Path(image_path).name}")
    
    # Pasul 1: Eliminam liniile colorate PASTRAND textul
    lines_mask = detect_colored_lines(img)
    
    if np.any(lines_mask > 0):
        img_no_lines = remove_lines_preserve_text(img, lines_mask)
        print("    -> Linii colorate eliminate")
    else:
        img_no_lines = img
    
    # Pasul 2: Aplicam setarile PhotoScape
    img_photoscape = apply_photoscape_settings(img_no_lines)
    print("    -> Setari PhotoScape aplicate")
    
    # Pasul 3: Bold + Sharpening
    result = make_text_bold_and_sharp(img_photoscape)
    print("    -> Text bold si sharpened")
    
    cv2.imwrite(str(output_path), result)
    print(f"    [OK] Salvat: {output_path}")
    
    return result


def process_folder(input_folder, output_folder):
    input_path = Path(input_folder)
    output_path = Path(output_folder)
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
    images = []
    for ext in extensions:
        images.extend(input_path.glob(ext))
        images.extend(input_path.glob(ext.upper()))
    
    images = sorted(set(images))
    
    if not images:
        print(f"Nu s-au gasit imagini in: {input_folder}")
        return
    
    print(f"Gasite {len(images)} imagini de procesat\n")
    
    success = 0
    failed = 0
    
    for img_path in images:
        output_file = output_path / img_path.name
        try:
            process_image(img_path, output_file)
            success += 1
        except Exception as e:
            print(f"    [EROARE] {img_path.name}: {e}")
            failed += 1
    
    print(f"\n{'='*60}")
    print(f"REZULTAT: {success} procesate, {failed} erori")
    print(f"{'='*60}")


if __name__ == "__main__":
    input_folder = r"e:\Carte\BB\17 - Site Leadership\alte\Ionel Balauta\Aryeht\Task 1 - Traduce tot site-ul\Doar Google Web\Andreea\Meditatii\2023\Edit Text Images (Remove shadows + Remove red LInes)\TTT"
    output_folder = r"e:\Carte\BB\17 - Site Leadership\alte\Ionel Balauta\Aryeht\Task 1 - Traduce tot site-ul\Doar Google Web\Andreea\Meditatii\2023\Edit Text Images (Remove shadows + Remove red LInes)\Output"
    
    print("=" * 60)
    print("PROCESARE - Bold + Sharp + Eliminare linii")
    print("=" * 60)
    print(f"Input:  {input_folder}")
    print(f"Output: {output_folder}")
    print("=" * 60 + "\n")
    
    process_folder(input_folder, output_folder)
