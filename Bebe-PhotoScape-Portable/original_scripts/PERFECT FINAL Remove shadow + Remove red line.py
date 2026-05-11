import cv2
import numpy as np
from pathlib import Path


def detect_color_lines(img):
    """Detectează liniile colorate (sublinieri)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    
    color_mask = (s > 40).astype(np.uint8) * 255
    
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    lines_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, h_kernel)
    
    for angle in [-10, -7, -5, -3, 3, 5, 7, 10]:
        length = 40
        rad = np.deg2rad(angle)
        dx = int(length * np.cos(rad))
        dy = int(length * np.sin(rad))
        kernel_size = max(abs(dx), abs(dy)) + 1
        kernel = np.zeros((kernel_size * 2 + 1, kernel_size * 2 + 1), dtype=np.uint8)
        cv2.line(kernel, (kernel_size - dx, kernel_size - dy), 
                 (kernel_size + dx, kernel_size + dy), 1, 1)
        lines_angle = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel)
        lines_mask = cv2.bitwise_or(lines_mask, lines_angle)
    
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 15))
    lines_mask = cv2.dilate(lines_mask, dilate_kernel, iterations=2)
    
    return lines_mask


def has_colored_underlines(img):
    """Detectează dacă imaginea are sublinieri colorate."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    
    colored_mask = (s > 50).astype(np.uint8) * 255
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
    lines_only = cv2.morphologyEx(colored_mask, cv2.MORPH_OPEN, h_kernel)
    
    contours, _ = cv2.findContours(lines_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        long_lines = sum(1 for c in contours if cv2.boundingRect(c)[2] > 100)
    else:
        long_lines = 0
    
    return long_lines > 5, long_lines


def remove_underlines(img):
    """Elimină sublinierile colorate prin desaturare selectivă."""
    lines_mask = detect_color_lines(img)
    lines_mask_bool = lines_mask > 0
    
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    s_new = s.copy()
    s_new[lines_mask_bool] = 0
    
    hsv_new = cv2.merge([h, s_new, v])
    img_processed = cv2.cvtColor(hsv_new, cv2.COLOR_HSV2BGR)
    
    gray = cv2.cvtColor(img_processed, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
    
    result = cv2.adaptiveThreshold(gray_blur, 255, 
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 25, 12)
    return result


def remove_shadow(img, gamma=2.5, threshold=170):
    """Elimină shadow/ghost text prin gamma correction."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
    gamma_corrected = cv2.LUT(gray, table)
    
    _, result = cv2.threshold(gamma_corrected, threshold, 255, cv2.THRESH_BINARY)
    return result


def process_scan(image_path, output_path=None, mode="auto"):
    """
    Procesează imaginea scanată.
    
    mode: "auto", "underlines", "shadow"
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Nu s-a putut încărca: {image_path}")
    
    if mode == "auto":
        has_underlines, num_lines = has_colored_underlines(img)
        
        if has_underlines:
            mode = "underlines"
            print(f"  Detectat: SUBLINIERI COLORATE ({num_lines} linii lungi)")
        else:
            mode = "shadow"
            print(f"  Detectat: SHADOW TEXT (doar {num_lines} linii)")
    
    if mode == "underlines":
        print("  Procesare: eliminare sublinieri colorate")
        result = remove_underlines(img)
    elif mode == "shadow":
        print("  Procesare: eliminare shadow text")
        result = remove_shadow(img)
    else:
        raise ValueError(f"Mod necunoscut: {mode}")
    
    if output_path is None:
        p = Path(image_path)
        output_path = p.parent / f"{p.stem}_clean{p.suffix}"
    
    cv2.imwrite(str(output_path), result)
    print(f"  Salvat: {output_path}")
    
    return result


if __name__ == "__main__":
    import sys
    
    # TEST PE CELE 2 IMAGINI
    test_images = [
        r"d:\scan.jpg",
        r"d:\1000026867.jpg"
    ]
    
    print("=" * 50)
    print("TEST PROCESARE SCANĂRI")
    print("=" * 50)
    
    for img_path in test_images:
        p = Path(img_path)
        if p.exists():
            print(f"\n[{p.name}]")
            process_scan(img_path, mode="auto")
        else:
            print(f"\n[{p.name}] - NU EXISTĂ!")
    
    print("\n" + "=" * 50)
    print("GATA!")
