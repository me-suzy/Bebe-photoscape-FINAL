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


def remove_underlines(image_path, output_path=None):
    """
    Elimină sublinierile colorate din imagini scanate.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Nu s-a putut încărca: {image_path}")
    
    # Detectare zone cu subliniere
    lines_mask = detect_color_lines(img)
    lines_mask_bool = lines_mask > 0
    
    # Desaturare DOAR în zonele cu subliniere
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    s_new = s.copy()
    s_new[lines_mask_bool] = 0
    
    hsv_new = cv2.merge([h, s_new, v])
    img_processed = cv2.cvtColor(hsv_new, cv2.COLOR_HSV2BGR)
    
    # Binarizare adaptivă
    gray = cv2.cvtColor(img_processed, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
    
    result = cv2.adaptiveThreshold(gray_blur, 255, 
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 25, 12)
    
    if output_path is None:
        p = Path(image_path)
        output_path = p.parent / f"{p.stem}_clean{p.suffix}"
    
    cv2.imwrite(str(output_path), result)
    print(f"Salvat: {output_path}")
    
    return result


if __name__ == "__main__":
    import sys
    image_path = sys.argv[1] if len(sys.argv) > 1 else "scan.jpg"
    remove_underlines(image_path)
