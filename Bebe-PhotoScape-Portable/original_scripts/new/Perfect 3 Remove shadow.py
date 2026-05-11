import cv2
import numpy as np
from pathlib import Path


def remove_shadow(image_path, output_path=None, gamma=2.5, threshold=170):
    """
    Elimină textul shadow/ghost prin gamma correction.
    Gamma > 1 împinge tonurile intermediare (shadow) spre alb.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Nu s-a putut încărca: {image_path}")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Gamma correction
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
    gamma_corrected = cv2.LUT(gray, table)
    
    # Threshold
    _, result = cv2.threshold(gamma_corrected, threshold, 255, cv2.THRESH_BINARY)
    
    if output_path is None:
        p = Path(image_path)
        output_path = p.parent / f"{p.stem}_clean{p.suffix}"
    
    cv2.imwrite(str(output_path), result)
    print(f"Salvat: {output_path}")
    
    return result


if __name__ == "__main__":
    import sys
    image_path = sys.argv[1] if len(sys.argv) > 1 else "1000026867.jpg"
    remove_shadow(image_path)
