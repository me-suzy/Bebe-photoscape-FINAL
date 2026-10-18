import cv2
import numpy as np
import easyocr

def preproceseaza_imagine(cale_imagine):
    """
    Curăță imaginea de textul dublat/umbra din fundal (gri deschis)
    și păstrează doar textul din prim-plan (negru intens).
    """
    # 1. Încarcă imaginea în modul grayscale (non-color)
    img = cv2.imread(cale_imagine, cv2.IMREAD_GRAYSCALE)
    
    # 2. Crește contrastul local folosind CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_contrast = clahe.apply(img)
    
    # 3. Aplică Binarizare Adaptivă (Otsu + Thresholding)
    # Separă pixelii închiși la culoare (text real) de cei deschiși (umbră/fundal)
    _, img_binara = cv2.threshold(img_contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 4. Filtru de eliminare a zgomotului fin (puncții/pete mici)
    kernel = np.ones((2, 2), np.uint8)
    img_curatata = cv2.morphologyEx(img_binara, cv2.MORPH_CLOSE, kernel)
    
    # Salvează imaginea procesată temporar pentru inspecție (opțional)
    cv2.imwrite("imagine_procesata.png", img_curatata)
    
    return img_curatata

def transcrie_imagine(cale_imagine):
    """
    Execută preprocesarea și extrage textul în limba română.
    """
    print("1. Se preprocesează imaginea pentru eliminarea umbrelor...")
    img_procesata = preproceseaza_imagine(cale_imagine)
    
    print("2. Se inițializează motorul OCR (EasyOCR)...")
    # Definim limba română ('ro') și engleză ('en') pentru termeni străini
    reader = easyocr.Reader(['ro', 'en'], gpu=True) # Schimbă gpu=False dacă nu ai placă video dedicată
    
    print("3. Se extrage textul...")
    rezultate = reader.readtext(img_procesata, detail=0, paragraph=True)
    
    text_final = "\n\n".join(rezultate)
    return text_final

# --- EXECUTARE ---
if __name__ == "__main__":
    cale_fisier = "OCR_Page_01.jpg"  # Schimbă cu calea către imaginea ta
    
    try:
        text_extras = transcrie_imagine(cale_fisier)
        print("\n=== TEXT TRANSSCRIS ===\n")
        print(text_extras)
    except Exception as e:
        print(f"A apărut o eroare: {e}")