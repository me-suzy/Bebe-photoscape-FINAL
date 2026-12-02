# Surse Bebe Text Filter

`text_filter_app` contine aplicatia Python, reteta PyInstaller, iconita si
modelul OCR romanesc. `original_scripts` contine filtrele externe incluse in
executabil. Filtrele implementate direct in aplicatie se gasesc in `processors.py`.

## Reconstruire pe Windows

Foloseste Python 3.12 pe 64 de biti (cu Tcl/Tk) si Tesseract OCR 5. Build-ul
foloseste `C:\Program Files\Tesseract-OCR` implicit. Pentru alta locatie,
seteaza `BEBE_TESSERACT_DIR` la folderul care contine `tesseract.exe` si DLL-urile.

Din acest folder, in PowerShell:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
& .\.venv\Scripts\python.exe -m PyInstaller --noconfirm '.\text_filter_app\Bebe Text Filter.spec'
```

Rezultatul este `dist\Bebe Text Filter.exe`. Nu distribui `config.json`:
aplicatia isi creeaza propriile setari cand sunt salvate optiunile.
