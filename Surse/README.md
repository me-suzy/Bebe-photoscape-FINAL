# Surse Bebe Text Filter

`text_filter_app` contine aplicatia Python, reteta PyInstaller, iconita si
modelul OCR romanesc. `original_scripts` contine filtrele externe incluse in
executabil. Filtrele implementate direct in aplicatie se gasesc in `processors.py`.

## Rulare din surse pe Windows

Foloseste Python 3.12 pe 64 de biti. Din acest folder, in PowerShell:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
& .\text_filter_app\start.bat
```

`start.bat` foloseste mediul `.venv` al proiectului daca exista. Pentru filtrele
Native, instaleaza dependintele impreuna: scikit-image 0.22.0 nu este compatibil
cu NumPy 2.2.6 din acest proiect.

## Reconstruire pe Windows

Dupa instalarea de mai sus, foloseste Python cu Tcl/Tk si Tesseract OCR 5.
Build-ul foloseste `C:\Program Files\Tesseract-OCR` implicit. Pentru alta locatie,
seteaza `BEBE_TESSERACT_DIR` la folderul care contine `tesseract.exe` si DLL-urile.

```powershell
& .\.venv\Scripts\python.exe -m PyInstaller --noconfirm '.\text_filter_app\Bebe Text Filter.spec'
```

Rezultatul este `dist\Bebe Text Filter.exe`. Nu distribui `config.json`:
aplicatia isi creeaza propriile setari cand sunt salvate optiunile.
