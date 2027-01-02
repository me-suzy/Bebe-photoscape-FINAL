# Bebe Text Filter

Aplicatie desktop pentru curatare/inchidere text in imagini, cu 4 filtre derivate
din scripturile Python originale.

## Cum rulezi
Dublu-clic pe `start.bat` sau in terminal:

```
python app.py
```

## Cele 4 filtre

| Buton | Sursa originala | Iesire |
|---|---|---|
| **Alb (PNG)** | `Inchide la culoare textul din imagine.py` | doar PNG, fundal alb (algoritm 08 + fallback coperti) |
| **Alb +PDF** | `...FINAL - Fundal alb.py` | PNG + JPG comprimat + PDF, fundal alb |
| **Galben +PDF** | `...FINAL - Fundal Galben.py` | PNG + JPG comprimat + PDF, fundal galben |
| **Galben V1** | `...Version 1.py` | PNG + JPG comprimat + PDF, fundal galben (algoritm vechi) |

## Cum se foloseste
1. **Schimba folder** -> alegi folderul cu imaginile (se retine pentru sesiunile viitoare).
2. Click pe o imagine din lista din stanga -> se vede originalul in centru.
3. Click pe un buton de filtru din dreapta -> se proceseaza si se afiseaza preview-ul.
4. **Vezi original** -> revii la imaginea bruta.
5. **Salveaza imaginea curenta** -> salveaza doar imaginea afisata in `Output/`.
6. **Salveaza TOATE imaginile** -> proceseaza tot folderul cu filtrul activ in `Output/`
   (creeaza si `Output/Compress/` + PDF cand e cazul).

## Recunoastere text dupa partea de sus/jos

In panoul din dreapta exista trei butoane OCR experimentale:
- **OCR Auto**: detecteaza pozitia liniei colorate si alege automat partea vizibila.
- **OCR dupa SUS**: foloseste jumatatea de sus a literelor cand partea de jos e acoperita.
- **OCR dupa JOS**: foloseste jumatatea de jos a literelor cand partea de sus e acoperita.

Rezultatul se salveaza in `Output/<nume-imagine>.ocr-*.txt`.

Dupa ce alegi un mod OCR pe o imagine, butonul **Salveaza TOATE imaginile**
ruleaza OCR pe tot folderul fara sa previzualizeze fiecare pagina. Pentru
fiecare imagine se salveaza un `.txt` si un preview OCR, iar la final se scrie
si `Output/OCR_TOATE_IMAGINILE-<mod>.txt`, cu textele unite in ordinea imaginilor.

Motorul poate fi rulat si separat:

```
python half_letter_ocr.py imagine.png --mode auto
python half_letter_ocr.py imagine.png --mode top --debug debug.png
python half_letter_ocr.py imagine.png --mode bottom
```

## Setari salvate
Fisierul `config.json` retine ultimul folder folosit.

## Cerinte
- Python 3.10+
- `pip install PyQt5 opencv-python numpy pillow img2pdf tqdm`

Filtrele Native folosesc scikit-image. Pentru o instalare existenta cu NumPy
2.2.6, configureaza un mediu dedicat din PowerShell:

```powershell
$envPath = Join-Path $env:LOCALAPPDATA 'BebeTextFilter\venv'
python -m venv --system-site-packages $envPath
& "$envPath\Scripts\python.exe" -m pip install "scikit-image==0.25.2" "Pillow==11.3.0" "lazy-loader==0.4"
```

`start.bat` si scurtatura folosesc automat acest mediu daca exista.
