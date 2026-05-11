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

## Setari salvate
Fisierul `config.json` retine ultimul folder folosit.

## Cerinte
- Python 3.10+
- `pip install PyQt5 opencv-python numpy pillow img2pdf tqdm`
