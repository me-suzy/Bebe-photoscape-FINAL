# Bebe PhotoScape Portable

Aplicatie desktop Python (PyQt5) pentru curatare si "inchidere" la culoare a textului din imagini scanate (carti, manuscrise, pagini fotografiate). Se ruleaza local, nu necesita instalare.

## Ce face

Pe imagini cu pagini de carte / scanari de slaba calitate, aplicatia:
- elimina petele si zgomotul de fundal
- intareste textul si il face mai lizibil
- ofera 4 variante de procesare (algoritmi diferiti, fundal alb sau galben)
- salveaza rezultatul ca JPG cu compresie usoara
- optional, genereaza un PDF combinat din toate paginile

Inspirata vizual din editoarele tip Photoscape / Macromedia Fireworks: stanga thumbnails, centru preview, dreapta filtre, jos butoane salvare.

## Structura repository

```
Bebe-PhotoScape-Portable/
├── text_filter_app/        ← aplicatia GUI (de aici porneste tot)
│   ├── app.py              ← codul GUI (PyQt5)
│   ├── processors.py       ← cei 4 algoritmi de procesare
│   ├── start.bat           ← lansare cu dublu-clic
│   └── README.md
└── original_scripts/       ← scripturile sursa, varianta CLI (cele 4 au fost convertite in filtrele aplicatiei)
    ├── Inchide la culoare textul din imagine.py
    ├── ... + Fundal alb.py
    ├── ... + Fundal Galben.py
    └── ... Version 1.py
```

## Cerinte

- Windows / Python 3.10+
- Pachete: `PyQt5`, `opencv-python`, `numpy`, `pillow`, `img2pdf`, `tqdm`

```
pip install PyQt5 opencv-python numpy pillow img2pdf tqdm
```

## Cum o pornesti

Dublu-clic pe `text_filter_app/start.bat` — sau in terminal:

```
cd text_filter_app
python app.py
```

## Cum se foloseste

1. **Alege folder cu imagini** (buton portocaliu, sus dreapta) — selectorul de folder se deschide. Folderul ales se retine intre sesiuni in `config.json`.
2. Click pe o imagine din lista din stanga -> apare originalul in centru.
3. Click pe unul din cele 4 butoane de filtru din dreapta -> imaginea e procesata si previzualizata.
4. **Vezi original** -> revii la imaginea bruta pentru comparatie.
5. **Salveaza imaginea curenta** -> salveaza doar imaginea afisata, in `Output/` ca JPG.
6. **Salveaza TOATE imaginile** -> proceseaza tot folderul cu filtrul activ; cand filtrul are `make_pdf`, genereaza si un PDF combinat.

## Cele 4 filtre

| Buton | Sursa originala | Iesire |
|---|---|---|
| **Alb (PNG)** | `Inchide la culoare textul din imagine.py` | fundal alb (algoritm 08 + fallback coperti) |
| **Alb +PDF** | `... FINAL - Fundal alb.py` | fundal alb + PDF combinat |
| **Galben +PDF** | `... FINAL - Fundal Galben.py` | fundal galben + PDF combinat |
| **Galben V1** | `... Version 1.py` | fundal galben, algoritm vechi (text mai gros) |

Toate scriu JPG la calitate 92 (compresie usoara, foarte clar).

## Note despre scripturile originale

`original_scripts/` contine cele 4 scripturi CLI din care s-a derivat aplicatia. Au caile hardcodate (`g:\Colectia EMINESCIANA`) — daca vrei sa le rulezi direct, modifica `input_dir` si `output_dir` din capul fiecarui fisier. Pentru utilizare normala, **foloseste aplicatia GUI**, e mult mai rapida si flexibila.
