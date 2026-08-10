"""Script standalone "Nou V4" - text negru curat pe alb.

Acopera doua feluri de intrare, foarte diferite, si isi alege singur regulile:

  CLASA "scan"  - fundalul e DEJA alb (scanner care a procesat pagina, tip OKEN).
                  Nu e nimic de normalizat si nimic de deconvoluit. Singura
                  problema e ghost-ul de pe verso. Masurat pe pagini reale:
                  cerneala sta sub 60, ghost-ul intre 120 si 225 - se separa
                  curat cu un prag STRICT. Rezultat: zero umbra.
                  Detectie: mediana gri >= 235 si peste 55% din pixeli > 232.

  CLASA "foto"  - fotografie de pagina (hartie sepia, umbra de cotor, poza
                  neclara). Cerneala e palida, umbra e puternica; e nevoie de
                  tot lantul: normalizare pe canale + deconvolutie + prag adaptiv
                  cu histereza + curatare pe randuri de text.
                  Masurat: aici petele de murdarie sunt MAI INTUNECATE decat
                  textul sters (pete pana la 109 contrast, text sters pana la 73),
                  deci nici un prag de intunecime nu le poate separa - le separa
                  doar pozitia fata de randul de text.

Ce aduce V4 fata de V3
======================
  - DECONVOLUTIE Richardson-Lucy pe fotografii: pozele nu sunt doar intunecate,
    sunt DEFOCALIZATE. Deconvolutia inverseaza matematic imprastierea (nu e
    "sharpen", care doar ridica contrastul pe muchii si amplifica zgomotul).
    Efect: "(m - 1)" si "(2 ξ' - η)" din formulele sterse, pe care V3 le pierde,
    ies intregi.
  - BINARIZARE LA 2x: trasaturile subtiri au sub 2 px latime si un prag aplicat
    direct pe ele le rupe. La 2x pragul decide pe jumatati de pixel, iar
    micsorarea inapoi da margini netede in loc de zimti.

Idei comune cu V3
=================
  - normalizare pe canale separate, nu pe gri. Hartia veche e maro: raportul
    cerneala/hartie e de ~2.5 ori mai bun pe albastru decat pe gri, deci pe gri
    semnele "=" din formulele sterse dispar complet;
  - fundal prin inchidere morfologica, nu prin blur (blur-ul e tras in jos de
    textul dens si lasa fantome);
  - toti parametrii in inaltimi de litera, deduse din imagine;
  - garda de neutralitate cromatica: cerneala neagra intuneca egal toate cele
    trei canale (masurat: mediana 0.98), un ghost sau o pata colorata intuneca
    doar unele (masurat: p10 = 0.20). Asa cad petele colorate fara sa cada textul;
  - doua dovezi diferite, care NU trebuie confundate:
        seeded = componenta are o samanta destul de MARE ca sa genereze un rand
                 de text (praful e exclus prin marime);
        cored  = componenta are macar un pixel cu adevarat INTUNECAT, deci e
                 cerneala. Un punct de pe "i" e cerneala fara sa fie mare.
    Confuzia intre ele sterge punctele de pe "i" si diacriticele.

ATENTIE: dintr-un alb-negru prost (fisier deja pe 1 bit) nu se mai poate recupera
ce s-a pierdut la binarizare - deconvolutia nu are pe ce lucra. Pentru rezultat
maxim dati la intrare fotografia color, nu alb-negrul.
"""
import sys
import cv2
import numpy as np
from pathlib import Path

# ----------------------------------------------------------------- configurare
INPUT_DIR = Path(r"g:\Colectia EMINESCIANA")
OUTPUT_DIR = Path(r"g:\Colectia EMINESCIANA\Output")

JPEG_QUALITY = 92
PRESET = "clar"

PRESETS = {
    # implicit: deconvolutie + binarizare la 2x, iesire la marimea originalului
    "clar": dict(scale=2.0, out_scale=1.0),
    # la fel, dar fisierul iese la dublu. Recomandat inainte de OCR sau tiparire.
    "clar2x": dict(scale=2.0, out_scale=2.0),
    # recupereaza si ultimele urme de text; lasa mai multa murdarie
    "maxim": dict(scale=2.0, out_scale=1.0, k_hi=0.22, k_lo=0.045,
                  min_contrast=10, scan_strong=0.72, scan_weak=1.5),
    # si mai ingrosate, pentru tiparire sau ochi obositi
    "gros": dict(scale=2.0, out_scale=1.0, thicken=1.5),
    # fara deconvolutie si fara 2x = comportamentul V3, de ~3 ori mai rapid
    "rapid": dict(scale=1.0, out_scale=1.0, deconv=False),
    # contur subtire, fidel sursei (fara ingrosare)
    "subtire": dict(scale=2.0, out_scale=1.0, thicken=0.0),
}


# -------------------------------------------------------------------- utilitare
def odd(n):
    n = int(round(n))
    return n + 1 if n % 2 == 0 else max(3, n)


def to_bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def imread_unicode(path):
    """cv2.imread nu suporta diacritice in cale pe Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img, quality=JPEG_QUALITY):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        buf.tofile(str(path))
    return ok


def is_clean_scan(gray):
    """Fundalul e deja alb? (scanare procesata, nu fotografie de pagina)"""
    return bool(np.median(gray) >= 235 and (gray > 232).mean() >= 0.55)


def _weighted_median(values, weights):
    order = np.argsort(values)
    cum = np.cumsum(weights[order].astype(np.float64))
    return float(values[order][np.searchsorted(cum, cum[-1] / 2.0)])


def estimate_text_height(binary):
    """Inaltimea corpului de litera. Mediana ponderata cu aria: praful are arie
    mica si nu trage rezultatul in jos, cum ar face o mediana simpla."""
    fallback = max(10.0, binary.shape[0] / 90.0)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n < 20:
        return fallback
    w, h, area = stats[1:, 2], stats[1:, 3], stats[1:, 4]
    ok = (area >= 8) & (h >= 4) & (w <= 6 * h) & (h <= binary.shape[0] * 0.05)
    if ok.sum() < 20:
        return fallback
    return max(6.0, _weighted_median(h[ok], area[ok]))


def sauvola_threshold(gray, window, k, R=128.0):
    """Pragul Sauvola: T = m * (1 + k*(s/R - 1)). k mai mare = prag mai strict."""
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (window, window), normalize=True,
                         borderType=cv2.BORDER_REFLECT)
    sq = cv2.boxFilter(g * g, -1, (window, window), normalize=True,
                       borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(sq - mean * mean, 0))
    return mean * (1.0 + k * (std / R - 1.0))


# ------------------------------------------------------- iluminare si cerneala
def background(channel, radius, fast=True):
    """Suprafata de iluminare: inchidere morfologica (sterge textul) + netezire.

    `fast`: se calculeaza pe o imagine micsorata. Fundalul e neted prin definitie,
    deci nu se pierde precizie, dar e de ~10 ori mai rapid.
    """
    if not fast or radius < 24:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(radius), odd(radius)))
        bg = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, k)
        bg = cv2.medianBlur(bg, odd(radius // 2))
        return cv2.GaussianBlur(bg, (0, 0), radius / 3.0)

    f = max(2, int(radius // 12))
    h, w = channel.shape
    small = cv2.resize(channel, (max(8, w // f), max(8, h // f)),
                       interpolation=cv2.INTER_AREA)
    r = max(3.0, radius / f)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(r), odd(r)))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k)
    bg = cv2.medianBlur(bg, odd(max(3, r // 2)))
    bg = cv2.GaussianBlur(bg, (0, 0), max(1.0, r / 3.0))
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)


def photo_maps(bgr, radius, fast_bg=True):
    """Pentru fotografii: (cerneala 0..255, contrast absolut, neutralitate 0..1)."""
    norms, darks = [], []
    for i in range(3):
        ch = bgr[:, :, i]
        bg = background(ch, radius, fast_bg)
        norms.append(np.clip(ch.astype(np.float32) / np.maximum(bg, 1) * 255.0, 0, 255))
        darks.append(bg.astype(np.float32) - ch.astype(np.float32))
    ink = np.minimum(np.minimum(norms[0], norms[1]), norms[2])
    dmax = np.maximum(np.maximum(darks[0], darks[1]), darks[2])
    dmin = np.minimum(np.minimum(darks[0], darks[1]), darks[2])
    return ink, dmax, np.clip(dmin, 0, None) / np.maximum(dmax, 1.0)


def scan_maps(bgr):
    """Pentru scanari deja curate: canalul cel mai LUMINOS + neutralitatea.

    Un ghost roz e inchis pe verde/albastru dar deschis pe rosu, deci maximul il
    lasa deschis. Cerneala neagra e inchisa pe toate, deci maximul ramane inchis.
    """
    mx = np.max(bgr, axis=2)
    lo = np.min(bgr, axis=2).astype(np.float32)
    return mx, (255.0 - mx) / np.maximum(255.0 - lo, 1.0)


# ------------------------------------------------------------- deconvolutie
def richardson_lucy(img, sigma, iters=20, damp=1e-3):
    """Deconvolutie Richardson-Lucy cu pata gaussiana.

    Porneste de la imaginea observata si o corecteaza iterativ: reimprastie
    estimarea curenta, compara cu ce s-a masurat, ajusteaza. Converge la imaginea
    care, imprastiata, ar da poza reala.

    Pata fiind gaussiana, convolutia e separabila si simetrica, deci GaussianBlur
    inlocuieste exact cele doua filtrari 2D - aceeasi matematica, de cateva ori
    mai rapid (doua treceri 1D in loc de una 2D).

    sigma ~ inaltimea literei / 16 e sigur; mai mult inseamna inele in jurul
    literelor si textura de hartie amplificata.
    """
    observed = np.maximum(img.astype(np.float32), 0)
    est = observed.copy()
    tmp = np.empty_like(est)
    for _ in range(iters):
        cv2.GaussianBlur(est, (0, 0), sigma, dst=tmp, borderType=cv2.BORDER_REFLECT)
        np.divide(observed, np.maximum(tmp, damp), out=tmp)
        cv2.GaussianBlur(tmp, (0, 0), sigma, dst=tmp, borderType=cv2.BORDER_REFLECT)
        est *= tmp
        np.clip(est, 0, 255, out=est)
    return est


# --------------------------------------------------------- curatarea murdariei
def text_block(anchors, th, gap_mult=2.0, min_run_mult=6.0, margin_mult=2.5,
               quant=0.004, axes="x"):
    """Latimea oglinzii de text, dedusa din randurile lungi.

    Se unesc pe orizontala literele confirmate; doar sirurile mai lungi de 6
    inaltimi de litera trec drept rand de text. Umbra de cotor si murdaria de pe
    margini nu formeaza randuri, deci raman in afara.

    Doar pe orizontala: pe verticala, un rand scurt de la baza paginii ar fi
    taiat pe nedrept.
    """
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (odd(th * gap_mult), 1))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(anchors, cv2.MORPH_CLOSE, k), connectivity=8)
    if n <= 1:
        return None
    lut = np.zeros(n, np.uint8)
    lut[1:][stats[1:, cv2.CC_STAT_WIDTH] >= th * min_run_mult] = 1
    rows = lut[labels]
    if rows.sum() < 50 * th:
        return None

    def span(profile):
        c = np.cumsum(profile) / profile.sum()
        return int(np.searchsorted(c, quant)), int(np.searchsorted(c, 1 - quant))

    m = int(th * margin_mult)
    h, w = anchors.shape
    y0, y1 = span(rows.sum(axis=1).astype(np.float64)) if "y" in axes else (0, h - 1)
    x0, x1 = span(rows.sum(axis=0).astype(np.float64)) if "x" in axes else (0, w - 1)
    box = np.zeros((h, w), np.uint8)
    box[max(0, y0 - m):min(h, y1 + m + 1), max(0, x0 - m):min(w, x1 + m + 1)] = 255
    return box


def select_text(weak, seeds, cores, th, min_area_frac=0.025, glyph_h_frac=0.40,
                glyph_a_frac=0.10, reach_mult=7.0, rise_mult=0.9, near_mult=1.6,
                use_block=True, block_axes="x", require_core=False):
    """Alege ce componente sunt text si sterge restul.

    Ancore  = litere de marime normala cu samanta + liniile lungi (bare de
              fractie, filetul de la antet).
    Coridor = banda orizontala din jurul ancorelor, adica randul de text.
              Formulele au spatii mari intre simboluri, de aceea raza e de 7
              inaltimi de litera.
    require_core = pe scanari curate cerneala reala e intotdeauna intunecata,
              deci orice componenta fara miez intunecat e ghost de pe verso. Pe
              fotografii textul palid poate sa n-aiba miez, si acolo il apara
              doar coridorul randului.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    if n <= 1:
        return weak
    x, y, w, h, area = (stats[1:, i] for i in range(5))

    seeded = np.bincount(labels[seeds > 0].ravel(), minlength=n)[1:] > 0
    cored = np.bincount(labels[cores > 0].ravel(), minlength=n)[1:] > 0

    is_line = (w >= 4 * th) | (h >= 4 * th)
    is_glyph = (h >= glyph_h_frac * th) & (area >= glyph_a_frac * th * th)
    if require_core:
        # Pe scanari curate miezul intunecat e deja dovada ca e cerneala, deci el
        # decide si cine deschide coridoare. Daca s-ar cere samanta MARE, literele
        # dintr-o banda palida (cuta de hartie) ar avea miezuri prea subtiri, n-ar
        # mai genera coridor, si randul s-ar taia brusc la o raza de coridor dupa
        # ultima litera bine tiparita - exact ca in "care in cei 87 de ani".
        is_line &= cored          # o dara lunga de umbra nu are miez intunecat
        anchor = (cored & is_glyph) | is_line
    else:
        anchor = (seeded & is_glyph) | is_line

    lut = np.zeros(n, np.uint8)
    lut[1:][anchor] = 255
    anchor_mask = lut[labels]

    cy = np.clip(y + h // 2, 0, weak.shape[0] - 1)
    cx = np.clip(x + w // 2, 0, weak.shape[1] - 1)

    if use_block:
        box = text_block(anchor_mask, th, axes=block_axes)
        if box is not None:
            anchor &= box[cy, cx] > 0
            lut[:] = 0
            lut[1:][anchor] = 255
            anchor_mask = lut[labels]

    far = cv2.dilate(anchor_mask, cv2.getStructuringElement(
        cv2.MORPH_RECT, (odd(th * reach_mult), odd(th * rise_mult))))
    close = cv2.dilate(anchor_mask, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (odd(th * near_mult), odd(th * near_mult))))
    in_far = far[cy, cx] > 0
    in_close = close[cy, cx] > 0

    min_area = max(3.0, min_area_frac * th * th)
    # "tiny" = punct de i, virgula, diacritic, fir de praf. Barele lui "=" si "-"
    # sunt late, deci nu intra aici si nu sunt obligate sa stea lipite de o litera.
    tiny = (w <= 0.6 * th) & (h <= 0.6 * th)

    keep = anchor
    if require_core:
        # pe scanari curate "cored" e deja o dovada tare (cerneala chiar neagra),
        # deci e destul sa fie pe un rand de text. Altfel fragmentele de litera
        # rupte de o cuta de hartie ar fi luate drept praf si sterse.
        keep |= in_far & cored
    else:
        keep |= in_far & ~tiny & (seeded | is_glyph | (area >= min_area))
        keep |= in_close & tiny & (area >= min_area)

    out = np.zeros(n, np.uint8)
    out[1:][keep] = 255
    return out[labels]


def render(binary, ratio, thicken=0.0, smooth=0.6, scale=1.0):
    """`binary` e la scara de lucru; `ratio` = marimea ceruta / scara de lucru.

    `thicken` e exprimat in pixeli ai imaginii ORIGINALE, deci grosimea vizuala
    iese la fel si cand se lucreaza la 1x si cand se lucreaza la 2x.
    """
    out = binary
    r = thicken * scale
    if r >= 0.5:
        out = cv2.dilate(out, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (odd(2 * r + 1),) * 2))
    if abs(ratio - 1.0) > 1e-6:
        # INTER_AREA produce tonuri intermediare = antialiasing pe gratis
        out = cv2.resize(out, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    elif smooth:
        out = cv2.GaussianBlur(out, (0, 0), smooth)
    return np.clip(255 - out, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------- pipeline
def proc_nou_v4(img, scale=2.0, out_scale=1.0, deconv=True, deconv_iters=20,
                deconv_sigma_frac=1 / 16.0, k_hi=0.25, k_lo=0.06, win_mult=1.6,
                radius_mult=1.2, seed_area_frac=0.05, min_contrast=15,
                min_neutral=0.35, scan_strong=0.62, scan_weak=1.35, thicken=0.75,
                smooth=0.6, fast_bg=True, min_area_frac=0.025, reach_mult=7.0,
                near_mult=1.6, block_axes="x", info=None):
    """Returneaza grayscale: text negru pe fundal alb.

    scale     - rezolutia de lucru la binarizare (2.0 = supersampling 2x)
    out_scale - marimea fisierului de iesire fata de original (1.0 sau 2.0)
    """
    bgr = to_bgr(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clean = is_clean_scan(gray)
    if info is not None:
        info["clean"] = clean

    if clean:
        # ---- scanare deja curata: prag strict, fara deconvolutie
        raw, neutral = scan_maps(bgr)
        ok = neutral >= min_neutral

        def levels(w):
            """Nivelul de referinta al cernelii: Otsu doar pe pixelii care nu sunt
            hartie curata (altfel varful urias de alb trage pragul in sus)."""
            w8 = np.clip(w, 0, 255).astype(np.uint8)
            d = w8[w8 < 0.92 * np.percentile(w8, 95)]
            if d.size <= 500:
                return 128.0
            r, _ = cv2.threshold(d.reshape(-1, 1), 0, 255,
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return float(r)

        # pas 1: scara textului, pe imaginea bruta
        th_native = estimate_text_height(
            ((raw < scan_strong * levels(raw)) & ok).astype(np.uint8) * 255)

        # pas 2: si o scanare "curata" poate avea o cuta de hartie - o banda lata
        # in care hartia e mai inchisa intr-o parte si mai deschisa in cealalta.
        # Un prag global o transforma in dara neagra pe o parte si mananca litere
        # pe cealalta. Normalizarea la fundal aplatizeaza cuta inainte de prag.
        bg = np.maximum(background(raw, max(15, th_native * radius_mult), fast_bg), 1)
        work = np.clip(raw.astype(np.float32) / bg.astype(np.float32) * 255.0, 0, 255)
        ref = levels(work)
        t_hi, t_lo = scan_strong * ref, scan_weak * ref
        th = th_native * scale

        # Miezurile se calculeaza INTOTDEAUNA la rezolutia nativa: la marire,
        # pixelii de iesire nu cad exact peste cei de intrare, deci interpolarea
        # amesteca un miez intunecat de 1 px cu vecinii albi si acesta se pierde.
        # O masca binara, in schimb, se mareste fara pierdere.
        cores = ((work < t_hi) & ok).astype(np.uint8) * 255
        if scale != 1.0:
            work = cv2.resize(work, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_LANCZOS4)
            ok = cv2.resize(ok.astype(np.uint8), None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_NEAREST) > 0
            cores = cv2.resize(cores, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_NEAREST)
        weak = ((work < t_lo) & ok).astype(np.uint8) * 255
    else:
        # ---- fotografie de pagina: tot lantul
        rough = max(15, gray.shape[0] // 80)
        g0 = photo_maps(bgr, rough, fast_bg)[0].astype(np.uint8)
        otsu, _ = cv2.threshold(g0, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th_native = estimate_text_height((g0 < otsu).astype(np.uint8) * 255)

        ink, contrast, neutral = photo_maps(bgr, max(15, th_native * radius_mult),
                                            fast_bg)
        ink = cv2.medianBlur(ink.astype(np.uint8), 3).astype(np.float32)

        if deconv and deconv_iters > 0:
            sigma = th_native * deconv_sigma_frac
            if sigma > 0.4:
                ink = richardson_lucy(ink, sigma, deconv_iters)

        ok = (contrast >= min_contrast) & (neutral >= min_neutral)
        th = th_native * scale
        if scale != 1.0:
            ink = cv2.resize(ink, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_LANCZOS4)
            ok = cv2.resize(ok.astype(np.uint8), None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_NEAREST) > 0
        g = np.clip(ink, 0, 255).astype(np.uint8)
        gf = g.astype(np.float32)
        window = odd(th * win_mult)
        weak = ((gf < sauvola_threshold(g, window, k_lo)) & ok).astype(np.uint8) * 255
        cores = ((gf < sauvola_threshold(g, window, k_hi)) & ok).astype(np.uint8) * 255

    # semintele = miezurile destul de mari ca sa genereze un rand (praful, nu)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cores, connectivity=8)
    lut = np.zeros(n, np.uint8)
    lut[1:][stats[1:, cv2.CC_STAT_AREA] >= seed_area_frac * th * th] = 255
    seeds = lut[labels]

    binary = select_text(weak, seeds, cores, th, min_area_frac=min_area_frac,
                         reach_mult=reach_mult, near_mult=near_mult,
                         block_axes=block_axes, require_core=clean)
    return render(binary, out_scale / scale, thicken=thicken, smooth=smooth,
                  scale=scale)


# ----------------------------------------------------------------------- main
def main():
    in_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else INPUT_DIR
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else OUTPUT_DIR
    preset = sys.argv[3] if len(sys.argv) > 3 else PRESET
    if preset not in PRESETS:
        print(f"Preset necunoscut: {preset}. Alege din: {', '.join(PRESETS)}")
        return 1
    if not in_dir.is_dir():
        print(f"Nu exista folderul de intrare: {in_dir}")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    files = sorted(f for f in in_dir.iterdir()
                   if f.is_file() and f.suffix.lower() in extensions)
    if not files:
        print(f"Nu am gasit imagini in {in_dir}")
        return 1

    print(f"Procesez {len(files)} imagini din {in_dir}  [preset: {preset}]")
    params = PRESETS[preset]
    for i, path in enumerate(files, 1):
        img = imread_unicode(path)
        if img is None:
            print(f"  [{i}/{len(files)}] {path.name} - SKIP, nu pot citi")
            continue
        info = {}
        out = proc_nou_v4(img, info=info, **params)
        imwrite_unicode(out_dir / (path.stem + ".jpg"), out)
        cls = "scan" if info["clean"] else "foto"
        print(f"  [{i}/{len(files)}] {path.name} [{cls}] -> "
              f"{out.shape[1]}x{out.shape[0]}, cerneala {100*(out<128).mean():.2f}%")

    print(f"Gata! Iesire: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
