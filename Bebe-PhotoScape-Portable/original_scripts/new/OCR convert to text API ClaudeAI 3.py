# -*- coding: utf-8 -*-
import cv2
import numpy as np
from pathlib import Path
import os
import sys
import base64
import anthropic
import time
from PIL import Image, ImageDraw, ImageFont
import textwrap
import re
import json
from datetime import datetime

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("NOTA: Instaleaza 'tqdm' pentru progress bar: pip install tqdm")

try:
    if sys.platform == 'win32' and hasattr(sys.stdout, 'buffer'):
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except:
    pass

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")


def load_progress(output_folder):
    """Incarca progresul salvat"""
    progress_file = Path(output_folder) / "_progress.json"

    if progress_file.exists():
        try:
            with open(progress_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                print(f"[INFO] Progres incarcat: {len(data.get('processed', []))} pagini procesate anterior")
                return data
        except Exception as e:
            print(f"[WARN] Nu am putut incarca progresul: {e}")
            return {"processed": [], "failed": [], "last_update": None}

    return {"processed": [], "failed": [], "last_update": None}


def save_progress(output_folder, progress):
    """Salveaza progresul curent"""
    progress_file = Path(output_folder) / "_progress.json"
    progress["last_update"] = datetime.now().isoformat()

    with open(progress_file, 'w', encoding='utf-8') as f:
        json.dump(progress, f, indent=2, ensure_ascii=False)


def log_to_file(output_folder, message):
    """Scrie in fisierul de log"""
    log_file = Path(output_folder) / "_processing.log"
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"{timestamp} | {message}\n")


def image_to_base64(image_path):
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def get_image_media_type(image_path):
    ext = Path(image_path).suffix.lower()
    media_types = {
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.gif': 'image/gif',
        '.webp': 'image/webp'
    }
    return media_types.get(ext, 'image/jpeg')


def ocr_with_claude(image_path, client, output_folder, max_retries=3):
    """OCR cu Claude cu retry logic"""
    image_data = image_to_base64(image_path)
    media_type = get_image_media_type(image_path)

    for attempt in range(max_retries):
        try:
            message = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=8000,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": image_data,
                                },
                            },
                            {
                                "type": "text",
                                "text": """Transcrie EXACT textul din aceasta pagina de carte medicala romaneasca.

REGULI DE FORMATARE:
1. Marcheaza paragrafele noi cu [P]
2. Marcheaza textul ITALIC cu [I]...[/I] (subtitluri, termeni medicali, nume autori)
3. Marcheaza textul BOLD cu [B]...[/B] (titluri tabele, cuvinte-cheie, doze)
4. Pentru TABELE, foloseste formatul:
   [TABEL]
   Coloana1 | Coloana2 | Coloana3
   Valoare1 | Valoare2 | Valoare3
   [/TABEL]
5. Pastreaza diacriticele (ă, â, î, ș, ț)
6. Pastreaza ortografia originala (sînt, cînd, vîrstă)
7. Marcheaza [FIGURA] unde apar imagini/diagrame
8. [?] doar pentru cuvinte complet ilizibile
9. Numarul paginii la final

Textul:"""
                            }
                        ],
                    }
                ],
            )
            return message.content[0].text

        except Exception as e:
            print(f"      [WARN] Tentativa {attempt + 1}/{max_retries} esuata: {e}")
            log_to_file(output_folder, f"RETRY {attempt+1}: {e}")
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 5
                print(f"      [INFO] Astept {wait_time}s inainte de retry...")
                time.sleep(wait_time)
            else:
                raise


def get_font(font_type, size):
    if font_type == 'regular':
        font_paths = [
            "C:/Windows/Fonts/times.ttf",
            "C:/Windows/Fonts/georgia.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        ]
    elif font_type == 'bold':
        font_paths = [
            "C:/Windows/Fonts/timesbd.ttf",
            "C:/Windows/Fonts/georgiab.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        ]
    elif font_type == 'italic':
        font_paths = [
            "C:/Windows/Fonts/timesi.ttf",
            "C:/Windows/Fonts/georgiai.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
        ]
    elif font_type == 'bolditalic':
        font_paths = [
            "C:/Windows/Fonts/timesbi.ttf",
            "C:/Windows/Fonts/georgiaz.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf",
        ]
    else:
        font_paths = ["C:/Windows/Fonts/times.ttf"]

    for fp in font_paths:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except:
                continue

    return ImageFont.load_default()


def get_background_color(img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg_mask = gray > 200

    if np.any(bg_mask):
        bg_pixels = img_rgb[bg_mask]
        bg_color = tuple(np.mean(bg_pixels, axis=0).astype(int))
        return bg_color

    return (250, 245, 230)


def draw_justified_text(draw, text, font, x, y, max_width, fill):
    """Deseneaza text aliniat justify"""
    words = text.split()
    if len(words) <= 1:
        draw.text((x, y), text, fill=fill, font=font)
        return

    word_widths = []
    for word in words:
        bbox = draw.textbbox((0, 0), word, font=font)
        word_widths.append(bbox[2] - bbox[0])

    total_word_width = sum(word_widths)
    total_space = max_width - total_word_width

    if len(words) > 1 and total_space > 0:
        space_width = total_space / (len(words) - 1)
    else:
        space_width = draw.textbbox((0, 0), " ", font=font)[2]

    current_x = x
    for i, word in enumerate(words):
        draw.text((current_x, y), word, fill=fill, font=font)
        current_x += word_widths[i] + space_width


def parse_table(table_text):
    """Parseaza textul tabelului"""
    lines = [l.strip() for l in table_text.strip().split('\n') if l.strip()]
    rows = []
    for line in lines:
        if '|' in line:
            cols = [c.strip() for c in line.split('|')]
            rows.append(cols)
        else:
            rows.append([line])
    return rows


def draw_table(draw, rows, fonts, x, y, max_width, line_height, text_color):
    """Deseneaza un tabel"""
    if not rows:
        return y

    max_cols = max(len(row) for row in rows)
    col_width = max_width // max_cols if max_cols > 0 else max_width

    current_y = y
    for row_idx, row in enumerate(rows):
        font = fonts['bold'] if row_idx == 0 else fonts['regular']

        for col_idx, cell in enumerate(row):
            cell_x = x + col_idx * col_width
            cell_text = cell
            bbox = draw.textbbox((0, 0), cell_text, font=font)
            while bbox[2] - bbox[0] > col_width - 10 and len(cell_text) > 3:
                cell_text = cell_text[:-1]
                bbox = draw.textbbox((0, 0), cell_text, font=font)

            draw.text((cell_x, current_y), cell_text, fill=text_color, font=font)

        current_y += line_height

    return current_y


def create_clean_pages(original_img, ocr_text, output_path_base):
    """Creeaza pagini curate"""

    height, width = original_img.shape[:2]
    bg_color = get_background_color(original_img)

    base_font_size = max(48, int(height / 50))

    fonts = {
        'regular': get_font('regular', base_font_size),
        'bold': get_font('bold', base_font_size),
        'italic': get_font('italic', base_font_size),
        'bolditalic': get_font('bolditalic', base_font_size),
    }

    text_color = (20, 20, 20)

    margin_left = int(width * 0.05)
    margin_right = int(width * 0.05)
    margin_top = int(height * 0.04)
    margin_bottom = int(height * 0.04)

    paragraph_indent = int(base_font_size * 1.5)
    line_height = int(base_font_size * 1.35)

    text_width = width - margin_left - margin_right
    avg_char_width = base_font_size * 0.42
    chars_per_line = int(text_width / avg_char_width)

    content_blocks = []
    table_pattern = r'\[TABEL\](.*?)\[/TABEL\]'

    parts = re.split(table_pattern, ocr_text, flags=re.DOTALL)

    for i, part in enumerate(parts):
        if i % 2 == 1:
            content_blocks.append({'type': 'table', 'content': part})
        else:
            paras = re.split(r'\[P\]', part)
            for para in paras:
                para = para.strip()
                if not para:
                    continue
                content_blocks.append({'type': 'paragraph', 'content': para})

    pages = []
    current_page = Image.new('RGB', (width, height), color=bg_color)
    draw = ImageDraw.Draw(current_page)
    y_position = margin_top
    page_num = 1

    for block in content_blocks:
        if block['type'] == 'table':
            rows = parse_table(block['content'])
            needed_height = len(rows) * line_height + line_height

            if y_position + needed_height > height - margin_bottom:
                pages.append(current_page)
                current_page = Image.new('RGB', (width, height), color=bg_color)
                draw = ImageDraw.Draw(current_page)
                y_position = margin_top
                page_num += 1

            y_position = draw_table(draw, rows, fonts, margin_left, y_position,
                                     text_width, line_height, text_color)
            y_position += line_height // 2

        elif block['type'] == 'paragraph':
            para = block['content']
            clean_para = re.sub(r'\[/?[BI]\]', '', para)
            wrapped = textwrap.wrap(clean_para, width=chars_per_line - 3)

            for i, line in enumerate(wrapped):
                if y_position + line_height > height - margin_bottom:
                    pages.append(current_page)
                    current_page = Image.new('RGB', (width, height), color=bg_color)
                    draw = ImageDraw.Draw(current_page)
                    y_position = margin_top
                    page_num += 1

                current_font = fonts['regular']
                if '[I]' in para and '[B]' in para:
                    current_font = fonts['bolditalic']
                elif '[I]' in para:
                    current_font = fonts['italic']
                elif '[B]' in para:
                    current_font = fonts['bold']

                if i == 0:
                    x_pos = margin_left + paragraph_indent
                    line_max_width = text_width - paragraph_indent
                else:
                    x_pos = margin_left
                    line_max_width = text_width

                if i == len(wrapped) - 1:
                    draw.text((x_pos, y_position), line, fill=text_color, font=current_font)
                else:
                    draw_justified_text(draw, line, current_font, x_pos, y_position,
                                       line_max_width, text_color)

                y_position += line_height

            y_position += line_height // 4

    pages.append(current_page)

    saved_paths = []
    if len(pages) == 1:
        output_path = Path(str(output_path_base) + "_clean.jpg")
        pages[0].save(output_path, quality=95, dpi=(300, 300))
        saved_paths.append(output_path)
    else:
        for i, page in enumerate(pages, 1):
            output_path = Path(str(output_path_base) + f"_clean_p{i}.jpg")
            page.save(output_path, quality=95, dpi=(300, 300))
            saved_paths.append(output_path)

    return saved_paths


def process_image(image_path, output_folder, client):
    """Proceseaza o singura imagine"""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Nu s-a putut incarca: {image_path}")

    filename = Path(image_path).stem
    start_time = time.time()

    # OCR
    print(f"      OCR cu Claude API...", end=" ", flush=True)
    ocr_text = ocr_with_claude(image_path, client, output_folder)
    print(f"OK ({len(ocr_text)} chars)")

    # Salvare text
    output_text = output_folder / f"{filename}.txt"
    with open(output_text, 'w', encoding='utf-8') as f:
        f.write(ocr_text)

    # Pagini curate
    print(f"      Generare pagini...", end=" ", flush=True)
    output_base = output_folder / filename
    saved_pages = create_clean_pages(img, ocr_text, output_base)
    print(f"OK ({len(saved_pages)} pagini)")

    total_time = time.time() - start_time
    log_to_file(output_folder, f"OK: {image_path.name} - {len(saved_pages)} pagini, {total_time:.1f}s")

    return ocr_text


def process_folder(input_folder, output_folder):
    """Proceseaza toate imaginile cu progress tracking"""

    print("=" * 60)
    print("OCR + PAGINI CURATE - FORMAT CARTE MEDICALA")
    print("=" * 60)

    input_path = Path(input_folder)
    output_path = Path(output_folder)

    print(f"[INFO] Input:  {input_folder}")
    print(f"[INFO] Output: {output_folder}")

    # Verificare folder input
    if not input_path.exists():
        print(f"[EROARE] Folderul input NU EXISTA: {input_folder}")
        return

    # Creare folder output
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Folder output creat/verificat")

    # Client Claude
    print(f"[INFO] Conectare la Claude API...", end=" ", flush=True)
    try:
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        print("OK")
    except Exception as e:
        print(f"EROARE: {e}")
        return

    # Gasire imagini
    print(f"[INFO] Cautare imagini...", end=" ", flush=True)
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
    images = []
    for ext in extensions:
        images.extend(input_path.glob(ext))
        images.extend(input_path.glob(ext.upper()))

    images = sorted(set(images))
    total_images = len(images)
    print(f"gasite {total_images} imagini")

    if not images:
        print(f"[EROARE] Nu s-au gasit imagini in: {input_folder}")
        print(f"[INFO] Extensii cautate: {extensions}")
        return

    # Afisare primele 5 imagini
    print(f"[INFO] Primele imagini gasite:")
    for img in images[:5]:
        print(f"       - {img.name}")
    if total_images > 5:
        print(f"       ... si inca {total_images - 5} imagini")

    # Incarcare progres salvat
    progress = load_progress(output_path)
    processed_files = set(progress["processed"])

    # Filtrare imagini deja procesate
    remaining_images = [img for img in images if img.name not in processed_files]

    print(f"[INFO] Deja procesate: {len(processed_files)}")
    print(f"[INFO] De procesat: {len(remaining_images)}")
    print("=" * 60)

    if not remaining_images:
        print("[INFO] Toate imaginile au fost deja procesate!")
        return

    # Procesare
    success = len(processed_files)
    failed = 0
    all_text = []

    # Incarcam textele existente
    for pf in processed_files:
        txt_file = output_path / f"{Path(pf).stem}.txt"
        if txt_file.exists():
            with open(txt_file, 'r', encoding='utf-8') as f:
                all_text.append(f"\n{'='*60}\n{pf}\n{'='*60}\n\n{f.read()}")

    start_time = time.time()

    for i, img_path in enumerate(remaining_images):
        current_num = len(processed_files) + i + 1
        pct = current_num / total_images * 100

        print(f"\n[{current_num}/{total_images}] ({pct:.1f}%) {img_path.name}")

        try:
            text = process_image(img_path, output_path, client)
            all_text.append(f"\n{'='*60}\n{img_path.name}\n{'='*60}\n\n{text}")

            # Update progres
            progress["processed"].append(img_path.name)
            if img_path.name in progress["failed"]:
                progress["failed"].remove(img_path.name)
            save_progress(output_path, progress)

            success += 1
            print(f"      [OK] Salvat")

        except KeyboardInterrupt:
            print("\n\n[WARN] Intrerupt de utilizator! Progresul a fost salvat.")
            print(f"[INFO] Ruleaza din nou pentru a continua de la pagina {success + 1}")
            break

        except Exception as e:
            print(f"      [EROARE] {e}")
            log_to_file(output_path, f"EROARE: {img_path.name} - {e}")

            if img_path.name not in progress["failed"]:
                progress["failed"].append(img_path.name)
            save_progress(output_path, progress)

            failed += 1

        # Pauza intre requesturi
        time.sleep(1)

    # Salvare text complet
    print(f"\n[INFO] Salvare text complet...", end=" ", flush=True)
    combined_path = output_path / "_TEXT_COMPLET.txt"
    with open(combined_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(all_text))
    print("OK")

    # Statistici finale
    elapsed = time.time() - start_time

    print("")
    print("=" * 60)
    print("REZULTAT FINAL")
    print("=" * 60)
    print(f"Total procesate: {success}/{total_images}")
    print(f"Esuate: {failed}")
    print(f"Timp total: {elapsed/60:.1f} minute")
    if len(remaining_images) > 0:
        print(f"Timp mediu/pagina: {elapsed/len(remaining_images):.1f}s")
    print(f"Text complet: {combined_path}")
    print(f"Log: {output_path / '_processing.log'}")
    print("=" * 60)

    if failed > 0:
        print(f"\n[WARN] Pagini esuate ({failed}):")
        for f_name in progress["failed"]:
            print(f"  - {f_name}")


if __name__ == "__main__":
    input_folder = r"e:\Carte\BB\17 - Site Leadership\alte\Ionel Balauta\Aryeht\Task 1 - Traduce tot site-ul\Doar Google Web\Andreea\Meditatii\2023\Edit Text Images (Remove shadows + Remove red LInes)\TTT"
    output_folder = r"e:\Carte\BB\17 - Site Leadership\alte\Ionel Balauta\Aryeht\Task 1 - Traduce tot site-ul\Doar Google Web\Andreea\Meditatii\2023\Edit Text Images (Remove shadows + Remove red LInes)\Output"

    process_folder(input_folder, output_folder)
