"""
Bebe Text Filter - aplicatie desktop pentru curatare/inchidere text in imagini.

Layout:
  - Stanga: arbore foldere + lista imagini (thumbnails)
  - Centru: preview imagine (originala sau procesata)
  - Dreapta: 4 butoane filtre (cele 4 scripturi Python)
  - Jos: butoane Save (curent / toate)

Folderul curent este salvat intre sesiuni in config.json.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Optional

import cv2
import numpy as np
from PyQt5.QtCore import (
    QDir, QEvent, QObject, QPoint, QRunnable, QSize, Qt, QThreadPool, QTimer, pyqtSignal,
    pyqtSlot,
)
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import (
    QAction, QAbstractButton, QAbstractItemView, QApplication, QFileDialog, QFileSystemModel,
    QFrame, QHBoxLayout, QLabel, QListView, QListWidget, QListWidgetItem,
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QGridLayout, QLineEdit,
    QMenu, QMessageBox, QProgressBar, QPushButton,
    QScrollArea, QSizePolicy, QSlider, QSplitter, QStyle, QToolButton, QTreeView,
    QVBoxLayout, QWidget,
)
from PyQt5.QtGui import QIcon

try:
    import img2pdf
    HAS_IMG2PDF = True
except ImportError:
    HAS_IMG2PDF = False

from processors import FILTERS, PHOTOSCAPE_FILTER_IDS
from half_letter_ocr import recognize_file, recognize_image_text

APP_DIR = Path(__file__).resolve().parent
INSTALL_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else APP_DIR
CONFIG_PATH = INSTALL_DIR / "config.json"
APP_ICON_PATH = APP_DIR / "Bebe Text Filter.ico"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
THUMB_SIZE = 120
THUMB_BG = "#1f1f1f"
THUMB_TEXT_H = 30  # spatiu sub thumb pentru numele fisierului
PREVIEW_MAX = 1600
DEFAULT_JPEG_QUALITY = 65  # compresie unica, aplicata inainte de includerea in PDF
PDF_BATCH_SIZE = 20  # pagini/lot; evita pastrarea intregii carti in memorie
PDF_LOADING_TEXT = "Se creeaz\u0103 PDF\u2026 a\u0219tepta\u021bi."
OCR_MODE_LABELS = {
    "auto": "OCR Auto",
    "top": "OCR dupa SUS",
    "bottom": "OCR dupa JOS",
}
OCR_MODE_SUFFIXES = {
    "auto": "auto",
    "top": "sus",
    "bottom": "jos",
}


# ============================================================
# Config persistence
# ============================================================
def load_config() -> dict:
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_config(cfg: dict) -> None:
    try:
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        print(f"Nu pot salva config: {e}")


# ============================================================
# Utilitare imagine -> Qt
# ============================================================
def imread_unicode(path: Path) -> Optional[np.ndarray]:
    """cv2.imread nu suporta caractere non-ASCII pe Windows. Folosim numpy."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None


def imwrite_unicode(path: Path, img: np.ndarray, params: list | None = None) -> bool:
    try:
        ext = path.suffix
        ok, buf = cv2.imencode(ext, img, params or [])
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except Exception:
        return False


def compress_image_for_pdf(path: Path, image: np.ndarray,
                           quality: int = DEFAULT_JPEG_QUALITY) -> bool:
    """Salveaza rezultatul final ca JPEG comprimat, o singura data.

    Aceasta este etapa comuna tuturor filtrelor: se apeleaza numai dupa ce
    filtrul, culorile si blur-ul au produs imaginea la rezolutia finala. PDF-ul
    va incorpora apoi exact acesti bytes JPEG, fara o noua recomprimare.
    """
    quality = max(1, min(100, int(quality)))
    return imwrite_unicode(path, image, [cv2.IMWRITE_JPEG_QUALITY, quality])


def build_pdf_in_batches(
    image_paths: list[Path],
    pdf_path: Path,
    progress_callback=None,
    batch_size: int = PDF_BATCH_SIZE,
) -> None:
    """Construieste un PDF mare fara a tine toate imaginile in memorie.

    `img2pdf.convert([...])` cu sute de JPEG-uri acumula fiecare fisier in RAM
    si poate esua cu un PDF gol. Aici sunt create PDF-uri temporare mici, apoi
    sunt concatenate fara recomprimarea imaginilor. Fisierul final este mutat
    peste Output.pdf numai dupa ce construirea s-a terminat cu succes.
    """
    if not HAS_IMG2PDF:
        raise RuntimeError("Lipseste modulul img2pdf pentru generarea PDF-ului.")
    if not image_paths:
        raise RuntimeError("Nu exista imagini pentru PDF.")

    batch_size = max(1, int(batch_size))
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    total_batches = (len(image_paths) + batch_size - 1) // batch_size
    # Loturile raman pe discul temporar; doar PDF-ul final este scris in destinatie.
    with (
        tempfile.TemporaryDirectory(prefix="bebe-pdf-loturi-") as parts_dir,
        tempfile.TemporaryDirectory(prefix=".bebe-pdf-", dir=pdf_path.parent) as output_dir,
    ):
        final_temporary = Path(output_dir) / pdf_path.name
        parts: list[Path] = []
        for batch_number, start in enumerate(range(0, len(image_paths), batch_size), 1):
            if progress_callback:
                progress_callback(f"PDF: lotul {batch_number}/{total_batches}...")
            part_path = Path(parts_dir) / f"lot_{batch_number:03d}.pdf"
            batch = image_paths[start : start + batch_size]
            # Loturile intermediare nu au nevoie de linearizare pentru citirea pe web.
            with part_path.open("wb") as stream:
                img2pdf.convert(
                    *map(str, batch), engine=img2pdf.Engine.internal, outputstream=stream,
                )
            if not part_path.exists() or part_path.stat().st_size == 0:
                raise RuntimeError(f"Lotul PDF nu a putut fi creat: {part_path.name}")
            parts.append(part_path)

        if len(parts) == 1:
            if progress_callback:
                progress_callback("PDF: scriu fisierul final...")
            shutil.copyfile(parts[0], final_temporary)
        else:
            try:
                import pikepdf
            except ImportError:
                pdftk = shutil.which("pdftk")
                if not pdftk:
                    raise RuntimeError("Lipseste pikepdf sau PDFtk pentru reunirea loturilor PDF.")
                if progress_callback:
                    progress_callback("PDF: unesc loturile fara recomprimare...")
                command = [pdftk, *(str(part) for part in parts), "cat", "output", str(final_temporary)]
                startupinfo = None
                if os.name == "nt":
                    startupinfo = subprocess.STARTUPINFO()
                    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                completed = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    startupinfo=startupinfo,
                    check=False,
                )
                if completed.returncode != 0:
                    detail = (completed.stderr or completed.stdout or "eroare necunoscuta").strip()
                    raise RuntimeError(f"Nu pot uni loturile PDF: {detail}")
            else:
                last_percent = -5

                def report_write_progress(percent: int):
                    nonlocal last_percent
                    if progress_callback and (percent >= last_percent + 5 or percent == 100):
                        last_percent = percent
                        progress_callback(f"PDF: scriu fisierul final ({percent}%)")

                with pikepdf.Pdf.new() as merged:
                    for index, part in enumerate(parts, 1):
                        if progress_callback:
                            progress_callback(f"PDF: reunesc lotul {index}/{total_batches}...")
                        with pikepdf.Pdf.open(part) as source_pdf:
                            merged.pages.extend(source_pdf.pages)
                    with final_temporary.open("wb") as stream:
                        merged.save(stream, progress=report_write_progress if progress_callback else None)

        if not final_temporary.exists() or final_temporary.stat().st_size == 0:
            raise RuntimeError("PDF-ul final temporar este gol.")
        # Inlocuire atomica: un PDF vechi valid nu mai este sters daca apare
        # o eroare in timpul construirii cartii noi.
        os.replace(final_temporary, pdf_path)


def make_thumb_pixmap(img: np.ndarray, size: int = THUMB_SIZE) -> QPixmap:
    """Construieste un thumb size x size cu imaginea centrata pe fundal inchis."""
    h, w = img.shape[:2]
    s = min(size / w, size / h)
    new_w, new_h = max(1, int(w * s)), max(1, int(h * s))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    inner = cv_to_qpixmap(resized)
    canvas = QPixmap(size, size)
    canvas.fill(QColor(THUMB_BG))
    p = QPainter(canvas)
    p.drawPixmap((size - new_w) // 2, (size - new_h) // 2, inner)
    p.end()
    return canvas


def cv_to_qpixmap(
    img: np.ndarray,
    max_dim: int | None = None,
    allow_upscale: bool = False,
) -> QPixmap:
    """Converteste o imagine OpenCV (gri/BGR/BGRA) intr-un QPixmap."""
    if img is None:
        return QPixmap()

    if max_dim is not None:
        h, w = img.shape[:2]
        m = max(h, w)
        if m > max_dim or allow_upscale:
            scale = max_dim / m
            interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
            img = cv2.resize(
                img,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=interpolation,
            )

    if img.ndim == 2:
        h, w = img.shape
        qimg = QImage(img.tobytes(), w, h, w, QImage.Format_Grayscale8)
    elif img.shape[2] == 4:
        h, w = img.shape[:2]
        rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        qimg = QImage(rgba.tobytes(), w, h, 4 * w, QImage.Format_RGBA8888)
    else:
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.tobytes(), w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


# ============================================================
# Worker pentru procesare in background
# ============================================================
class WorkerSignals(QObject):
    finished = pyqtSignal(object, object, str)  # (rezultat brut, preview colorat, filter_id)
    error = pyqtSignal(str)


class ProcessWorker(QRunnable):
    def __init__(self, img: np.ndarray, filepath: Path, filter_id: str,
                 bg_color: tuple, text_color: tuple, blur_filter: str,
                 color_changes: list[tuple[tuple, tuple, int]]):
        super().__init__()
        self.img = img
        self.filepath = filepath
        self.filter_id = filter_id
        self.bg_color = bg_color
        self.text_color = text_color
        self.blur_filter = blur_filter
        self.color_changes = color_changes.copy()
        self.signals = WorkerSignals()

    @pyqtSlot()
    def run(self):
        temporary: Optional[Path] = None
        try:
            fn = FILTERS[self.filter_id]["fn"]
            result = fn(self.img, self.filepath)
            preview = _prepare_filter_preview(
                result, self.bg_color, self.text_color, self.blur_filter, self.color_changes,
            )
            self.signals.finished.emit(result, preview, self.filter_id)
        except Exception:
            if temporary is not None and temporary.exists():
                try:
                    temporary.unlink()
                except OSError:
                    pass
            self.signals.error.emit(traceback.format_exc())


class OcrSignals(QObject):
    finished = pyqtSignal(object, str)
    error = pyqtSignal(str)


class OcrWorker(QRunnable):
    def __init__(self, img: np.ndarray, mode: str):
        super().__init__()
        self.img = img
        self.mode = mode
        self.signals = OcrSignals()

    @pyqtSlot()
    def run(self):
        try:
            result = recognize_image_text(self.img, mode=self.mode, debug=True)
            self.signals.finished.emit(result, self.mode)
        except Exception:
            self.signals.error.emit(traceback.format_exc())


def _apply_colors_to_array(
    img: np.ndarray,
    bg_color: tuple = (255, 255, 255),
    text_color: tuple = (0, 0, 0),
) -> np.ndarray:
    """Aplica separat culorile BGR pentru fundal (>200) si text (<128)."""
    if bg_color == (255, 255, 255) and text_color == (0, 0, 0):
        return img
    if img.ndim == 2:
        intensity = img
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        bgr = img.copy()
        intensity = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bg_mask = intensity > 200
    text_mask = intensity < 128
    bgr[bg_mask] = bg_color
    bgr[text_mask] = text_color
    return bgr


def _apply_bg_color_to_array(img: np.ndarray, bg_color: tuple) -> np.ndarray:
    """Compatibilitate cu apelurile vechi."""
    return _apply_colors_to_array(img, bg_color, (0, 0, 0))


def replace_similar_color(
    img: np.ndarray,
    source_bgr: Optional[tuple],
    target_bgr: Optional[tuple],
    tolerance: int = 18,
) -> np.ndarray:
    """Inlocuieste numai pixelii apropiati de nuanta selectata cu pipeta.

    Distanta este calculata in spatiul BGR. Toleranta este controlata de
    utilizator, astfel incat poate elimina urma mai deschisa a umbrei fara sa
    afecteze litera mai inchisa din fata.
    """
    if img is None or source_bgr is None or target_bgr is None:
        return img

    tolerance = max(0, min(100, int(tolerance)))
    if img.ndim == 2:
        result = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        result = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    else:
        result = img.copy()

    sample = np.asarray(source_bgr, dtype=np.int16).reshape(1, 1, 3)
    pixels = result.astype(np.int16)
    squared_distance = np.sum((pixels - sample) ** 2, axis=2)
    mask = squared_distance <= tolerance * tolerance
    if np.any(mask):
        result[mask] = np.asarray(target_bgr, dtype=np.uint8)
    return result


def replace_similar_colors(
    img: np.ndarray,
    changes: list[tuple[tuple, tuple, int]] | None,
) -> np.ndarray:
    """Aplica mai multe substitutii de culoare fara ca una sa o strice pe alta.

    Toate mastile sunt calculate pe imaginea de intrare, nu pe rezultatul
    intermediar. Astfel, o nuanta transformata in alb nu va fi modificata din
    greseala de o alta regula care are albul ca sursa.
    """
    if not changes:
        return img
    if img.ndim == 2:
        original = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        original = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    else:
        original = img.copy()
    result = original.copy()
    pixels = original.astype(np.int16)
    for source_bgr, target_bgr, tolerance in changes:
        sample = np.asarray(source_bgr, dtype=np.int16).reshape(1, 1, 3)
        tolerance = max(0, min(100, int(tolerance)))
        squared_distance = np.sum((pixels - sample) ** 2, axis=2)
        mask = squared_distance <= tolerance * tolerance
        if np.any(mask):
            result[mask] = np.asarray(target_bgr, dtype=np.uint8)
    return result


BLUR_FILTERS = {
    "none": "Fara blur (default)",
    "gaussian_3": "Gaussian fin (3 x 3)",
    "gaussian_5": "Gaussian mediu (5 x 5)",
    "gaussian_7": "Gaussian puternic (7 x 7)",
    "median_3": "Median (3 x 3)",
    "median_5": "Median (5 x 5)",
    "bilateral": "Bilateral (pastreaza marginile)",
    "box_3": "Box blur (3 x 3)",
    "horizontal": "Blur orizontal",
    "vertical": "Blur vertical",
}


def _apply_blur_filter(img: np.ndarray, blur_id: str = "none") -> np.ndarray:
    """Aplica filtrul blur selectat; pastreaza dimensiunile si canalele."""
    if blur_id == "gaussian_3":
        return cv2.GaussianBlur(img, (3, 3), 0)
    if blur_id == "gaussian_5":
        return cv2.GaussianBlur(img, (5, 5), 0)
    if blur_id == "gaussian_7":
        return cv2.GaussianBlur(img, (7, 7), 0)
    if blur_id == "median_3":
        return cv2.medianBlur(img, 3)
    if blur_id == "median_5":
        return cv2.medianBlur(img, 5)
    if blur_id == "bilateral":
        return cv2.bilateralFilter(img, 7, 45, 45)
    if blur_id == "box_3":
        return cv2.blur(img, (3, 3))
    if blur_id == "horizontal":
        return cv2.blur(img, (5, 1))
    if blur_id == "vertical":
        return cv2.blur(img, (1, 5))
    return img


def _prepare_filter_preview(img: np.ndarray, bg_color: tuple, text_color: tuple,
                            blur_filter: str, changes: list[tuple[tuple, tuple, int]]) -> np.ndarray:
    colored = _apply_colors_to_array(img, bg_color, text_color)
    blurred = _apply_blur_filter(colored, blur_filter)
    return replace_similar_colors(blurred, changes)


def _template_log_text(
    spec: dict,
    filter_id: str,
    output_dir: Path,
    mode: str,
    bg_color: tuple,
    text_color: tuple = (0, 0, 0),
    blur_filter: str = "none",
    files_total: int = 0,
    files_saved: int = 0,
    current_file: Optional[Path] = None,
    output_file: Optional[Path] = None,
    pdf_path: Optional[Path] = None,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
) -> str:
    template_name = spec.get("source_name") or spec.get("label") or filter_id
    lines = [
        "Bebe Text Filter - log salvare",
        f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Template folosit: {template_name}",
        f"Buton/label: {spec.get('label', '')}",
        f"ID filtru: {filter_id}",
        f"Mod salvare: {mode}",
        f"Folder output: {output_dir}",
        f"Calitate JPG: {jpeg_quality}",
        f"Fundal BGR: {bg_color}",
        f"Text BGR: {text_color}",
        f"Blur: {BLUR_FILTERS.get(blur_filter, blur_filter)}",
    ]
    if spec.get("source_path"):
        lines.append(f"Fisier template: {spec['source_path']}")
    if current_file is not None:
        lines.append(f"Imagine sursa: {current_file}")
    if output_file is not None:
        lines.append(f"Imagine salvata: {output_file}")
    if files_total:
        lines.append(f"Imagini gasite: {files_total}")
        lines.append(f"Imagini salvate: {files_saved}")
    if pdf_path is not None:
        lines.append(f"PDF: {pdf_path}")
    else:
        lines.append("PDF: nu a fost generat pentru aceasta salvare")
    return "\n".join(lines) + "\n"


def _ocr_text_blocks(result) -> tuple[str, str, str, int]:
    text = (getattr(result, "text", "") or "").strip()
    reliable_lines = [
        line.text for line in getattr(result, "lines", [])
        if float(getattr(line, "quality", 0.0) or 0.0) >= 0.68
    ]
    filtered_text = "\n".join(reliable_lines).strip()
    hidden_lines = max(0, len(getattr(result, "lines", [])) - len(reliable_lines))
    quality = float(getattr(result, "quality", 0.0) or 0.0)
    confidence = float(getattr(result, "confidence", 0.0) or 0.0)
    warnings = list(getattr(result, "warnings", []) or [])

    header_lines = [
        f"Scor OCR: calitate={quality:.3f}, incredere={confidence:.3f}",
    ]
    if hidden_lines:
        header_lines.append(f"Randuri ascunse ca nesigure: {hidden_lines}")
    if warnings:
        header_lines.extend(warnings)

    saved_text = "\n".join(header_lines)
    if filtered_text:
        saved_text += "\n\nText filtrat:\n" + filtered_text
    if text and text != filtered_text:
        saved_text += "\n\nText brut OCR:\n" + text
    return saved_text.rstrip() + "\n", filtered_text, text, hidden_lines


class RotateSignals(QObject):
    progress = pyqtSignal(int, int, str)
    done = pyqtSignal(list)
    error = pyqtSignal(str)


class RotateWorker(QRunnable):
    """Roteste fizic imaginile selectate, fara a atinge originalul pana cand
    noul fisier a fost scris complet intr-un fisier temporar."""

    def __init__(self, files: list[Path], degrees: int):
        super().__init__()
        self.files = files
        self.degrees = degrees
        self.signals = RotateSignals()

    @pyqtSlot()
    def run(self):
        try:
            rotation_code = {
                90: cv2.ROTATE_90_CLOCKWISE,
                -90: cv2.ROTATE_90_COUNTERCLOCKWISE,
                180: cv2.ROTATE_180,
            }.get(self.degrees)
            if rotation_code is None:
                raise ValueError(f"Unghi de rotire neacceptat: {self.degrees}")

            rotated_paths: list[Path] = []
            total = len(self.files)
            for index, source in enumerate(self.files, 1):
                self.signals.progress.emit(index, total, source.name)
                image = imread_unicode(source)
                if image is None:
                    raise RuntimeError(f"Nu pot citi imaginea: {source}")

                rotated = cv2.rotate(image, rotation_code)
                temporary = source.with_name(f"{source.stem}.__rotire_temporara__{source.suffix}")
                params = (
                    [cv2.IMWRITE_JPEG_QUALITY, 100]
                    if source.suffix.lower() in {".jpg", ".jpeg"}
                    else []
                )
                if not imwrite_unicode(temporary, rotated, params):
                    raise RuntimeError(f"Nu pot scrie imaginea rotita: {temporary}")
                temporary.replace(source)
                rotated_paths.append(source)

            self.signals.done.emit(rotated_paths)
        except Exception:
            self.signals.error.emit(traceback.format_exc())


class BatchSaveWorker(QRunnable):
    def __init__(self, files: list[Path], output_dir: Path, filter_id: str,
                 bg_color: tuple = (255, 255, 255),
                 text_color: tuple = (0, 0, 0),
                 blur_filter: str = "none",
                 color_picker_changes: Optional[list[tuple[tuple, tuple, int]]] = None):
        super().__init__()
        self.files = files
        self.output_dir = output_dir
        self.filter_id = filter_id
        self.bg_color = bg_color
        self.text_color = text_color
        self.blur_filter = blur_filter
        self.color_picker_changes = list(color_picker_changes or [])
        self.signals = BatchSignals()

    @pyqtSlot()
    def run(self):
        try:
            spec = FILTERS[self.filter_id]
            fn = spec["fn"]
            jpeg_q = DEFAULT_JPEG_QUALITY  # acelasi pentru toate filtrele acum

            self.output_dir.mkdir(parents=True, exist_ok=True)
            jpg_paths: list[Path] = []
            pdf_path: Optional[Path] = None
            pdf_seconds: Optional[float] = None

            total = len(self.files)
            for i, f in enumerate(self.files, 1):
                img = imread_unicode(f)
                if img is None:
                    self.signals.progress.emit(i, total, f"Nu pot citi: {f.name}")
                    continue
                result = fn(img, f)
                # Aplicam culoarea de fundal aleasa
                result = _apply_colors_to_array(result, self.bg_color, self.text_color)
                result = _apply_blur_filter(result, self.blur_filter)
                result = replace_similar_colors(result, self.color_picker_changes)
                # Toate filtrele ajung aici dupa rezolutia finala: compresia
                # JPEG unica este facuta inainte ca pagina sa intre in PDF.
                out_jpg = self.output_dir / (f.stem + ".jpg")
                if not compress_image_for_pdf(out_jpg, result, jpeg_q):
                    raise RuntimeError(f"Nu pot comprima imaginea: {out_jpg}")
                jpg_paths.append(out_jpg)
                self.signals.progress.emit(i, total, f.name)

            # PDF generat ÎNTOTDEAUNA (indiferent de filtru), cu poze in ordinea fisierelor
            if HAS_IMG2PDF and jpg_paths:
                pdf_started_at = perf_counter()
                self.signals.pdf_started.emit()
                # Sortam alfabetic ca sa garantam ordinea, chiar daca jpg_paths nu mai e in ordine
                ordered = sorted(jpg_paths, key=lambda p: p.name.lower())
                pdf_path = self.output_dir / "Output.pdf"
                build_pdf_in_batches(
                    ordered,
                    pdf_path,
                    progress_callback=self.signals.pdf_progress.emit,
                )
                pdf_seconds = perf_counter() - pdf_started_at

            log_text = _template_log_text(
                spec,
                self.filter_id,
                self.output_dir,
                mode="toate imaginile",
                bg_color=self.bg_color,
                text_color=self.text_color,
                blur_filter=self.blur_filter,
                files_total=total,
                files_saved=len(jpg_paths),
                pdf_path=pdf_path,
                jpeg_quality=jpeg_q,
            )
            (self.output_dir / "template_folosit.log").write_text(log_text, encoding="utf-8")

            self.signals.done.emit(str(self.output_dir), pdf_seconds)
        except Exception:
            self.signals.error.emit(traceback.format_exc())


class ColorPickerApplySignals(QObject):
    thumbnail_ready = pyqtSignal(object, str)
    progress = pyqtSignal(int, int, str)
    done = pyqtSignal(int)
    error = pyqtSignal(str)


def make_thumbnail_array(img: np.ndarray, size: int) -> np.ndarray:
    """Versiune OpenCV a miniaturii; poate rula sigur in worker-ul de fundal."""
    if img.ndim == 2:
        source = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        source = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    else:
        source = img
    height, width = source.shape[:2]
    scale = min(size / width, size / height)
    resized = cv2.resize(
        source,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.full((size, size, 3), 31, dtype=np.uint8)
    rh, rw = resized.shape[:2]
    top = (size - rh) // 2
    left = (size - rw) // 2
    canvas[top:top + rh, left:left + rw] = resized
    return canvas


class ColorPickerApplyWorker(QRunnable):
    """Pregateste pe rand miniaturile corectate pentru fiecare pagina din lista.

    Nu scrie nimic pe disc: este o aplicare vizibila in aplicatie. Salvarea
    definitiva ramane controlata de butoanele obisnuite de salvare.
    """

    def __init__(
        self,
        files: list[Path],
        filter_id: Optional[str],
        bg_color: tuple,
        text_color: tuple,
        blur_filter: str,
        color_picker_changes: list[tuple[tuple, tuple, int]],
        thumbnail_size: int,
    ):
        super().__init__()
        self.files = files
        self.filter_id = filter_id
        self.bg_color = bg_color
        self.text_color = text_color
        self.blur_filter = blur_filter
        self.color_picker_changes = list(color_picker_changes)
        self.thumbnail_size = thumbnail_size
        self.signals = ColorPickerApplySignals()

    @pyqtSlot()
    def run(self):
        try:
            fn = FILTERS[self.filter_id]["fn"] if self.filter_id else None
            total = len(self.files)
            for index, path in enumerate(self.files, 1):
                original = imread_unicode(path)
                if original is None:
                    self.signals.progress.emit(index, total, path.name)
                    continue
                if fn is not None:
                    display = fn(original, path)
                    display = _apply_colors_to_array(display, self.bg_color, self.text_color)
                    display = _apply_blur_filter(display, self.blur_filter)
                else:
                    display = original
                display = replace_similar_colors(display, self.color_picker_changes)
                self.signals.thumbnail_ready.emit(
                    make_thumbnail_array(display, self.thumbnail_size), str(path)
                )
                self.signals.progress.emit(index, total, path.name)
            self.signals.done.emit(total)
        except Exception:
            self.signals.error.emit(traceback.format_exc())


class BatchSignals(QObject):
    progress = pyqtSignal(int, int, str)
    pdf_started = pyqtSignal()
    pdf_progress = pyqtSignal(str)
    done = pyqtSignal(str, object)  # (folder, durata PDF sau None)
    error = pyqtSignal(str)


class BatchOcrSignals(QObject):
    progress = pyqtSignal(int, int, str)
    done = pyqtSignal(str, str, int)
    error = pyqtSignal(str)


class BatchOcrWorker(QRunnable):
    def __init__(self, files: list[Path], output_dir: Path, mode: str):
        super().__init__()
        self.files = files
        self.output_dir = output_dir
        self.mode = mode
        self.signals = BatchOcrSignals()

    @pyqtSlot()
    def run(self):
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            suffix = OCR_MODE_SUFFIXES.get(self.mode, self.mode)
            combined_parts: list[str] = []
            saved_count = 0
            total = len(self.files)

            for i, image_path in enumerate(self.files, 1):
                self.signals.progress.emit(i, total, image_path.name)
                txt_path = self.output_dir / f"{image_path.stem}.ocr-{suffix}.txt"
                preview_path = self.output_dir / f"{image_path.stem}.ocr-{suffix}-preview.jpg"
                result = recognize_file(image_path, mode=self.mode, debug_path=preview_path)
                saved_text, filtered_text, raw_text, _hidden = _ocr_text_blocks(result)
                txt_path.write_text(saved_text, encoding="utf-8")

                useful_text = filtered_text or raw_text
                combined_parts.append(
                    f"===== {i:03d}. {image_path.name} =====\n"
                    f"{useful_text.strip() if useful_text else '[fara text OCR sigur]'}\n"
                )
                saved_count += 1

            combined_path = self.output_dir / f"OCR_TOATE_IMAGINILE-{suffix}.txt"
            combined_path.write_text("\n".join(combined_parts).rstrip() + "\n", encoding="utf-8")
            self.signals.done.emit(str(self.output_dir), str(combined_path), saved_count)
        except Exception:
            self.signals.error.emit(traceback.format_exc())


# ============================================================
# Color picker pentru fundal (popup cu nuante de galben)
# ============================================================
class BgColorPicker(QToolButton):
    """Buton patrat care deschide popup cu 8 nuante (alb + 7 galbenuri).
    Emite color_selected(BGR tuple) la selectie."""

    color_selected = pyqtSignal(tuple)  # (B, G, R)

    SHADES_RGB = [
        ((255, 255, 255), "Alb pur (default)"),
        ((255, 253, 235), "Crem deschis"),
        ((255, 250, 205), "Galben pal"),
        ((252, 245, 184), "Lemon chiffon"),
        ((250, 240, 165), "Galben moale"),
        ((245, 232, 145), "Crem cald"),
        ((240, 220, 130), "Galben mediu"),
        ((235, 210, 110), "Galben auriu"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(28, 28)
        self.setToolTip("Schimba culoarea de fundal a imaginilor")
        self.setCursor(Qt.PointingHandCursor)
        self.setPopupMode(QToolButton.InstantPopup)
        self._set_swatch((250, 240, 165))  # arata galben pal in mod default

        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background:#2b2b2b; color:#ddd; border:1px solid #555; padding:4px; }"
            "QMenu::item { padding:6px 18px 6px 32px; border-radius:3px; }"
            "QMenu::item:selected { background:#1565c0; color:white; }"
            "QMenu::icon { left:6px; }"
        )
        for rgb, name in self.SHADES_RGB:
            r, g, b = rgb
            pix = QPixmap(20, 20)
            pix.fill(QColor(r, g, b))
            action = QAction(QIcon(pix), name, menu)
            # In OpenCV folosim BGR
            action.triggered.connect(lambda _checked, c=(b, g, r), v=rgb:
                                     self._on_pick(c, v))
            menu.addAction(action)
        self.setMenu(menu)
        # Eliminam sageata implicita
        self.setStyleSheet(self.styleSheet() + " QToolButton::menu-indicator { image: none; width: 0; }")

    def _set_swatch(self, rgb):
        r, g, b = rgb
        self.setStyleSheet(
            f"QToolButton {{"
            f"  background:rgb({r},{g},{b});"
            f"  border:2px solid #888;"
            f"  border-radius:4px;"
            f"}}"
            f"QToolButton:hover {{ border:2px solid #fff; }}"
        )

    def _on_pick(self, bgr, rgb):
        self._set_swatch(rgb)
        self.color_selected.emit(bgr)

    def set_bgr(self, bgr):
        b, g, r = bgr
        self._set_swatch((r, g, b))


class TextColorPicker(QToolButton):
    """Buton patrat cu paleta de culori inchise pentru text."""

    color_selected = pyqtSignal(tuple)  # BGR

    SHADES_RGB = [
        ((0, 0, 0), "Negru (default)"),
        ((22, 42, 92), "Bleumarin"),
        ((18, 66, 128), "Albastru inchis"),
        ((92, 52, 24), "Maro inchis"),
        ((22, 88, 45), "Verde inchis"),
        ((128, 25, 25), "Rosu inchis"),
        ((92, 20, 48), "Bordo"),
        ((72, 36, 105), "Mov inchis"),
        ((48, 48, 48), "Gri antracit"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(28, 28)
        self.setToolTip("Schimba culoarea textului")
        self.setCursor(Qt.PointingHandCursor)
        self.setPopupMode(QToolButton.InstantPopup)
        self._set_swatch((0, 0, 0))
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background:#2b2b2b; color:#ddd; border:1px solid #555; padding:4px; }"
            "QMenu::item { padding:6px 18px 6px 32px; border-radius:3px; }"
            "QMenu::item:selected { background:#1565c0; color:white; }"
            "QMenu::icon { left:6px; }"
        )
        for rgb, name in self.SHADES_RGB:
            r, g, b = rgb
            pix = QPixmap(20, 20)
            pix.fill(QColor(r, g, b))
            action = QAction(QIcon(pix), name, menu)
            action.triggered.connect(
                lambda _checked, c=(b, g, r), v=rgb: self._on_pick(c, v)
            )
            menu.addAction(action)
        self.setMenu(menu)
        self.setStyleSheet(self.styleSheet() +
                           " QToolButton::menu-indicator { image: none; width: 0; }")

    def _set_swatch(self, rgb):
        r, g, b = rgb
        self.setStyleSheet(
            f"QToolButton {{ background:rgb({r},{g},{b}); border:2px solid #888;"
            f" border-radius:4px; }}"
            f"QToolButton:hover {{ border:2px solid #fff; }}"
        )

    def _on_pick(self, bgr, rgb):
        self._set_swatch(rgb)
        self.color_selected.emit(bgr)

    def set_bgr(self, bgr):
        b, g, r = bgr
        self._set_swatch((r, g, b))


class BlurFilterPicker(QToolButton):
    """Buton patrat cu lista filtrelor blur aplicate rezultatului final."""

    filter_selected = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(28, 28)
        self.setToolTip("Alege un filtru blur pentru preview si salvare")
        self.setCursor(Qt.PointingHandCursor)
        self.setPopupMode(QToolButton.InstantPopup)
        self.setText("B")
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background:#2b2b2b; color:#ddd; border:1px solid #555; padding:4px; }"
            "QMenu::item { padding:6px 18px; border-radius:3px; }"
            "QMenu::item:selected { background:#1565c0; color:white; }"
        )
        self._actions = {}
        for blur_id, name in BLUR_FILTERS.items():
            action = QAction(name, menu)
            action.setCheckable(True)
            action.triggered.connect(
                lambda _checked, selected=blur_id: self._on_pick(selected)
            )
            menu.addAction(action)
            self._actions[blur_id] = action
        self.setMenu(menu)
        self.setStyleSheet(
            "QToolButton { background:#555; color:white; font-weight:bold;"
            " border:2px solid #888; border-radius:4px; }"
            "QToolButton:hover { border:2px solid #fff; }"
            "QToolButton::menu-indicator { image:none; width:0; }"
        )
        self.set_filter("none")

    def _on_pick(self, blur_id: str):
        self.set_filter(blur_id)
        self.filter_selected.emit(blur_id)

    def set_filter(self, blur_id: str):
        if blur_id not in BLUR_FILTERS:
            blur_id = "none"
        for key, action in self._actions.items():
            action.setChecked(key == blur_id)
        active = blur_id != "none"
        self.setText("B" if not active else "B+")
        self.setToolTip(f"Blur: {BLUR_FILTERS[blur_id]}")


# ============================================================
# Pipeta pentru alegerea unei nuante direct din imagine
# ============================================================
class ColorPickerDialog(QDialog):
    """Panou nemodal pentru eliminarea unei nuante cu o alta culoare."""

    pick_requested = pyqtSignal(str)          # "source" sau "target"
    target_selected = pyqtSignal(tuple)       # BGR
    tolerance_changed = pyqtSignal(int)
    reset_requested = pyqtSignal()
    apply_requested = pyqtSignal()
    undo_requested = pyqtSignal()
    redo_requested = pyqtSignal()

    TARGET_COLORS = [
        ((255, 255, 255), "Alb pur"),
        ((245, 245, 245), "Gri foarte deschis"),
        ((235, 253, 255), "Crem deschis"),
        ((205, 250, 255), "Galben pal"),
        ((0, 0, 0), "Negru"),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Color Picker - corecteaza scrisul dublu")
        self.setWindowFlags(self.windowFlags() | Qt.Tool)
        self.setModal(False)
        self.setMinimumWidth(370)
        self.resize(400, 590)
        self.setStyleSheet(
            "QDialog { background:#202124; color:#eee; }"
            "QLabel { color:#eee; }"
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        title = QLabel("Color Picker")
        title.setStyleSheet("font-size:19px; font-weight:bold; color:#81d4fa;")
        outer.addWidget(title)

        self.instruction = QLabel(
            "1. Selecteaza nuanta mai deschisa din dublura.\n"
            "2. Alege culoarea care o acopera."
        )
        self.instruction.setWordWrap(True)
        self.instruction.setStyleSheet("color:#c7d1d8; padding-bottom:2px;")
        outer.addWidget(self.instruction)

        self.btn_pick_source = QPushButton("1. Selecteaza nuanta de eliminat")
        self.btn_pick_source.setMinimumHeight(38)
        self.btn_pick_source.clicked.connect(lambda: self.pick_requested.emit("source"))
        outer.addWidget(self.btn_pick_source)

        self.source_swatch = QLabel()
        self.source_swatch.setMinimumHeight(34)
        self.source_swatch.setAlignment(Qt.AlignCenter)
        outer.addWidget(self.source_swatch)

        self.btn_pick_target = QPushButton("2. Selecteaza culoarea de acoperire")
        self.btn_pick_target.setMinimumHeight(38)
        self.btn_pick_target.clicked.connect(lambda: self.pick_requested.emit("target"))
        outer.addWidget(self.btn_pick_target)

        self.target_swatch = QLabel()
        self.target_swatch.setMinimumHeight(34)
        self.target_swatch.setAlignment(Qt.AlignCenter)
        outer.addWidget(self.target_swatch)

        self.changes_title = QLabel("Nuante pregatite: 0")
        self.changes_title.setStyleSheet("color:#a8c7fa; font-weight:bold; padding-top:2px;")
        outer.addWidget(self.changes_title)
        self.changes_list = QListWidget()
        self.changes_list.setMaximumHeight(112)
        self.changes_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.changes_list.setStyleSheet(
            "QListWidget { background:#17181a; color:#e8eaed; border:1px solid #4f6470;"
            " border-radius:4px; padding:2px; }"
            "QListWidget::item { padding:3px 5px; }"
        )
        outer.addWidget(self.changes_list)

        palette_title = QLabel("Sau alege direct culoarea de acoperire")
        palette_title.setStyleSheet("color:#a8c7fa; font-weight:bold; padding-top:3px;")
        outer.addWidget(palette_title)
        palette = QGridLayout()
        palette.setHorizontalSpacing(6)
        palette.setVerticalSpacing(6)
        for index, (rgb, name) in enumerate(self.TARGET_COLORS):
            r, g, b = rgb
            button = QPushButton(name)
            button.setMinimumHeight(30)
            button.setStyleSheet(
                f"QPushButton {{ background:rgb({r},{g},{b}); color:"
                f"{'#111' if (r * 299 + g * 587 + b * 114) > 145000 else '#fff'}; "
                "border:1px solid #777; border-radius:4px; padding:3px 7px; }"
                "QPushButton:hover { border:2px solid #81d4fa; }"
            )
            button.clicked.connect(
                lambda _checked=False, color=(b, g, r): self.target_selected.emit(color)
            )
            row, column = divmod(index, 2)
            palette.addWidget(button, row, column)
        outer.addLayout(palette)

        tolerance_row = QHBoxLayout()
        tolerance_row.setContentsMargins(0, 4, 0, 0)
        tolerance_label = QLabel("Toleranta")
        tolerance_label.setToolTip("Cat de apropiati trebuie sa fie pixelii de nuanta aleasa")
        self.tolerance_value = QLabel()
        self.tolerance_value.setStyleSheet("color:#81d4fa; font-weight:bold;")
        self.tolerance_slider = QSlider(Qt.Horizontal)
        self.tolerance_slider.setRange(0, 80)
        self.tolerance_slider.setValue(18)
        self.tolerance_slider.valueChanged.connect(self._on_tolerance_change)
        tolerance_row.addWidget(tolerance_label)
        tolerance_row.addWidget(self.tolerance_slider, 1)
        tolerance_row.addWidget(self.tolerance_value)
        outer.addLayout(tolerance_row)

        self.hover_color = QLabel("Pixel sub cursor: -")
        self.hover_color.setStyleSheet("color:#b0bec5; font-size:11px;")
        outer.addWidget(self.hover_color)

        bottom = QHBoxLayout()
        self.btn_reset = QPushButton("Reset toate nuantele")
        self.btn_reset.setToolTip("Sterge toate schimbarile Color Picker si restaureaza aspectul fara aceste corectii")
        self.btn_reset.setStyleSheet(
            "QPushButton { background:#6d3030; color:#fff; border:1px solid #a65a5a;"
            " border-radius:4px; padding:7px 10px; }"
            "QPushButton:hover { background:#813838; }"
        )
        self.btn_reset.clicked.connect(self.reset_requested)
        apply = QPushButton("Aplica")
        apply.setToolTip("Confirma corectia pentru toate paginile si pentru salvarile ulterioare")
        apply.setStyleSheet(
            "QPushButton { background:#00897b; color:white; border:1px solid #4db6ac;"
            " border-radius:4px; padding:7px 12px; font-weight:bold; }"
            "QPushButton:hover { background:#00a896; }"
        )
        apply.clicked.connect(self._apply_and_close)
        close = QPushButton("Inchide")
        close.setStyleSheet(
            "QPushButton { background:#37474f; color:white; border:1px solid #607d8b;"
            " border-radius:4px; padding:7px 14px; }"
            "QPushButton:hover { background:#455a64; }"
        )
        close.clicked.connect(self.reject)
        bottom.addWidget(self.btn_reset)
        bottom.addStretch(1)
        bottom.addWidget(apply)
        bottom.addWidget(close)
        outer.addLayout(bottom)

        self.set_colors(None, None)
        self.set_changes([])
        self._on_tolerance_change(self.tolerance_slider.value())
        self.set_pick_mode(None)

    @staticmethod
    def _swatch_style(bgr: Optional[tuple]) -> str:
        if bgr is None:
            return (
                "background:#303134; color:#bdbdbd; border:1px dashed #777;"
                " border-radius:4px; padding:5px;"
            )
        b, g, r = bgr
        luminance = r * 299 + g * 587 + b * 114
        text = "#111" if luminance > 145000 else "#fff"
        return (
            f"background:rgb({r},{g},{b}); color:{text}; border:2px solid #90caf9;"
            " border-radius:4px; padding:5px; font-weight:bold;"
        )

    @staticmethod
    def _color_text(prefix: str, bgr: Optional[tuple]) -> str:
        if bgr is None:
            return f"{prefix}: inca nealeasa"
        b, g, r = bgr
        return f"{prefix}: BGR ({b}, {g}, {r})"

    def set_colors(self, source_bgr: Optional[tuple], target_bgr: Optional[tuple]):
        self.source_swatch.setText(self._color_text("Nuanta eliminata", source_bgr))
        self.source_swatch.setStyleSheet(self._swatch_style(source_bgr))
        self.target_swatch.setText(self._color_text("Culoare de acoperire", target_bgr))
        self.target_swatch.setStyleSheet(self._swatch_style(target_bgr))
        self.btn_pick_target.setEnabled(source_bgr is not None)

    def set_changes(self, changes: list[tuple[tuple, tuple, int]]):
        self.changes_list.clear()
        self.changes_title.setText(f"Nuante pregatite: {len(changes)}  (Ctrl+Z / Ctrl+Y)")
        for index, (source, target, tolerance) in enumerate(changes, 1):
            sb, sg, sr = source
            tb, tg, tr = target
            self.changes_list.addItem(
                f"{index}. ({sb}, {sg}, {sr})  →  ({tb}, {tg}, {tr})   tol. {tolerance}"
            )
        self.btn_reset.setEnabled(bool(changes))

    def set_hover_color(self, bgr: Optional[tuple]):
        self.hover_color.setText(
            "Pixel sub cursor: -" if bgr is None else self._color_text("Pixel sub cursor", bgr)
        )

    def set_pick_mode(self, mode: Optional[str]):
        source_active = mode == "source"
        target_active = mode == "target"
        normal = (
            "QPushButton { background:#263238; color:#eee; border:1px solid #607d8b;"
            " border-radius:5px; font-weight:bold; }"
            "QPushButton:hover { background:#37474f; }"
        )
        active = (
            "QPushButton { background:#0288d1; color:white; border:2px solid #81d4fa;"
            " border-radius:5px; font-weight:bold; }"
        )
        self.btn_pick_source.setStyleSheet(active if source_active else normal)
        self.btn_pick_target.setStyleSheet(active if target_active else normal)
        if source_active:
            self.instruction.setText("Muta cursorul peste litera mai deschisa si fa click. Cercului marit iti arata pixelii.")
        elif target_active:
            self.instruction.setText("Fa click pe culoarea dorita din pagina sau alege una din paleta de mai jos.")
        else:
            self.instruction.setText(
                "Alege nuanta de eliminat, apoi culoarea care o acopera. "
                "Corectia se vede imediat in preview; confirma cu 'Aplica'."
            )

    def set_tolerance(self, tolerance: int):
        self.tolerance_slider.blockSignals(True)
        self.tolerance_slider.setValue(max(0, min(80, int(tolerance))))
        self.tolerance_slider.blockSignals(False)
        self._on_tolerance_change(self.tolerance_slider.value())

    def _on_tolerance_change(self, value: int):
        self.tolerance_value.setText(str(value))
        self.tolerance_changed.emit(value)

    def _apply_and_close(self):
        self.apply_requested.emit()
        self.accept()

    def keyPressEvent(self, event):
        if event.modifiers() & Qt.ControlModifier:
            if event.key() == Qt.Key_Z:
                self.undo_requested.emit()
                event.accept()
                return
            if event.key() == Qt.Key_Y:
                self.redo_requested.emit()
                event.accept()
                return
        super().keyPressEvent(event)


# ============================================================
# Widget pentru thumbnails
# ============================================================
class ThumbList(QListWidget):
    itemsDeleted = pyqtSignal(list)
    orderChanged = pyqtSignal()
    thumbnailZoomRequested = pyqtSignal(float)

    def __init__(self):
        super().__init__()
        self.thumbnail_size = THUMB_SIZE
        self.setViewMode(QListView.IconMode)
        self.setIconSize(QSize(self.thumbnail_size, self.thumbnail_size))
        # gridSize = celula fixa pentru fiecare item -> latime uniforma, fara saritura
        self.setGridSize(self._item_size())
        self.setResizeMode(QListView.Adjust)
        self.setFlow(QListView.TopToBottom)
        self.setWrapping(False)
        self.setMovement(QListView.Snap)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setDragDropOverwriteMode(False)
        self.setSpacing(2)
        self.setUniformItemSizes(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setTextElideMode(Qt.ElideMiddle)
        self.setWordWrap(False)
        self.setSelectionRectVisible(False)
        self.setToolTip("Ctrl + rotița mouse-ului: mărește sau micșorează miniaturile")
        # Border 1px inclus si cand NU e selectat -> dimensiune constanta = nicio sariutra
        self.setStyleSheet(
            "QListWidget { background:#2b2b2b; color:#ddd; border:none; outline:0; }"
            "QListWidget::item {"
            "  border:1px solid transparent;"
            "  border-radius:3px;"
            "  padding:2px;"
            "  margin:0;"
            "}"
            "QListWidget::item:selected {"
            "  background:#1565c0;"
            "  color:white;"
            "  border:1px solid #64b5f6;"
            "}"
        )
        self._files: list[Path] = []

    def _item_size(self) -> QSize:
        return QSize(self.thumbnail_size + 12, self.thumbnail_size + THUMB_TEXT_H)

    def _placeholder_icon(self) -> QIcon:
        placeholder = QPixmap(self.thumbnail_size, self.thumbnail_size)
        placeholder.fill(QColor(THUMB_BG))
        return QIcon(placeholder)

    def set_thumbnail_size(self, size: int):
        """Redimensioneaza celulele; imaginile reale sunt reincarcate asincron."""
        size = max(64, min(360, int(size)))
        if size == self.thumbnail_size:
            return
        self.thumbnail_size = size
        self.setIconSize(QSize(size, size))
        item_size = self._item_size()
        placeholder_icon = self._placeholder_icon()
        for index in range(self.count()):
            item = self.item(index)
            if item is not None:
                item.setSizeHint(item_size)
                item.setIcon(placeholder_icon)
        self.setGridSize(item_size)

    def populate(self, files: list[Path]):
        self.clear()
        self._files = list(files)
        item_size = self._item_size()
        # placeholder pentru pana se incarca thumb-ul real (fundal uniform)
        placeholder_icon = self._placeholder_icon()
        for f in files:
            item = QListWidgetItem(f.name)
            item.setData(Qt.UserRole, str(f))
            item.setSizeHint(item_size)
            item.setTextAlignment(Qt.AlignHCenter | Qt.AlignBottom)
            item.setToolTip(f.name)
            item.setIcon(placeholder_icon)
            item.setFlags(
                item.flags()
                | Qt.ItemIsEnabled
                | Qt.ItemIsSelectable
                | Qt.ItemIsDragEnabled
                | Qt.ItemIsDropEnabled
            )
            self.addItem(item)

    def _sync_files_from_items(self):
        self._files = [
            Path(item.data(Qt.UserRole))
            for i in range(self.count())
            if (item := self.item(i)) is not None
        ]

    def files(self) -> list[Path]:
        self._sync_files_from_items()
        return list(self._files)

    def item_for_path(self, path: Path):
        target = str(path)
        for i in range(self.count()):
            item = self.item(i)
            if item is not None and item.data(Qt.UserRole) == target:
                return item
        return None

    def delete_selected_items(self):
        selected = self.selectedItems()
        if not selected:
            return
        paths = [Path(item.data(Qt.UserRole)) for item in selected]
        rows = sorted({self.row(item) for item in selected}, reverse=True)
        for row in rows:
            self.takeItem(row)
        self._sync_files_from_items()
        self.itemsDeleted.emit(paths)

    def contextMenuEvent(self, event):
        item = self.itemAt(event.pos())
        if item is None:
            return
        if not item.isSelected():
            self.clearSelection()
            item.setSelected(True)
            self.setCurrentItem(item)

        selected_count = len(self.selectedItems())
        menu = QMenu(self)
        text = (
            "Sterge pagina selectata din lista"
            if selected_count == 1
            else f"Sterge {selected_count} pagini selectate din lista"
        )
        delete_action = menu.addAction(text)
        delete_action.setShortcut("Delete")
        if menu.exec_(event.globalPos()) == delete_action:
            self.delete_selected_items()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Delete:
            self.delete_selected_items()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        """Ctrl+Scroll peste lista modifica exclusiv marimea miniaturilor."""
        if event.modifiers() & Qt.ControlModifier:
            delta = event.angleDelta().y()
            if delta:
                self.thumbnailZoomRequested.emit(1.15 if delta > 0 else 1 / 1.15)
                event.accept()
                return
        super().wheelEvent(event)

    def mousePressEvent(self, event):
        if (
            event.button() == Qt.LeftButton
            and event.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier)
        ):
            item = self.itemAt(event.pos())
            if item is not None:
                item.setSelected(not item.isSelected())
                self.setCurrentItem(item)
                event.accept()
                return
        super().mousePressEvent(event)

    def dropEvent(self, event):
        super().dropEvent(event)
        self._sync_files_from_items()
        self.orderChanged.emit()


# ============================================================
# Aplicatia principala
# ============================================================
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Bebe Text Filter")
        if APP_ICON_PATH.exists():
            self.setWindowIcon(QIcon(str(APP_ICON_PATH)))
        self.resize(1500, 900)

        self.cfg = load_config()
        self.thread_pool = QThreadPool.globalInstance()

        self.current_folder: Optional[Path] = None
        self.current_file: Optional[Path] = None
        self.current_original: Optional[np.ndarray] = None
        self.current_processed: Optional[np.ndarray] = None
        self.current_filter_id: Optional[str] = None
        self.current_ocr_mode: Optional[str] = None
        # Modul "vezi original" e lipicios, la fel ca filtrele: ramane activ si
        # cand trecem pe alta imagine, pana cand apasam un buton de filtru.
        self.view_original: bool = False
        self.active_filter_btn: Optional[QPushButton] = None
        self.photoscape_filter_ids = list(PHOTOSCAPE_FILTER_IDS)
        self.preview_source_img: Optional[np.ndarray] = None
        self.preview_zoom: float = 1.0
        self.thumbnail_zoom: float = 1.0
        # Corectie interactiva: valorile din dialog sunt provizorii pana cand
        # utilizatorul apasa "Aplica". Doar valorile confirmate
        # ajung in fisierele salvate si in procesarea pe toate imaginile.
        # O sesiune poate contine multe nuante. ``color_pick_changes`` este
        # lista provizorie din fereastra Color Picker, iar
        # ``color_replace_changes`` este lista deja confirmata cu „Aplica”.
        # Fiecare element este: (BGR de eliminat, BGR de acoperire, toleranta).
        self.color_pick_source_bgr: Optional[tuple] = None
        self.color_pick_target_bgr: Optional[tuple] = None
        self.color_pick_tolerance: int = 18
        self.color_pick_changes: list[tuple[tuple, tuple, int]] = []
        self.color_replace_changes: list[tuple[tuple, tuple, int]] = []
        # Stari complete, nu doar ultima culoare: astfel Ctrl+Z/Ctrl+Y merg
        # corect chiar dupa zeci sau sute de alegeri.
        self.color_picker_undo_stack: list[list[tuple[tuple, tuple, int]]] = []
        self.color_picker_redo_stack: list[list[tuple[tuple, tuple, int]]] = []
        self.color_pick_mode: Optional[str] = None
        self.color_picker_dialog: Optional[ColorPickerDialog] = None
        self.color_magnifier: Optional[QLabel] = None
        self._is_busy: bool = False
        # Culori BGR memorate intre sesiuni.
        self.bg_color: tuple = tuple(self.cfg.get("bg_color", [255, 255, 255]))
        self.text_color: tuple = tuple(self.cfg.get("text_color", [0, 0, 0]))
        self.blur_filter: str = self.cfg.get("blur_filter", "none")
        if self.blur_filter not in BLUR_FILTERS:
            self.blur_filter = "none"

        self._build_ui()
        self._wire()
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

        # Restore last folder
        last = self.cfg.get("last_folder")
        if last and Path(last).is_dir():
            self.set_folder(Path(last))

    # ---------- UI ----------
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top bar
        top = QHBoxLayout()
        top.setContentsMargins(8, 6, 8, 6)
        top.setSpacing(8)
        folder_lbl = QLabel("Folder:")
        folder_lbl.setStyleSheet("color:#aaa;")
        self.folder_label = QLabel("Niciun folder selectat")
        self.folder_label.setStyleSheet("color:#ddd; font-weight:bold;")
        self.folder_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.btn_settings = QPushButton("Set\u0103ri")
        self.btn_settings.setIcon(self.style().standardIcon(QStyle.SP_FileDialogDetailedView))
        self.btn_about = QPushButton("About")
        self.btn_about.setIcon(self.style().standardIcon(QStyle.SP_MessageBoxInformation))
        for button in (self.btn_settings, self.btn_about):
            button.setMinimumHeight(36)
            button.setCursor(Qt.PointingHandCursor)
            button.setStyleSheet(
                "QPushButton { background:#3a3a3a; color:#eee; border:1px solid #555;"
                " border-radius:5px; padding:4px 12px; }"
                "QPushButton:hover { background:#4a4a4a; }"
                "QPushButton:disabled { background:#333; color:#888; }"
            )
        self.btn_choose = QPushButton("  Alege folder cu imagini")
        self.btn_choose.setIcon(self.style().standardIcon(QStyle.SP_DirOpenIcon))
        self.btn_choose.setIconSize(QSize(20, 20))
        self.btn_choose.setMinimumHeight(36)
        self.btn_choose.setCursor(Qt.PointingHandCursor)
        self.btn_choose.setToolTip("Deschide selectorul de folder (Ctrl+O)")
        self.btn_choose.setShortcut("Ctrl+O")
        self.btn_choose.setStyleSheet(
            "QPushButton {"
            "  background:#e67e22; color:white; font-weight:bold;"
            "  border:none; border-radius:5px; padding:4px 16px;"
            "}"
            "QPushButton:hover { background:#f39c12; }"
            "QPushButton:pressed { background:#d35400; }"
            "QPushButton:disabled { background:#555; color:#999; }"
        )
        self.btn_refresh = QPushButton("  Refresh")
        self.btn_refresh.setIcon(self.style().standardIcon(QStyle.SP_BrowserReload))
        self.btn_refresh.setIconSize(QSize(20, 20))
        self.btn_refresh.setMinimumHeight(36)
        self.btn_refresh.setCursor(Qt.PointingHandCursor)
        self.btn_refresh.setToolTip("Reincarca imaginile din ultimul folder (F5)")
        self.btn_refresh.setShortcut("F5")
        self.btn_refresh.setStyleSheet(
            "QPushButton {"
            "  background:#00897b; color:white; font-weight:bold;"
            "  border:none; border-radius:5px; padding:4px 16px;"
            "}"
            "QPushButton:hover { background:#00a896; }"
            "QPushButton:pressed { background:#00695c; }"
            "QPushButton:disabled { background:#555; color:#999; }"
        )
        self.btn_color_picker = QPushButton("Color Picker")
        self.btn_color_picker.setMinimumHeight(36)
        self.btn_color_picker.setCursor(Qt.PointingHandCursor)
        self.btn_color_picker.setToolTip(
            "Alege o nuanta din imagine si inlocuieste-o cu alta culoare"
        )
        self.btn_color_picker.setStyleSheet(
            "QPushButton { background:#039be5; color:white; border:1px solid #81d4fa;"
            " border-radius:5px; font-weight:bold; padding:4px 14px; }"
            "QPushButton:hover { background:#03a9f4; border:2px solid #b3e5fc; }"
            "QPushButton:disabled { background:#455a64; color:#9e9e9e; border:1px solid #607d8b; }"
        )
        top.addWidget(folder_lbl)
        top.addWidget(self.folder_label, 1)
        top.addWidget(self.btn_about)
        top.addWidget(self.btn_settings)
        top.addWidget(self.btn_refresh)
        top.addWidget(self.btn_color_picker)
        top.addWidget(self.btn_choose)
        top_w = QWidget()
        top_w.setLayout(top)
        top_w.setStyleSheet("background:#1f1f1f; color:#ddd;")
        root.addWidget(top_w)

        # Main splitter
        splitter = QSplitter(Qt.Horizontal)
        splitter.setStyleSheet("QSplitter::handle { background:#3a3a3a; }")

        # ----- LEFT panel (thumbnails) -----
        left = QWidget()
        left_l = QVBoxLayout(left)
        left_l.setContentsMargins(4, 4, 4, 4)
        left_l.setSpacing(4)
        left_label = QLabel("Imagini")
        left_label.setStyleSheet("color:#aaa; padding:4px;")
        self.rotate_selected_combo = QComboBox()
        self.rotate_selected_combo.addItem("Roteste imaginile selectate...", None)
        self.rotate_selected_combo.addItem("90° spre dreapta", 90)
        self.rotate_selected_combo.addItem("90° spre stanga", -90)
        self.rotate_selected_combo.addItem("180°", 180)
        self.rotate_selected_combo.setEnabled(False)
        self.rotate_selected_combo.setToolTip(
            "Selecteaza una sau mai multe imagini, apoi alege rotirea. "
            "Se modifica fisierele originale dupa confirmare."
        )
        self.rotate_selected_combo.setStyleSheet(
            "QComboBox { background:#3f3f3f; color:#eee; border:1px solid #666; "
            "border-radius:4px; padding:5px 8px; }"
            "QComboBox:hover { border-color:#90caf9; }"
            "QComboBox:disabled { background:#333; color:#777; border-color:#444; }"
            "QComboBox QAbstractItemView { background:#3a3a3a; color:#eee; "
            "selection-background-color:#1565c0; }"
        )
        self.thumbs = ThumbList()
        left_l.addWidget(left_label)
        left_l.addWidget(self.rotate_selected_combo)
        left_l.addWidget(self.thumbs, 1)
        left.setStyleSheet("background:#2b2b2b;")

        # ----- CENTER panel (preview) -----
        center = QWidget()
        center_l = QGridLayout(center)
        center_l.setContentsMargins(0, 0, 0, 0)
        self.preview_scroll = QScrollArea()
        self.preview_scroll.setWidgetResizable(True)
        self.preview_scroll.setAlignment(Qt.AlignCenter)
        self.preview_label = QLabel("Selecteaza un folder si apoi o imagine")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet("color:#777; font-size:14px;")
        self.preview_label.setMouseTracking(True)
        self.preview_scroll.viewport().setMouseTracking(True)
        self.preview_scroll.setWidget(self.preview_label)
        self.preview_scroll.setStyleSheet("background:#3a3a3a; border:none;")
        self.preview_scroll.installEventFilter(self)
        self.preview_scroll.viewport().installEventFilter(self)
        self.preview_label.installEventFilter(self)
        center_l.addWidget(self.preview_scroll, 0, 0)

        self.filter_loader = self._make_preview_loader("Se aplic\u0103 filtrul\u2026")
        self.pdf_loader = self._make_preview_loader(PDF_LOADING_TEXT)
        self.pdf_loader_detail = QLabel()
        self.pdf_loader_detail.setAlignment(Qt.AlignCenter)
        self.pdf_loader_detail.setStyleSheet("background:transparent; color:#ccc;")
        self.pdf_loader_detail.setWordWrap(True)
        self.pdf_loader_detail.setFixedSize(220, 32)
        self.pdf_loader.layout().addWidget(self.pdf_loader_detail)
        for loader in (self.filter_loader, self.pdf_loader):
            center_l.addWidget(loader, 0, 0, Qt.AlignCenter)
            loader.hide()

        # ----- RIGHT panel (filter buttons, scrollable) -----
        right = QWidget()
        right_outer_l = QVBoxLayout(right)
        right_outer_l.setContentsMargins(0, 0, 0, 0)
        right_outer_l.setSpacing(0)

        # Header: "FILTRE" + buton color picker pentru fundal
        title_row = QHBoxLayout()
        title_row.setContentsMargins(12, 6, 8, 6)
        right_title = QLabel("FILTRE")
        right_title.setStyleSheet("color:#ddd; font-weight:bold;")
        self.bg_picker = BgColorPicker()
        self.bg_picker.set_bgr(self.bg_color)
        self.bg_picker.color_selected.connect(self._on_bg_color_change)
        self.text_picker = TextColorPicker()
        self.text_picker.set_bgr(self.text_color)
        self.text_picker.color_selected.connect(self._on_text_color_change)
        self.blur_picker = BlurFilterPicker()
        self.blur_picker.set_filter(self.blur_filter)
        self.blur_picker.filter_selected.connect(self._on_blur_filter_change)
        title_row.addWidget(right_title, 1)
        title_row.addWidget(self.bg_picker)
        title_row.addWidget(self.text_picker)
        title_row.addWidget(self.blur_picker)
        title_w = QWidget()
        title_w.setLayout(title_row)
        title_w.setStyleSheet("background:#1f1f1f;")
        right_outer_l.addWidget(title_w)

        # Scroll area pentru filtre + grupuri
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        right_scroll.setStyleSheet(
            "QScrollArea { background:#2b2b2b; border:none; }"
            "QScrollBar:vertical { background:#2b2b2b; width:10px; }"
            "QScrollBar::handle:vertical { background:#555; border-radius:4px; }"
        )
        right_inner = QWidget()
        right_l = QVBoxLayout(right_inner)
        right_l.setContentsMargins(8, 8, 8, 8)
        right_l.setSpacing(6)

        self.filter_buttons: dict[str, QPushButton] = {}
        last_group: Optional[str] = None
        for fid, spec in FILTERS.items():
            if spec.get("is_photoscape"):
                continue
            grp = spec.get("group", "")
            if grp and grp != last_group:
                if last_group is not None:
                    right_l.addSpacing(8)
                grp_lbl = QLabel(grp.upper())
                grp_lbl.setStyleSheet(
                    "color:#888; font-size:10px; font-weight:bold;"
                    " padding:6px 4px 2px 4px; border-bottom:1px solid #444;"
                )
                right_l.addWidget(grp_lbl)
                last_group = grp
            btn = QPushButton(spec["label"])
            btn.setMinimumHeight(46)
            btn.setToolTip(spec["desc"])
            btn.setCheckable(True)
            btn.setStyleSheet(self._btn_style(False))
            btn.clicked.connect(lambda _checked, fid=fid: self.apply_filter(fid))
            right_l.addWidget(btn)
            self.filter_buttons[fid] = btn

        right_l.addSpacing(12)
        self.btn_original = QPushButton("Vezi original")
        self.btn_original.setMinimumHeight(36)
        self.btn_original.setCheckable(True)
        self.btn_original.setStyleSheet(
            "QPushButton {"
            "  background:#444; color:#ddd;"
            "  border:1px solid #555; border-radius:4px;"
            "}"
            "QPushButton:hover { background:#555; }"
            "QPushButton:checked {"
            "  background:#c62828; color:white;"
            "  border:2px solid #ef5350; font-weight:bold;"
            "}"
        )
        right_l.addWidget(self.btn_original)

        self.btn_more = QPushButton("More")
        self.btn_more.setMinimumHeight(36)
        self.btn_more.setCheckable(True)
        self.btn_more.setToolTip(
            f"Deschide cele {len(self.photoscape_filter_ids)} template-uri suplimentare"
        )
        self.btn_more.setStyleSheet(self._more_btn_style(False))
        right_l.addWidget(self.btn_more)

        right_l.addSpacing(10)
        ocr_lbl = QLabel("RECUNOASTERE")
        ocr_lbl.setStyleSheet(
            "color:#888; font-size:10px; font-weight:bold;"
            " padding:6px 4px 2px 4px; border-bottom:1px solid #444;"
        )
        right_l.addWidget(ocr_lbl)

        self.ocr_buttons: dict[str, QPushButton] = {}
        ocr_specs = [
            ("auto", "OCR Auto", "Alege automat sus/jos dupa pozitia liniei colorate."),
            ("top", "OCR dupa SUS", "Foloseste partea de sus a literelor cand josul este acoperit."),
            ("bottom", "OCR dupa JOS", "Foloseste partea de jos a literelor cand susul este acoperit."),
        ]
        for mode, label, tip in ocr_specs:
            btn = QPushButton(label)
            btn.setMinimumHeight(34)
            btn.setToolTip(tip)
            btn.setStyleSheet(self._ocr_btn_style())
            btn.clicked.connect(lambda _checked=False, mode=mode: self.run_half_ocr(mode))
            right_l.addWidget(btn)
            self.ocr_buttons[mode] = btn

        zoom_row = QHBoxLayout()
        zoom_row.setContentsMargins(0, 0, 0, 0)
        zoom_row.setSpacing(6)
        self.btn_zoom_out = QToolButton()
        self.btn_zoom_out.setIcon(self._make_zoom_icon("-"))
        self.btn_zoom_out.setIconSize(QSize(24, 24))
        self.btn_zoom_out.setToolTip("Micsoareaza preview-ul")
        self.btn_zoom_out.setCursor(Qt.PointingHandCursor)
        self.btn_zoom_out.setMinimumHeight(34)
        self.btn_zoom_out.setStyleSheet(self._zoom_btn_style())
        self.btn_zoom_in = QToolButton()
        self.btn_zoom_in.setIcon(self._make_zoom_icon("+"))
        self.btn_zoom_in.setIconSize(QSize(24, 24))
        self.btn_zoom_in.setToolTip("Mareste preview-ul")
        self.btn_zoom_in.setCursor(Qt.PointingHandCursor)
        self.btn_zoom_in.setMinimumHeight(34)
        self.btn_zoom_in.setStyleSheet(self._zoom_btn_style())
        zoom_row.addWidget(self.btn_zoom_out)
        zoom_row.addWidget(self.btn_zoom_in)
        zoom_w = QWidget()
        zoom_w.setLayout(zoom_row)
        right_l.addWidget(zoom_w)

        right_l.addStretch(1)

        self.right_info = QLabel("")
        self.right_info.setWordWrap(True)
        self.right_info.setStyleSheet("color:#999; font-size:11px; padding:6px;")
        right_l.addWidget(self.right_info)
        right_inner.setStyleSheet("background:#2b2b2b; color:#ddd;")
        right_scroll.setWidget(right_inner)
        right_outer_l.addWidget(right_scroll, 1)
        self.right_scroll = right_scroll
        # Butoanele de aici se apasa cu mouse-ul, nu au nevoie de focus de tastatura.
        # Fara asta, cand _set_busy() le dezactiveaza, Qt muta focus-ul pe urmatorul
        # widget activ (jos, in panou) si QScrollArea deruleaza automat pana la el -
        # de aceea dupa fiecare click lista 'fugea' in jos.
        for b in right_inner.findChildren(QAbstractButton):
            b.setFocusPolicy(Qt.NoFocus)
        right.setFixedWidth(220)

        splitter.addWidget(left)
        splitter.addWidget(center)
        splitter.addWidget(right)
        splitter.setSizes([260, 1020, 220])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        root.addWidget(splitter, 1)

        # ----- BOTTOM bar -----
        bottom = QHBoxLayout()
        bottom.setContentsMargins(8, 6, 8, 6)
        self.status = QLabel("Gata")
        self.status.setStyleSheet("color:#bbb;")
        self.size_info = QLabel("")
        self.size_info.setStyleSheet("color:#888; padding:0 12px;")
        self.progress = QProgressBar()
        self.progress.setFixedWidth(220)
        self.progress.setVisible(False)
        self.btn_save_one = QPushButton("Salveaza imaginea curenta")
        self.btn_save_one.setEnabled(False)
        self.btn_save_one.setMinimumHeight(34)
        self.btn_save_one.setStyleSheet(
            "QPushButton { background:#2e7d32; color:white; padding:0 14px; border:none; border-radius:4px; }"
            "QPushButton:hover:enabled { background:#388e3c; }"
            "QPushButton:disabled { background:#444; color:#888; }"
        )
        self.btn_save_all = QPushButton("Salveaza TOATE imaginile")
        self.btn_save_all.setEnabled(False)
        self.btn_save_all.setMinimumHeight(34)
        self.btn_save_all.setStyleSheet(
            "QPushButton { background:#1565c0; color:white; padding:0 14px; border:none; border-radius:4px; }"
            "QPushButton:hover:enabled { background:#1976d2; }"
            "QPushButton:disabled { background:#444; color:#888; }"
        )
        bottom.addWidget(self.status, 1)
        bottom.addWidget(self.size_info)
        bottom.addWidget(self.progress)
        bottom.addWidget(self.btn_save_one)
        bottom.addWidget(self.btn_save_all)
        bottom_w = QWidget()
        bottom_w.setLayout(bottom)
        bottom_w.setStyleSheet("background:#1f1f1f;")
        root.addWidget(bottom_w)

        self.setStyleSheet("QWidget { background:#2b2b2b; color:#ddd; }")

    @staticmethod
    def _make_preview_loader(message: str) -> QFrame:
        loader = QFrame()
        loader.setObjectName("previewLoader")
        loader.setAttribute(Qt.WA_TransparentForMouseEvents)
        loader.setStyleSheet(
            "QFrame#previewLoader { background:#242424; border:1px solid #5a5a5a; border-radius:6px; }"
        )
        layout = QVBoxLayout(loader)
        layout.setContentsMargins(18, 12, 18, 14)
        layout.setSpacing(8)
        label = QLabel(message)
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet("background:transparent; color:#f5f5f5; font-weight:bold;")
        layout.addWidget(label)
        pulse = QProgressBar()
        pulse.setRange(0, 0)
        pulse.setTextVisible(False)
        pulse.setAccessibleName(message)
        pulse.setFixedSize(144, 8)
        pulse.setStyleSheet(
            "QProgressBar { background:#424242; border:0; border-radius:4px; }"
            "QProgressBar::chunk { background:#ed8229; border-radius:4px; width:32px; }"
        )
        layout.addWidget(pulse, 0, Qt.AlignHCenter)
        return loader

    @staticmethod
    def _btn_style(active: bool) -> str:
        if active:
            return (
                "QPushButton { background:#1565c0; color:white; border:2px solid #64b5f6;"
                " border-radius:4px; font-weight:bold; }"
            )
        return (
            "QPushButton { background:#3a3a3a; color:#ddd; border:1px solid #555;"
            " border-radius:4px; }"
            "QPushButton:hover { background:#4a4a4a; }"
        )

    @staticmethod
    def _more_btn_style(active: bool) -> str:
        if active:
            return (
                "QPushButton { background:#7b1fa2; color:white; border:2px solid #ce93d8;"
                " border-radius:4px; font-weight:bold; }"
                "QPushButton:hover { background:#8e24aa; }"
            )
        return (
            "QPushButton { background:#5e35b1; color:white; border:1px solid #7e57c2;"
            " border-radius:4px; font-weight:bold; }"
            "QPushButton:hover { background:#673ab7; }"
            "QPushButton:disabled { background:#444; color:#888; border:1px solid #555; }"
        )

    @staticmethod
    def _model_btn_style(active: bool) -> str:
        if active:
            return (
                "QPushButton { background:#1565c0; color:white; border:2px solid #90caf9;"
                " border-radius:4px; font-weight:bold; padding:6px; }"
            )
        return (
            "QPushButton { background:#333; color:#ddd; border:1px solid #555;"
            " border-radius:4px; padding:6px; }"
            "QPushButton:hover { background:#454545; border-color:#777; }"
        )

    @staticmethod
    def _ocr_btn_style() -> str:
        return (
            "QPushButton { background:#00695c; color:white; border:1px solid #26a69a;"
            " border-radius:4px; font-weight:bold; }"
            "QPushButton:hover { background:#00897b; }"
            "QPushButton:disabled { background:#444; color:#888; border:1px solid #555; }"
        )

    @staticmethod
    def _zoom_btn_style() -> str:
        return (
            "QToolButton { background:#3f3f3f; color:white; border:1px solid #666;"
            " border-radius:4px; padding:4px; }"
            "QToolButton:hover { background:#505050; border-color:#888; }"
            "QToolButton:pressed { background:#2f2f2f; }"
            "QToolButton:disabled { background:#333; border-color:#444; }"
        )

    @staticmethod
    def _make_zoom_icon(sign: str) -> QIcon:
        pix = QPixmap(28, 28)
        pix.fill(Qt.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor("#f5f5f5"), 2)
        painter.setPen(pen)
        painter.drawEllipse(5, 5, 13, 13)
        painter.drawLine(16, 16, 23, 23)
        painter.drawLine(9, 12, 15, 12)
        if sign == "+":
            painter.drawLine(12, 9, 12, 15)
        painter.end()
        return QIcon(pix)

    def _wire(self):
        self.btn_choose.clicked.connect(self.choose_folder)
        self.btn_refresh.clicked.connect(self.refresh_folder)
        self.btn_settings.clicked.connect(self.show_settings)
        self.btn_about.clicked.connect(self.show_about)
        self.thumbs.currentItemChanged.connect(self._on_thumb_change)
        self.thumbs.itemSelectionChanged.connect(self._update_rotate_selected_control)
        self.thumbs.itemsDeleted.connect(self._on_thumbs_deleted)
        self.thumbs.orderChanged.connect(self._on_thumbs_order_changed)
        self.thumbs.thumbnailZoomRequested.connect(self._change_thumbnail_zoom)
        self.rotate_selected_combo.activated.connect(self.rotate_selected_images)
        self.btn_color_picker.clicked.connect(self.show_color_picker)
        self.btn_original.clicked.connect(self.show_original)
        self.btn_more.clicked.connect(self.show_more_filters)
        self.btn_zoom_in.clicked.connect(lambda: self._change_zoom(1.25))
        self.btn_zoom_out.clicked.connect(lambda: self._change_zoom(0.8))
        self.btn_save_one.clicked.connect(self.save_current)
        self.btn_save_all.clicked.connect(self.save_all)

    def _zoom_from_wheel(self, event) -> bool:
        if self.preview_source_img is None or not (event.modifiers() & Qt.ControlModifier):
            return False
        delta = event.angleDelta().y()
        if delta > 0:
            self._change_zoom(1.15)
        elif delta < 0:
            self._change_zoom(1 / 1.15)
        event.accept()
        return True

    def eventFilter(self, watched, event):
        # Cat timp panoul Color Picker este deschis, istoricul lui are
        # prioritate indiferent daca focusul este pe imagine, pe lista de
        # nuante sau pe unul dintre butoanele din panou.
        dialog_open = (
            self.color_picker_dialog is not None
            and self.color_picker_dialog.isVisible()
        )
        if (
            dialog_open
            and event.type() == QEvent.KeyPress
            and event.modifiers() & Qt.ControlModifier
        ):
            if event.key() == Qt.Key_Z:
                self._undo_color_picker_change()
                return True
            if event.key() == Qt.Key_Y:
                self._redo_color_picker_change()
                return True

        preview_targets = (
            self.preview_scroll,
            self.preview_scroll.viewport(),
            self.preview_label,
        )
        if watched in preview_targets:
            if self.color_pick_mode is not None:
                if event.type() == QEvent.MouseMove:
                    self._show_color_magnifier(watched, event)
                elif event.type() == QEvent.Leave:
                    self._hide_color_magnifier()
                elif (
                    event.type() == QEvent.MouseButtonPress
                    and event.button() == Qt.LeftButton
                ):
                    picked = self._color_from_preview_event(watched, event)
                    if picked is not None:
                        self._pick_color_from_preview(picked)
                    return True
            if event.type() == QEvent.Wheel and self._zoom_from_wheel(event):
                return True
        return super().eventFilter(watched, event)

    def wheelEvent(self, event):
        over_preview = self.preview_scroll.underMouse() or self.preview_scroll.viewport().underMouse()
        if over_preview and self._zoom_from_wheel(event):
            return
        super().wheelEvent(event)

    # ---------- Color Picker (pipeta pentru nuantele duble) ----------
    def show_color_picker(self):
        if self.preview_source_img is None:
            self.status.setText("Selecteaza intai o imagine pentru Color Picker")
            return
        if self.color_picker_dialog is None:
            dialog = ColorPickerDialog(self)
            dialog.pick_requested.connect(self._begin_color_pick)
            dialog.target_selected.connect(self._set_color_pick_target)
            dialog.tolerance_changed.connect(self._set_color_pick_tolerance)
            dialog.reset_requested.connect(self._reset_color_picker_changes)
            dialog.undo_requested.connect(self._undo_color_picker_change)
            dialog.redo_requested.connect(self._redo_color_picker_change)
            dialog.apply_requested.connect(self._commit_color_pick_correction)
            dialog.rejected.connect(self._discard_color_pick_changes)
            self.color_picker_dialog = dialog

        dialog = self.color_picker_dialog
        # La fiecare deschidere pornim de la ultima corectie confirmata.
        # Astfel, "Inchide" devine un Cancel autentic pentru modificarile noi.
        if not dialog.isVisible():
            self.color_pick_source_bgr = None
            self.color_pick_target_bgr = None
            self.color_pick_tolerance = 18
            self.color_pick_changes = list(self.color_replace_changes)
            self.color_picker_undo_stack.clear()
            self.color_picker_redo_stack.clear()
        dialog.set_colors(self.color_pick_source_bgr, self.color_pick_target_bgr)
        dialog.set_changes(self.color_pick_changes)
        dialog.set_tolerance(self.color_pick_tolerance)
        dialog.set_pick_mode(self.color_pick_mode)
        if not dialog.isVisible():
            origin = self.mapToGlobal(QPoint(max(12, self.width() - dialog.width() - 20), 55))
            dialog.move(origin)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _begin_color_pick(self, mode: str):
        if self.preview_source_img is None:
            self.status.setText("Nu exista o imagine din care sa alegi culoarea")
            return
        if mode == "target" and self.color_pick_source_bgr is None:
            self.status.setText("Alege mai intai nuanta care trebuie eliminata")
            return
        self.color_pick_mode = mode
        self.preview_label.setCursor(Qt.CrossCursor)
        self.preview_scroll.viewport().setCursor(Qt.CrossCursor)
        if self.color_picker_dialog is not None:
            self.color_picker_dialog.set_pick_mode(mode)
        label = "nuanta de eliminat" if mode == "source" else "culoarea de acoperire"
        self.status.setText(f"Color Picker: alege {label} direct din imagine")

    def _cancel_color_pick(self):
        self.color_pick_mode = None
        self.preview_label.unsetCursor()
        self.preview_scroll.viewport().unsetCursor()
        self._hide_color_magnifier()
        if self.color_picker_dialog is not None:
            self.color_picker_dialog.set_pick_mode(None)

    def _preview_point_to_source(self, watched, event):
        """Converteste pozitia mouse-ului din preview in pixelul imaginii sursa."""
        if self.preview_source_img is None:
            return None
        pixmap = self.preview_label.pixmap()
        if pixmap is None or pixmap.isNull():
            return None
        global_pos = watched.mapToGlobal(event.pos())
        local = self.preview_label.mapFromGlobal(global_pos)
        left = (self.preview_label.width() - pixmap.width()) // 2
        top = (self.preview_label.height() - pixmap.height()) // 2
        x = local.x() - left
        y = local.y() - top
        if not (0 <= x < pixmap.width() and 0 <= y < pixmap.height()):
            return None
        height, width = self.preview_source_img.shape[:2]
        source_x = min(width - 1, max(0, int(x * width / pixmap.width())))
        source_y = min(height - 1, max(0, int(y * height / pixmap.height())))
        return source_x, source_y, global_pos

    def _color_from_preview_event(self, watched, event) -> Optional[tuple]:
        mapped = self._preview_point_to_source(watched, event)
        if mapped is None or self.preview_source_img is None:
            return None
        x, y, _ = mapped
        pixel = self.preview_source_img[y, x]
        if self.preview_source_img.ndim == 2:
            value = int(pixel)
            return value, value, value
        return int(pixel[0]), int(pixel[1]), int(pixel[2])

    def _ensure_color_magnifier(self):
        if self.color_magnifier is not None:
            return self.color_magnifier
        magnifier = QLabel(self.preview_scroll.viewport())
        magnifier.setFixedSize(96, 96)
        magnifier.setAttribute(Qt.WA_TransparentForMouseEvents)
        magnifier.setStyleSheet("background:transparent;")
        self.color_magnifier = magnifier
        return magnifier

    def _show_color_magnifier(self, watched, event):
        mapped = self._preview_point_to_source(watched, event)
        if mapped is None or self.preview_source_img is None:
            self._hide_color_magnifier()
            if self.color_picker_dialog is not None:
                self.color_picker_dialog.set_hover_color(None)
            return
        x, y, global_pos = mapped
        img = self.preview_source_img
        display = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img[:, :, :3]
        pad = 8
        padded = cv2.copyMakeBorder(display, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        sample = padded[y:y + 2 * pad + 1, x:x + 2 * pad + 1]
        enlarged = cv2.resize(sample, (88, 88), interpolation=cv2.INTER_NEAREST)
        image_pixmap = cv_to_qpixmap(enlarged)
        canvas = QPixmap(96, 96)
        canvas.fill(Qt.transparent)
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.Antialiasing)
        circle = QPainterPath()
        circle.addEllipse(3, 3, 90, 90)
        painter.setClipPath(circle)
        painter.drawPixmap(4, 4, image_pixmap)
        painter.setClipping(False)
        painter.setPen(QPen(QColor("#f5f5f5"), 2))
        painter.drawEllipse(3, 3, 90, 90)
        painter.setPen(QPen(QColor("#263238"), 1))
        painter.drawRect(43, 43, 10, 10)
        painter.end()

        magnifier = self._ensure_color_magnifier()
        magnifier.setPixmap(canvas)
        viewport = self.preview_scroll.viewport()
        viewport_pos = viewport.mapFromGlobal(global_pos)
        mx = max(0, min(viewport.width() - magnifier.width(), viewport_pos.x() + 18))
        my = max(0, min(viewport.height() - magnifier.height(), viewport_pos.y() + 18))
        magnifier.move(mx, my)
        magnifier.show()
        magnifier.raise_()
        if self.color_picker_dialog is not None:
            self.color_picker_dialog.set_hover_color(self._color_from_preview_event(watched, event))

    def _hide_color_magnifier(self):
        if self.color_magnifier is not None:
            self.color_magnifier.hide()

    def _pick_color_from_preview(self, bgr: tuple):
        if self.color_pick_mode == "source":
            self.color_pick_source_bgr = bgr
            # O noua sursa necesita o alegere explicita a noii culori tinta.
            self.color_pick_target_bgr = None
            self.status.setText(f"Nuanta aleasa: BGR {bgr}. Acum alege culoarea de acoperire.")
        elif self.color_pick_mode == "target":
            self._add_pending_color_pick_change(bgr)
        self._cancel_color_pick()
        if self.color_picker_dialog is not None:
            self.color_picker_dialog.set_colors(self.color_pick_source_bgr, self.color_pick_target_bgr)

    def _set_color_pick_target(self, bgr: tuple):
        if self.color_pick_source_bgr is None:
            self.status.setText("Alege mai intai nuanta de eliminat din imagine")
            return
        self._add_pending_color_pick_change(bgr)

    def _set_color_pick_tolerance(self, tolerance: int):
        self.color_pick_tolerance = max(0, min(80, int(tolerance)))
        if self.color_pick_source_bgr is not None:
            self.status.setText(
                f"Toleranta pentru nuanta curenta: {self.color_pick_tolerance}. "
                "Alege culoarea de acoperire."
            )

    @staticmethod
    def _copy_color_picker_changes(
        changes: list[tuple[tuple, tuple, int]],
    ) -> list[tuple[tuple, tuple, int]]:
        """Face o copie independenta a unei stari din istoricul Color Picker."""
        return [(tuple(source), tuple(target), int(tolerance)) for source, target, tolerance in changes]

    def _update_color_picker_dialog(self):
        if self.color_picker_dialog is not None:
            self.color_picker_dialog.set_colors(
                self.color_pick_source_bgr, self.color_pick_target_bgr
            )
            self.color_picker_dialog.set_changes(self.color_pick_changes)
            self.color_picker_dialog.set_tolerance(self.color_pick_tolerance)

    def _remember_color_picker_state(self):
        self.color_picker_undo_stack.append(
            self._copy_color_picker_changes(self.color_pick_changes)
        )
        # Fiecare stare este foarte mica (doar cateva numere). Pastram tot
        # istoricul sesiunii, astfel incat si cateva sute de nuante pot fi
        # anulate una cate una fara sa dispara primele actiuni.
        self.color_picker_redo_stack.clear()

    def _add_pending_color_pick_change(self, target_bgr: tuple):
        """Adauga o regula provizorie si o afiseaza imediat in preview."""
        if self.color_pick_source_bgr is None:
            self.status.setText("Alege mai intai nuanta de eliminat din imagine")
            return

        source_bgr = tuple(int(value) for value in self.color_pick_source_bgr)
        target_bgr = tuple(int(value) for value in target_bgr)
        tolerance = int(self.color_pick_tolerance)
        self._remember_color_picker_state()

        # Pentru aceeasi nuanta sursa, ultima alegere a utilizatorului este
        # cea corecta. Evitam astfel doua reguli contradictorii.
        self.color_pick_changes = [
            change for change in self.color_pick_changes if change[0] != source_bgr
        ]
        self.color_pick_changes.append((source_bgr, target_bgr, tolerance))
        self.color_pick_source_bgr = None
        self.color_pick_target_bgr = None
        self._cancel_color_pick()
        self._refresh_color_pick_preview()
        self._update_color_picker_dialog()
        self.status.setText(
            f"Color Picker: nuanta {len(self.color_pick_changes)} a fost pregatita. "
            "Poti alege urmatoarea nuanta sau apasa 'Aplica'."
        )

    def _undo_color_picker_change(self):
        if not self.color_picker_undo_stack:
            self.status.setText("Color Picker: nu mai exista o schimbare de anulat")
            return
        self.color_picker_redo_stack.append(
            self._copy_color_picker_changes(self.color_pick_changes)
        )
        self.color_pick_changes = self.color_picker_undo_stack.pop()
        self.color_pick_source_bgr = None
        self.color_pick_target_bgr = None
        self._cancel_color_pick()
        self._refresh_color_pick_preview()
        self._update_color_picker_dialog()
        self.status.setText(
            f"Color Picker: ultima schimbare a fost anulata. "
            f"Au ramas {len(self.color_pick_changes)} nuante pregatite."
        )

    def _redo_color_picker_change(self):
        if not self.color_picker_redo_stack:
            self.status.setText("Color Picker: nu mai exista o schimbare de refacut")
            return
        self.color_picker_undo_stack.append(
            self._copy_color_picker_changes(self.color_pick_changes)
        )
        self.color_pick_changes = self.color_picker_redo_stack.pop()
        self.color_pick_source_bgr = None
        self.color_pick_target_bgr = None
        self._cancel_color_pick()
        self._refresh_color_pick_preview()
        self._update_color_picker_dialog()
        self.status.setText(
            f"Color Picker: schimbarea a fost refacuta. "
            f"Sunt {len(self.color_pick_changes)} nuante pregatite."
        )

    def _reset_color_picker_changes(self):
        """Sterge atat regulile provizorii, cat si cele deja confirmate."""
        self.color_pick_changes = []
        self.color_replace_changes = []
        self.color_pick_source_bgr = None
        self.color_pick_target_bgr = None
        self.color_pick_tolerance = 18
        self.color_picker_undo_stack.clear()
        self.color_picker_redo_stack.clear()
        self._cancel_color_pick()
        self._refresh_committed_color_pick_preview()
        self._update_color_picker_dialog()
        self._load_thumbnails(self.thumbs.files())
        self.status.setText("Color Picker: toate nuantele au fost resetate")

    def _commit_color_pick_correction(self):
        self.color_replace_changes = self._copy_color_picker_changes(self.color_pick_changes)
        self._cancel_color_pick()
        self._refresh_committed_color_pick_preview()
        if not self.color_replace_changes:
            self.status.setText("Color Picker: nuantele au fost eliminate")
            self._load_thumbnails(self.thumbs.files())
        else:
            self._apply_color_picker_to_all_previews()

    def _discard_color_pick_changes(self):
        """Inchiderea ferestrei fara Aplicare anuleaza strict modificarile noi."""
        self._cancel_color_pick()
        self.color_pick_source_bgr = None
        self.color_pick_target_bgr = None
        self.color_pick_tolerance = 18
        self.color_pick_changes = self._copy_color_picker_changes(self.color_replace_changes)
        self.color_picker_undo_stack.clear()
        self.color_picker_redo_stack.clear()
        self._refresh_committed_color_pick_preview()
        self.status.setText("Modificarile neconfirmate din Color Picker au fost anulate")

    def _apply_color_picker_to_all_previews(self):
        """Actualizeaza vizibil fiecare pagina din lista, cu progres in bara de jos."""
        files = self.thumbs.files()
        if not files or not self.color_replace_changes:
            return
        old_timer = getattr(self, "_thumb_timer", None)
        if old_timer is not None:
            old_timer.stop()

        # Daca se vede originalul, aplicam corectia pe original. Altfel folosim
        # filtrul activ, exact ca preview-ul si ca salvarile ulterioare.
        filter_id = self.current_filter_id if not self.view_original else None
        worker = ColorPickerApplyWorker(
            files=files,
            filter_id=filter_id,
            bg_color=self.bg_color,
            text_color=self.text_color,
            blur_filter=self.blur_filter,
            color_picker_changes=self.color_replace_changes,
            thumbnail_size=self.thumbs.thumbnail_size,
        )
        worker.signals.thumbnail_ready.connect(self._on_color_picker_thumbnail_ready)
        worker.signals.progress.connect(self._on_color_picker_apply_progress)
        worker.signals.done.connect(self._on_color_picker_apply_done)
        worker.signals.error.connect(self._on_color_picker_apply_error)
        self._color_picker_apply_worker = worker
        self._set_busy(True)
        self.progress.setVisible(True)
        self.progress.setMaximum(len(files))
        self.progress.setValue(0)
        self.status.setText(f"Color Picker: aplic corectia la toate cele {len(files)} imagini...")
        self.thread_pool.start(worker)

    def _on_color_picker_thumbnail_ready(self, thumbnail: np.ndarray, path_text: str):
        item = self.thumbs.item_for_path(Path(path_text))
        if item is not None:
            item.setIcon(QIcon(cv_to_qpixmap(thumbnail)))

    def _on_color_picker_apply_progress(self, index: int, total: int, name: str):
        self.progress.setMaximum(total)
        self.progress.setValue(index)
        self.status.setText(f"Color Picker: [{index}/{total}] {name}")

    def _on_color_picker_apply_done(self, total: int):
        self._color_picker_apply_worker = None
        self._set_busy(False)
        self.progress.setVisible(False)
        self.status.setText(
            f"Color Picker gata: corectia este vizibila pe toate cele {total} imagini."
        )

    def _on_color_picker_apply_error(self, tb: str):
        self._color_picker_apply_worker = None
        self._set_busy(False)
        self.progress.setVisible(False)
        self.status.setText("Eroare la aplicarea Color Picker pe toate imaginile")
        QMessageBox.critical(self, "Color Picker", tb)

    def _apply_color_pick_correction(self, img: np.ndarray) -> np.ndarray:
        return replace_similar_colors(img, self.color_replace_changes)

    def _apply_pending_color_pick_correction(self, img: np.ndarray) -> np.ndarray:
        return replace_similar_colors(img, self.color_pick_changes)

    def _refresh_color_pick_preview(self):
        if self.current_processed is not None and not self.view_original:
            self._show_image(self._apply_bg_color(self.current_processed, use_pending_color_pick=True))
        elif self.current_original is not None:
            self._show_image(self._apply_pending_color_pick_correction(self.current_original))

    def _refresh_committed_color_pick_preview(self):
        if self.current_processed is not None and not self.view_original:
            self._show_image(self._apply_bg_color(self.current_processed))
        elif self.current_original is not None:
            self._show_image(self._apply_color_pick_correction(self.current_original))

    # ---------- Folder / fisiere ----------
    def show_about(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("About")
        layout = QVBoxLayout(dialog)
        icon = QLabel()
        icon.setPixmap(self.windowIcon().pixmap(48, 48))
        layout.addWidget(icon, 0, Qt.AlignHCenter)
        title = QLabel("Bebe Text Filter")
        title.setStyleSheet("font-weight:bold; font-size:16px;")
        layout.addWidget(title, 0, Qt.AlignHCenter)
        credit = QLabel("Free Source - Program f\u0103cut de Fantanaru Neculai Ioan")
        layout.addWidget(credit, 0, Qt.AlignHCenter)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok)
        buttons.accepted.connect(dialog.accept)
        layout.addWidget(buttons)
        dialog.exec_()

    def show_settings(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Set\u0103ri")
        dialog.setMinimumWidth(580)
        layout = QGridLayout(dialog)
        layout.setColumnStretch(1, 1)

        source = QLineEdit(str(self.current_folder or self.cfg.get("last_folder") or ""))
        output = QLineEdit()
        custom_output = self.cfg.get("custom_output_folder", "")
        use_default = QCheckBox("Salveaz\u0103 automat \u00een subfolderul Output")
        use_default.setChecked(self.cfg.get("use_default_output", True))

        def display_output():
            automatic = use_default.isChecked()
            path = str(Path(source.text()) / "Output") if automatic else custom_output
            output.setText(path)
            output.setToolTip(path)
            choose_output.setEnabled(not automatic)

        def pick_source():
            folder = QFileDialog.getExistingDirectory(dialog, "Folder surs\u0103", source.text())
            if folder:
                source.setText(folder)
                source.setToolTip(folder)
                display_output()

        def pick_output():
            nonlocal custom_output
            start = custom_output or source.text()
            folder = QFileDialog.getExistingDirectory(dialog, "Folder de salvare", start)
            if folder:
                custom_output = folder
                display_output()

        def save_settings():
            source_path = Path(source.text())
            if not source.text() or not source_path.is_dir():
                QMessageBox.warning(dialog, "Set\u0103ri", "Alege un folder surs\u0103 valid.")
                return
            automatic = use_default.isChecked()
            output_path = Path(output.text())
            if not automatic and (not custom_output or not output_path.is_dir()):
                QMessageBox.warning(dialog, "Set\u0103ri", "Alege un folder de salvare valid.")
                return
            if source_path.resolve() == output_path.resolve():
                QMessageBox.warning(dialog, "Set\u0103ri", "Alege un folder de salvare diferit de folderul surs\u0103.")
                return
            if source_path != self.current_folder and not self.set_folder(source_path):
                return
            self.cfg["use_default_output"] = automatic
            self.cfg["custom_output_folder"] = custom_output
            save_config(self.cfg)
            dialog.accept()

        choose_source = QPushButton("Alege...")
        choose_output = QPushButton("Alege...")
        for field in (source, output):
            field.setReadOnly(True)
        source.setToolTip(source.text())
        choose_source.clicked.connect(pick_source)
        choose_output.clicked.connect(pick_output)
        use_default.toggled.connect(display_output)
        layout.addWidget(QLabel("Folder surs\u0103"), 0, 0)
        layout.addWidget(source, 0, 1)
        layout.addWidget(choose_source, 0, 2)
        layout.addWidget(use_default, 1, 0, 1, 3)
        layout.addWidget(QLabel("Folder de salvare"), 2, 0)
        layout.addWidget(output, 2, 1)
        layout.addWidget(choose_output, 2, 2)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("Salveaz\u0103")
        buttons.button(QDialogButtonBox.Cancel).setText("Anuleaz\u0103")
        buttons.accepted.connect(save_settings)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons, 3, 0, 1, 3)
        display_output()
        dialog.exec_()

    def _output_folder_for_save(self) -> Optional[Path]:
        if self.current_folder is None:
            return None
        if self.cfg.get("use_default_output", True):
            folder = self.current_folder / "Output"
        else:
            custom_output = self.cfg.get("custom_output_folder")
            if not custom_output:
                QMessageBox.warning(self, "Folder de salvare", "Alege folderul de salvare din Set\u0103ri.")
                return None
            folder = Path(custom_output)
        try:
            if folder.resolve() == self.current_folder.resolve():
                QMessageBox.warning(self, "Folder de salvare", "Alege un folder diferit de folderul surs\u0103.")
                return None
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            QMessageBox.warning(self, "Folder de salvare", f"Nu pot accesa folderul:\n{folder}\n\n{error}")
            return None
        return folder

    def choose_folder(self):
        start = str(self.current_folder) if self.current_folder else str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Alege folderul cu imagini", start)
        if folder:
            self.set_folder(Path(folder))

    def refresh_folder(self):
        """Reincarca folderul curent sau ultimul folder memorat."""
        folder = self.current_folder
        if folder is None:
            saved = self.cfg.get("last_folder")
            folder = Path(saved) if saved else None
        if folder is None or not folder.is_dir():
            self.status.setText("Nu exista un folder anterior valid pentru Refresh")
            return

        selected_path = None
        current_item = self.thumbs.currentItem()
        if current_item is not None:
            selected_path = Path(current_item.data(Qt.UserRole))

        if not self.set_folder(folder):
            return
        if selected_path is not None:
            restored = self.thumbs.item_for_path(selected_path)
            if restored is not None:
                self.thumbs.setCurrentItem(restored)
        self.status.setText(f"Refresh: {self.thumbs.count()} imagini in folder")

    def set_folder(self, folder: Path) -> bool:
        try:
            files = sorted(
                (f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in EXTENSIONS),
                key=lambda p: p.name.lower(),
            )
        except OSError as error:
            QMessageBox.warning(self, "Folder surs\u0103", f"Nu pot citi folderul:\n{folder}\n\n{error}")
            return False

        self.current_folder = folder
        self.folder_label.setText(str(folder))
        self.folder_label.setToolTip(str(folder))
        self.cfg["last_folder"] = str(folder)
        save_config(self.cfg)

        self._clear_preview_after_empty_list()
        if files:
            self.preview_label.setText("Selecteaza o imagine")
        self.thumbs.populate(files)
        self.status.setText(f"{len(files)} imagini in folder")
        self.btn_save_all.setEnabled(
            len(files) > 0 and (self.current_filter_id is not None or self.current_ocr_mode is not None)
        )

        # Lazy-load thumbnails (in batch mic, fara sa blocheze UI-ul)
        self._load_thumbnails(files)
        return True

    def _load_thumbnails(self, files: list[Path]):
        from PyQt5.QtCore import QTimer
        old_timer = getattr(self, "_thumb_timer", None)
        if old_timer is not None:
            old_timer.stop()
        self._thumb_queue = list(enumerate(files))
        self._thumb_timer = QTimer(self)
        self._thumb_timer.timeout.connect(self._load_next_thumb)
        self._thumb_timer.start(8)

    def _load_next_thumb(self):
        if not self._thumb_queue:
            self._thumb_timer.stop()
            return
        _, f = self._thumb_queue.pop(0)
        try:
            img = imread_unicode(f)
            if img is not None:
                pix = make_thumb_pixmap(img, self.thumbs.thumbnail_size)
                from PyQt5.QtGui import QIcon
                item = self.thumbs.item_for_path(f)
                if item is not None:
                    item.setIcon(QIcon(pix))
        except Exception:
            pass

    def _on_thumb_change(self, current, previous):
        if current is None:
            return
        path = Path(current.data(Qt.UserRole))
        self.load_image(path)

    def _update_save_all_button(self):
        self.btn_save_all.setEnabled(
            bool(self.thumbs.files())
            and (self.current_filter_id is not None or self.current_ocr_mode is not None)
        )

    def _selected_thumb_paths(self) -> list[Path]:
        return [
            Path(item.data(Qt.UserRole))
            for item in self.thumbs.selectedItems()
            if item.data(Qt.UserRole)
        ]

    def _update_rotate_selected_control(self):
        selected_count = len(self.thumbs.selectedItems())
        self.rotate_selected_combo.setEnabled(not self._is_busy and selected_count > 0)
        if selected_count:
            self.rotate_selected_combo.setToolTip(
                f"Roteste cele {selected_count} imagini selectate. "
                "Fisierele originale se modifica dupa confirmare."
            )
        else:
            self.rotate_selected_combo.setToolTip(
                "Selecteaza una sau mai multe imagini pentru rotire."
            )

    def rotate_selected_images(self, _index: int):
        degrees = self.rotate_selected_combo.currentData()
        self.rotate_selected_combo.setCurrentIndex(0)
        if degrees is None:
            return

        paths = self._selected_thumb_paths()
        if not paths:
            self._update_rotate_selected_control()
            return

        direction = {90: "90° spre dreapta", -90: "90° spre stanga", 180: "180°"}[degrees]
        noun = "imagine" if len(paths) == 1 else "imagini"
        message = (
            f"Vor fi rotite {len(paths)} {noun}: {direction}.\n\n"
            "Actiunea modifica fisierele originale. Pentru siguranta, fiecare "
            "imagine este scrisa mai intai temporar si abia apoi inlocuieste "
            "fisierul initial.\n\nContinui?"
        )
        if QMessageBox.question(self, "Confirma rotirea", message) != QMessageBox.Yes:
            return

        self.status.setText(f"Rotez {len(paths)} {noun}: {direction}...")
        self._set_busy(True)
        self.progress.setVisible(True)
        self.progress.setMaximum(len(paths))
        self.progress.setValue(0)
        worker = RotateWorker(paths, int(degrees))
        worker.signals.progress.connect(self._on_batch_progress)
        worker.signals.done.connect(self._on_rotate_done)
        worker.signals.error.connect(self._on_rotate_error)
        self.thread_pool.start(worker)

    def _on_rotate_done(self, paths: list):
        rotated = {Path(path) for path in paths}
        for path in rotated:
            image = imread_unicode(path)
            item = self.thumbs.item_for_path(path)
            if image is not None and item is not None:
                item.setIcon(QIcon(make_thumb_pixmap(image, THUMB_SIZE)))

        self.progress.setVisible(False)
        self._set_busy(False)
        if self.current_file in rotated:
            # Reincarca originalul, iar filtrul activ se reaplica automat.
            self.load_image(self.current_file)
        else:
            self.status.setText(f"Gata! Rotite: {len(rotated)} imagini")
        self._update_rotate_selected_control()

    def _on_rotate_error(self, tb: str):
        self._set_busy(False)
        self.progress.setVisible(False)
        self._update_rotate_selected_control()
        self.status.setText("Eroare la rotirea imaginilor")
        QMessageBox.critical(self, "Rotire incompleta", tb)

    def _clear_preview_after_empty_list(self):
        self.current_file = None
        self.current_original = None
        self.current_processed = None
        self.preview_source_img = None
        self.preview_zoom = 1.0
        self.preview_label.clear()
        self.preview_label.setMinimumSize(0, 0)
        self.preview_label.setText("Nu mai sunt imagini in lista")
        self.size_info.setText("")
        self.btn_save_one.setEnabled(False)

    def _on_thumbs_deleted(self, paths: list[Path]):
        deleted = set(paths)
        count = len(paths)
        if self.thumbs.count() == 0:
            self._clear_preview_after_empty_list()
            self._update_save_all_button()
            self.status.setText(f"Sterse din lista: {count} imagini")
            return

        if self.current_file is None or self.current_file in deleted:
            next_item = self.thumbs.currentItem() or self.thumbs.item(0)
            if next_item is not None:
                self.thumbs.clearSelection()
                next_item.setSelected(True)
                self.thumbs.setCurrentItem(next_item)
                self.load_image(Path(next_item.data(Qt.UserRole)))

        self._update_save_all_button()
        self.status.setText(f"Sterse din lista: {count} imagini")

    def _on_thumbs_order_changed(self):
        self._update_save_all_button()
        self.status.setText("Ordinea imaginilor a fost schimbata")

    def load_image(self, path: Path):
        img = imread_unicode(path)
        if img is None:
            self.status.setText(f"Nu pot citi: {path.name}")
            return
        self.current_file = path
        self.current_original = img
        self.current_processed = None
        # Modul de vizualizare ramane "lipit" cand schimbam imaginea:
        #  - "Vezi original" activ -> aratam originalul si pe imaginea noua;
        #  - altfel, daca exista un filtru activ, il re-aplicam.
        if self.view_original:
            suffix = " (filtru pastrat)" if self.current_filter_id else ""
            self._show_image(
                self._apply_color_pick_correction(img),
                label=f"Original - {path.name}{suffix}",
            )
            self.btn_save_one.setEnabled(False)
        elif self.current_filter_id is not None:
            self.apply_filter(self.current_filter_id)
        else:
            self._show_image(self._apply_color_pick_correction(img), label=f"Original - {path.name}")
            self.btn_save_one.setEnabled(False)

    def show_original(self):
        """Trece in modul "vezi original" si ramane acolo si pentru imaginile
        urmatoare. Filtrul activ nu se sterge — click pe butonul unui filtru
        iese din mod si reaplica filtrul."""
        if self.current_original is None:
            self.btn_original.setChecked(False)
            return
        self.view_original = True
        # Ramane evidentiat doar "Vezi original"; butonul filtrului se stinge.
        self._set_active_filter_button(self.current_filter_id)
        name = self.current_file.name if self.current_file else ""
        suffix = " (filtru pastrat)" if self.current_filter_id else ""
        self._show_image(
            self._apply_color_pick_correction(self.current_original),
            label=f"Original - {name}{suffix}",
        )
        self.btn_save_one.setEnabled(self.current_processed is not None)

    def show_more_filters(self):
        """Popup cu OCR + template-urile externe: Model 1, Model 2, Linie 1, ..."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Template-uri suplimentare")
        dialog.resize(760, 540)
        dialog.setStyleSheet(
            "QDialog { background:#252525; color:#ddd; }"
            "QLabel { color:#ddd; }"
            "QScrollArea { background:#252525; border:1px solid #444; }"
            "QScrollBar:vertical { background:#2b2b2b; width:10px; }"
            "QScrollBar::handle:vertical { background:#555; border-radius:4px; }"
        )

        outer = QVBoxLayout(dialog)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        title = QLabel(
            "OCR + Template-uri suplimentare - apasa un buton pentru preview/recunoastere"
        )
        title.setStyleSheet("font-weight:bold; font-size:13px;")
        outer.addWidget(title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        grid_widget = QWidget()
        grid = QGridLayout(grid_widget)
        grid.setContentsMargins(8, 8, 8, 8)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)

        columns = 4
        template_row_offset = 0
        if self.photoscape_filter_ids:
            model_title = QLabel(f"Template-uri externe ({len(self.photoscape_filter_ids)})")
            model_title.setStyleSheet("color:#ce93d8; font-weight:bold; padding:4px;")
            grid.addWidget(model_title, template_row_offset, 0, 1, columns)
            template_row_offset += 1

        for idx, fid in enumerate(self.photoscape_filter_ids):
            spec = FILTERS[fid]
            btn = QPushButton(spec["label"])
            btn.setMinimumHeight(42)
            btn.setToolTip(spec.get("desc", ""))
            btn.setStyleSheet(self._model_btn_style(
                not self.view_original and self.current_filter_id == fid))
            btn.clicked.connect(
                lambda _checked=False, fid=fid, dlg=dialog: self._choose_more_filter(fid, dlg)
            )
            row, col = divmod(idx, columns)
            grid.addWidget(btn, row + template_row_offset, col)

        ocr_row_offset = template_row_offset + (
            (len(self.photoscape_filter_ids) + columns - 1) // columns
        )
        if self.photoscape_filter_ids:
            ocr_row_offset += 1

        ocr_title = QLabel("Recunoastere text dupa jumatatea vizibila")
        ocr_title.setStyleSheet("color:#90caf9; font-weight:bold; padding:10px 4px 4px 4px;")
        grid.addWidget(ocr_title, ocr_row_offset, 0, 1, columns)

        ocr_specs = [
            ("auto", "OCR Auto", "Alege automat sus/jos dupa pozitia liniei colorate."),
            ("top", "OCR dupa SUS", "Foloseste partea de sus a literelor cand josul este acoperit."),
            ("bottom", "OCR dupa JOS", "Foloseste partea de jos a literelor cand susul este acoperit."),
        ]
        for idx, (mode, label, tip) in enumerate(ocr_specs):
            btn = QPushButton(label)
            btn.setMinimumHeight(42)
            btn.setToolTip(tip)
            btn.setStyleSheet(self._ocr_btn_style())
            btn.clicked.connect(
                lambda _checked=False, mode=mode, dlg=dialog: self._choose_more_ocr(mode, dlg)
            )
            row, col = divmod(idx, columns)
            grid.addWidget(btn, ocr_row_offset + 1 + row, col)

        scroll.setWidget(grid_widget)
        outer.addWidget(scroll, 1)

        close_btn = QPushButton("Inchide")
        close_btn.setMinimumHeight(34)
        close_btn.setStyleSheet(
            "QPushButton { background:#444; color:#ddd; border:1px solid #666;"
            " border-radius:4px; padding:6px 14px; }"
            "QPushButton:hover { background:#555; }"
        )
        close_btn.clicked.connect(dialog.reject)
        outer.addWidget(close_btn, 0, Qt.AlignRight)

        dialog.exec_()
        self._set_active_filter_button(self.current_filter_id)

    def _choose_more_filter(self, filter_id: str, dialog: QDialog):
        dialog.accept()
        self.apply_filter(filter_id)

    def _choose_more_ocr(self, mode: str, dialog: QDialog):
        dialog.accept()
        self.run_half_ocr(mode)

    def _show_image(self, img: np.ndarray, label: str = ""):
        self.preview_source_img = img
        pix = cv_to_qpixmap(img, max_dim=self._preview_max_dim(), allow_upscale=True)
        self.preview_label.setPixmap(pix)
        self.preview_label.setMinimumSize(pix.size())
        self.preview_label.setText("")
        h, w = img.shape[:2]
        self.size_info.setText(f"{w} x {h}")
        if label:
            self.status.setText(label)

    def _preview_max_dim(self) -> int:
        if self.preview_source_img is None:
            base_dim = PREVIEW_MAX
        else:
            h, w = self.preview_source_img.shape[:2]
            base_dim = min(PREVIEW_MAX, max(h, w))
        return max(240, int(base_dim * self.preview_zoom))

    def _render_preview_with_current_zoom(self):
        if self.preview_source_img is None:
            return
        pix = cv_to_qpixmap(
            self.preview_source_img,
            max_dim=self._preview_max_dim(),
            allow_upscale=True,
        )
        self.preview_label.setPixmap(pix)
        self.preview_label.setMinimumSize(pix.size())
        self.preview_label.setText("")

    def _change_zoom(self, factor: float):
        if self.preview_source_img is None:
            return
        self.preview_zoom = max(0.25, min(2.5, self.preview_zoom * factor))
        self._render_preview_with_current_zoom()
        self.status.setText(f"Zoom preview: {int(round(self.preview_zoom * 100))}%")

    def _change_thumbnail_zoom(self, factor: float):
        """Mareste/micsoreaza paginile mici fara sa afecteze preview-ul central."""
        self.thumbnail_zoom = max(64 / THUMB_SIZE, min(360 / THUMB_SIZE, self.thumbnail_zoom * factor))
        size = int(round(THUMB_SIZE * self.thumbnail_zoom))
        if size == self.thumbs.thumbnail_size:
            return
        self.thumbs.set_thumbnail_size(size)
        self._load_thumbnails(self.thumbs.files())
        self.status.setText(f"Zoom miniaturi: {int(round(self.thumbnail_zoom * 100))}%")

    def _apply_bg_color(self, img: np.ndarray, use_pending_color_pick: bool = False) -> np.ndarray:
        """Aplica culorile, blurul si corectia Color Picker confirmata/provizorie."""
        changes = self.color_pick_changes if use_pending_color_pick else self.color_replace_changes
        return _prepare_filter_preview(img, self.bg_color, self.text_color, self.blur_filter, changes)

    def _on_bg_color_change(self, bgr: tuple):
        """Apelat cand utilizatorul alege o nuanta noua de fundal."""
        self.bg_color = bgr
        self.cfg["bg_color"] = list(bgr)
        save_config(self.cfg)
        # Re-display preview-ul curent cu noua culoare
        if self.current_processed is not None and not self.view_original:
            spec = FILTERS.get(self.current_filter_id, {})
            label = spec.get("label", "")
            name = self.current_file.name if self.current_file else ""
            self._show_image(self._apply_bg_color(self.current_processed),
                             label=f"Preview '{label}' - {name}")
        elif self.current_original is not None:
            # Pe original NU aplic culoarea (vrem sa vedem originalul real)
            pass
        self.status.setText(f"Fundal: BGR {self.bg_color}")

    def _on_text_color_change(self, bgr: tuple):
        """Schimba imediat culoarea textului in preview si la salvarile viitoare."""
        self.text_color = bgr
        self.cfg["text_color"] = list(bgr)
        save_config(self.cfg)
        if self.current_processed is not None and not self.view_original:
            spec = FILTERS.get(self.current_filter_id, {})
            label = spec.get("label", "")
            name = self.current_file.name if self.current_file else ""
            self._show_image(self._apply_bg_color(self.current_processed),
                             label=f"Preview '{label}' - {name}")
        self.status.setText(f"Text: BGR {self.text_color}")

    def _on_blur_filter_change(self, blur_id: str):
        """Schimba imediat blurul in preview si la salvarile viitoare."""
        if blur_id not in BLUR_FILTERS:
            blur_id = "none"
        self.blur_filter = blur_id
        self.cfg["blur_filter"] = blur_id
        save_config(self.cfg)
        if self.current_processed is not None and not self.view_original:
            spec = FILTERS.get(self.current_filter_id, {})
            label = spec.get("label", "")
            name = self.current_file.name if self.current_file else ""
            self._show_image(self._apply_bg_color(self.current_processed),
                             label=f"Preview '{label}' - {name}")
        self.status.setText(f"Blur: {BLUR_FILTERS[blur_id]}")

    def _set_active_filter_button(self, fid: Optional[str]):
        """Evidentiaza UN SINGUR buton: fie filtrul activ, fie 'Vezi original'.
        In modul original filtrul ramane memorat (pentru Save All), dar butonul
        lui revine la aspectul normal."""
        if self.view_original:
            fid = None
        for f, btn in self.filter_buttons.items():
            active = f == fid
            btn.setChecked(active)
            btn.setStyleSheet(self._btn_style(active))
        more_active = fid in self.photoscape_filter_ids if fid else False
        self.btn_more.setChecked(more_active)
        self.btn_more.setStyleSheet(self._more_btn_style(more_active))
        self.btn_original.setChecked(self.view_original)

    # ---------- OCR jumatate sus/jos ----------
    def run_half_ocr(self, mode: str):
        if self.current_original is None:
            self.status.setText("Selecteaza intai o imagine pentru OCR")
            return
        self.current_filter_id = None
        self.current_processed = None
        self.current_ocr_mode = mode
        self.view_original = False  # iesim din modul "vezi original"
        self._set_active_filter_button(None)
        self.btn_save_one.setEnabled(False)
        self.btn_save_all.setEnabled(bool(self.thumbs.files()))
        self.status.setText(f"Rulez {OCR_MODE_LABELS.get(mode, mode)}... astept...")
        self.right_info.setText(
            "OCR experimental: compara sabloane de litere romanesti folosind "
            "doar jumatatea vizibila a literelor."
        )
        self._set_busy(True)
        worker = OcrWorker(self.current_original, mode)
        worker.signals.finished.connect(self._on_half_ocr_done)
        worker.signals.error.connect(self._on_half_ocr_error)
        self.thread_pool.start(worker)

    def _on_half_ocr_done(self, result, mode: str):
        self._set_busy(False)
        mode_names = {"auto": "Auto", "top": "dupa SUS", "bottom": "dupa JOS"}
        quality = float(getattr(result, "quality", 0.0) or 0.0)
        confidence = float(getattr(result, "confidence", 0.0) or 0.0)
        saved_text, filtered_text, text, hidden_lines = _ocr_text_blocks(result)
        debug_path = None
        out_dir = self._output_folder_for_save() if self.current_file is not None else None
        if out_dir is not None:
            out_txt = out_dir / f"{self.current_file.stem}.ocr-{OCR_MODE_SUFFIXES.get(mode, mode)}.txt"
            out_txt.write_text(saved_text, encoding="utf-8")
            if getattr(result, "debug_image", None) is not None:
                debug_path = out_dir / f"{self.current_file.stem}.ocr-{OCR_MODE_SUFFIXES.get(mode, mode)}-preview.jpg"
                imwrite_unicode(debug_path, result.debug_image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            self.status.setText(f"OCR salvat: {out_txt}")
            suffix = f"\n\nSalvat in:\n{out_txt}"
            if debug_path is not None:
                suffix += f"\nPreview OCR:\n{debug_path}"
        else:
            self.status.setText("OCR terminat")
            suffix = ""

        if getattr(result, "debug_image", None) is not None:
            self._show_image(
                result.debug_image,
                label=f"Preview OCR {mode_names.get(mode, mode)} - {len(result.lines)} randuri gasite",
            )

        if not filtered_text or quality < 0.30:
            shown = (
                "Recunoasterea nu este suficient de sigura pentru aceasta imagine.\n"
                "Am salvat textul brut si preview-ul OCR, dar nu il afisez ca rezultat valid.\n\n"
                "Incearca manual OCR dupa SUS sau OCR dupa JOS, ori o imagine cu litere mai clare."
            )
        elif quality < 0.42:
            intro = (
                "Recunoastere partiala. Verifica manual textul si casetele din preview.\n"
                f"Scor: calitate={quality:.3f}, incredere={confidence:.3f}\n\n"
            )
            if hidden_lines:
                intro += f"Am ascuns {hidden_lines} randuri nesigure.\n\n"
            shown = intro + (filtered_text if len(filtered_text) <= 2200 else filtered_text[:2200] + "\n...")
        else:
            intro = f"Scor: calitate={quality:.3f}, incredere={confidence:.3f}\n\n"
            if hidden_lines:
                intro += f"Am ascuns {hidden_lines} randuri nesigure.\n\n"
            shown = intro + (filtered_text if len(filtered_text) <= 2400 else filtered_text[:2400] + "\n...")
        QMessageBox.information(self, "Recunoastere text", shown + suffix)

    def _on_half_ocr_error(self, tb: str):
        self._set_busy(False)
        self.status.setText("Eroare la OCR")
        QMessageBox.critical(self, "Eroare la OCR", tb)

    # ---------- Aplicare filtru ----------
    def apply_filter(self, filter_id: str):
        if self._is_busy:
            return
        if self.current_original is None:
            self.status.setText("Selecteaza intai o imagine")
            btn = self.filter_buttons.get(filter_id)
            if btn is not None:
                btn.setChecked(False)
            self.btn_more.setChecked(False)
            self.btn_more.setStyleSheet(self._more_btn_style(False))
            return

        spec = FILTERS[filter_id]
        self.current_ocr_mode = None
        self.view_original = False  # iesim din modul "vezi original"
        self._set_active_filter_button(filter_id)
        self.current_filter_id = filter_id
        self.right_info.setText(spec["desc"])
        self.status.setText(f"Procesez cu '{spec['label']}'... astept...")
        self._set_busy(True)
        self._set_filter_loader(True)

        worker = ProcessWorker(
            self.current_original, self.current_file, filter_id,
            self.bg_color, self.text_color, self.blur_filter, self.color_replace_changes,
        )
        worker.signals.finished.connect(self._on_filter_done)
        worker.signals.error.connect(self._on_filter_error)
        self.thread_pool.start(worker)

    def _set_filter_loader(self, visible: bool):
        self.filter_loader.setVisible(visible)
        if visible:
            self.filter_loader.raise_()
        for picker in (self.bg_picker, self.text_picker, self.blur_picker):
            picker.setEnabled(not visible)

    def _set_busy(self, busy: bool):
        self._is_busy = busy
        scroll = getattr(self, "right_scroll", None)
        keep = scroll.verticalScrollBar().value() if scroll is not None else None
        self.btn_choose.setEnabled(not busy)
        self.btn_refresh.setEnabled(not busy)
        self.btn_settings.setEnabled(not busy)
        self.thumbs.setEnabled(not busy)
        for btn in self.filter_buttons.values():
            btn.setEnabled(not busy)
        for btn in getattr(self, "ocr_buttons", {}).values():
            btn.setEnabled(not busy)
        self.btn_original.setEnabled(not busy)
        self.btn_more.setEnabled(not busy)
        self.btn_color_picker.setEnabled(not busy)
        self.btn_zoom_in.setEnabled(not busy)
        self.btn_zoom_out.setEnabled(not busy)
        if busy:
            self._cancel_color_pick()
        self.btn_save_one.setEnabled(not busy and self.current_processed is not None)
        self.btn_save_all.setEnabled(
            not busy
            and bool(self.thumbs.files())
            and (self.current_filter_id is not None or self.current_ocr_mode is not None)
        )
        self._update_rotate_selected_control()
        if keep is not None:
            scroll.verticalScrollBar().setValue(keep)
            QTimer.singleShot(0, lambda: scroll.verticalScrollBar().setValue(keep))

    def _on_filter_done(self, result, preview, filter_id: str):
        try:
            spec = FILTERS[filter_id]
            self._show_image(preview, label=f"Preview '{spec['label']}' - {self.current_file.name}")
        except Exception:
            self._on_filter_error(traceback.format_exc())
            return
        self.current_processed = result  # original processed (white bg)
        self._set_filter_loader(False)
        self._set_busy(False)

    def _on_filter_error(self, tb: str):
        self._set_filter_loader(False)
        self._set_busy(False)
        self.status.setText("Eroare la procesare")
        QMessageBox.critical(self, "Eroare la procesare", tb)

    # ---------- Salvare ----------
    def save_current(self):
        if self.current_processed is None or self.current_file is None:
            return
        spec = FILTERS[self.current_filter_id]
        out_dir = self._output_folder_for_save()
        if out_dir is None:
            return
        jpeg_q = DEFAULT_JPEG_QUALITY
        out_jpg = out_dir / (self.current_file.stem + ".jpg")
        # Aplicam culoarea de fundal aleasa inainte de salvare
        to_save = self._apply_bg_color(self.current_processed)
        ok = compress_image_for_pdf(out_jpg, to_save, jpeg_q)
        if not ok:
            QMessageBox.critical(self, "Eroare", f"Nu pot salva: {out_jpg}")
            return
        log_text = _template_log_text(
            spec,
            self.current_filter_id,
            out_dir,
            mode="imagine curenta",
            bg_color=self.bg_color,
            text_color=self.text_color,
            blur_filter=self.blur_filter,
            current_file=self.current_file,
            output_file=out_jpg,
            jpeg_quality=jpeg_q,
        )
        (out_dir / "template_folosit.log").write_text(log_text, encoding="utf-8")
        self.status.setText(f"Salvat JPG (q={jpeg_q}): {out_jpg}")

    def save_all(self):
        if self.current_folder is None:
            return
        files = self.thumbs.files()
        if not files:
            return
        if self.current_ocr_mode is not None:
            self.save_all_ocr(files)
            return
        if self.current_filter_id is None:
            return
        out_dir = self._output_folder_for_save()
        if out_dir is None:
            return
        spec = FILTERS[self.current_filter_id]
        jpeg_q = DEFAULT_JPEG_QUALITY
        msg = (
            f"Vei procesa si salva {len(files)} imagini cu filtrul '{spec['label']}'.\n\n"
            f"Iesire: {out_dir}\n"
            f"Format: JPG (calitate {jpeg_q}, compresie moderata)\n"
            f"PDF combinat: Output.pdf (in ordinea din lista din stanga)\n"
        )
        msg += "\nContinui?"
        if QMessageBox.question(self, "Confirma salvare", msg) != QMessageBox.Yes:
            return

        worker = BatchSaveWorker(
            files, out_dir, self.current_filter_id, self.bg_color, self.text_color,
            self.blur_filter,
            self.color_replace_changes,
        )
        worker.signals.progress.connect(self._on_batch_progress)
        worker.signals.pdf_started.connect(self._on_batch_pdf_started)
        worker.signals.pdf_progress.connect(self._on_batch_pdf_progress)
        worker.signals.done.connect(self._on_batch_done)
        worker.signals.error.connect(self._on_batch_error)
        self._set_busy(True)
        self.progress.setVisible(True)
        self.progress.setMaximum(len(files))
        self.progress.setValue(0)
        self.status.setText("Salvez imaginile...")
        self.thread_pool.start(worker)

    def save_all_ocr(self, files: list[Path]):
        mode = self.current_ocr_mode or "auto"
        label = OCR_MODE_LABELS.get(mode, mode)
        out_dir = self._output_folder_for_save()
        if out_dir is None:
            return
        msg = (
            f"Vei rula {label} pe {len(files)} imagini.\n\n"
            f"Iesire: {out_dir}\n"
            "Se salveaza cate un TXT si preview OCR pentru fiecare imagine.\n"
            f"Text combinat: OCR_TOATE_IMAGINILE-{OCR_MODE_SUFFIXES.get(mode, mode)}.txt\n"
            "Ordine: aceeasi ordine ca in lista de imagini.\n"
        )
        msg += "\nContinui?"
        if QMessageBox.question(self, "Confirma OCR toate imaginile", msg) != QMessageBox.Yes:
            return

        worker = BatchOcrWorker(files, out_dir, mode)
        worker.signals.progress.connect(self._on_batch_progress)
        worker.signals.done.connect(self._on_batch_ocr_done)
        worker.signals.error.connect(self._on_batch_error)
        self._set_busy(True)
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.status.setText(f"Rulez {label} pe toate imaginile...")
        self.thread_pool.start(worker)

    def _on_batch_progress(self, i: int, total: int, name: str):
        self.progress.setMaximum(total)
        self.progress.setValue(i)
        self.status.setText(f"[{i}/{total}] {name}")

    def _on_batch_pdf_started(self):
        self.progress.hide()
        self.pdf_loader_detail.setText("")
        self.pdf_loader.show()
        self.pdf_loader.raise_()
        self.status.setText(PDF_LOADING_TEXT)

    def _on_batch_pdf_progress(self, message: str):
        self.pdf_loader_detail.setText(message)
        self.status.setText(message)

    def _on_batch_done(self, out_dir: str, pdf_seconds: Optional[float]):
        self.pdf_loader.hide()
        self._set_busy(False)
        self.progress.setVisible(False)
        self.status.setText(f"Gata! Salvat in: {out_dir}")
        message = f"Toate imaginile au fost salvate in:\n{out_dir}"
        if pdf_seconds is not None:
            elapsed = f"{pdf_seconds:.2f}".replace(".", ",")
            message += f"\n\nTimp creare Output.pdf (dup\u0103 ultima imagine): {elapsed} s"
        QMessageBox.information(self, "Gata", message)

    def _on_batch_ocr_done(self, out_dir: str, combined_path: str, saved_count: int):
        self._set_busy(False)
        self.progress.setVisible(False)
        self.status.setText(f"OCR gata: {saved_count} imagini")
        QMessageBox.information(
            self,
            "OCR terminat",
            f"OCR salvat pentru {saved_count} imagini in:\n{out_dir}\n\n"
            f"Text combinat:\n{combined_path}",
        )

    def _on_batch_error(self, tb: str):
        self.pdf_loader.hide()
        self._set_busy(False)
        self.progress.setVisible(False)
        self.status.setText("Eroare la batch save")
        QMessageBox.critical(self, "Eroare la salvare", tb)


def main():
    app = QApplication(sys.argv)
    if APP_ICON_PATH.exists():
        app.setWindowIcon(QIcon(str(APP_ICON_PATH)))
    font = QFont()
    font.setPointSize(9)
    app.setFont(font)
    w = MainWindow()
    w.show()
    if getattr(sys, "frozen", False):
        try:
            import pyi_splash
        except ImportError:
            pass
        else:
            QTimer.singleShot(0, pyi_splash.close)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
