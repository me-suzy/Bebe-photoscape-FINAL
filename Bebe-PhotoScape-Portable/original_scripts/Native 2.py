"""Native 2 - deconvolutie echilibrata pentru text palid.

Varianta separata a filtrului V11 Native Medium. Aceasta foloseste procesarea
comuna din Nou V11.py, dar este fixata pe nivelul echilibrat.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


VARIANT = "medium"
LABEL = "Native 2"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _load_v11():
    script_path = Path(__file__).with_name("Nou V11.py")
    spec = importlib.util.spec_from_file_location("_nou_v11_native_2", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Nu pot incarca: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=f"{LABEL}: deconvolutie nativa echilibrata")
    parser.add_argument("--input", type=Path, required=True, help="Fisier sau folder de imagini")
    parser.add_argument("--output", type=Path, required=True, help="Fisier PNG sau folder rezultat")
    args = parser.parse_args()

    module = _load_v11()
    files = [args.input] if args.input.is_file() else sorted(
        path for path in args.input.iterdir() if path.suffix.lower() in EXTENSIONS
    )
    if not files:
        raise ValueError("Nu am gasit imagini de procesat.")

    for index, source in enumerate(files, 1):
        result, stats = module.process_native(module.read_image(source), variant=VARIANT)
        destination = args.output if args.output.suffix else args.output / f"{source.stem}_Native_2.png"
        module.write_png(destination, result)
        print(f"[{index}/{len(files)}] {source.name} -> {destination.name} | {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
