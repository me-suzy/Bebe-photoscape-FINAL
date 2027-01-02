import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


app_dir = Path(SPECPATH)
scripts_dir = app_dir.parent / "original_scripts"
icon = app_dir / "Bebe Text Filter.ico"
datas = [(str(icon), "."), (str(app_dir / "tessdata" / "ron.traineddata"), "tessdata")]

for name in ("Nou V2", "Nou V5", "Nou V6", "Nou V7", "Nou V8",
             "Nou V9", "Nou V10", "Nou V11", "Umbra_variants",
             "Rosu Bold", "Rosu Normal"):
    datas.append((str(scripts_dir / f"{name}.py"), "original_scripts"))

for script in sorted((scripts_dir / "Photoscape").glob("*.py")):
    datas.append((str(script), "original_scripts/Photoscape"))
for variant in "ABCDEFGHI":
    datas.append((str(scripts_dir / f"Umbra_{variant}.py"), "original_scripts"))

tesseract_dir = Path(os.environ.get(
    "BEBE_TESSERACT_DIR", str(Path(os.environ["ProgramFiles"]) / "Tesseract-OCR")
))
tesseract_exe = tesseract_dir / "tesseract.exe"
if not tesseract_exe.is_file():
    raise SystemExit("Install Tesseract or set BEBE_TESSERACT_DIR to its directory.")
for path in [tesseract_exe, *tesseract_dir.glob("*.dll")]:
    datas.append((str(path), "tesseract"))
for license_file in (tesseract_dir / "doc").rglob("LICENSE"):
    datas.append((str(license_file), "tesseract"))

a = Analysis(
    [str(app_dir / "app.py")],
    datas=datas,
    hiddenimports=["skimage.restoration"],
    excludes=[
        "torch", "torchvision", "tensorflow", "jax", "cupy", "dask",
        "matplotlib", "pandas", "pyarrow",
    ],
)

def make_startup_image(path):
    fonts = Path(os.environ["WINDIR"]) / "Fonts"
    title = ImageFont.truetype(str(fonts / "segoeuib.ttf"), 28)
    status = ImageFont.truetype(str(fonts / "segoeui.ttf"), 16)
    image = Image.new("RGB", (428, 142), "#242424")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 427, 141), outline="#494949")
    draw.rectangle((1, 138, 426, 140), fill="#ed8229")

    with Image.open(app_dir / "Bebe Text Filter.png") as source:
        mark = source.convert("RGBA").resize((70, 70), Image.Resampling.LANCZOS)
        image.paste(mark, (28, 34), mark)

    draw.text((120, 41), "Bebe Text Filter", font=title, fill="#ffffff", anchor="lt")
    draw.text((120, 83), "Se \u00eencarc\u0103 aplica\u021bia\u2026", font=status, fill="#dddddd", anchor="lt")
    image.save(path)


startup_image = Path(workpath) / "startup.png"
make_startup_image(startup_image)
splash = Splash(str(startup_image), a.binaries, a.datas)

pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    splash,
    splash.binaries,
    name="Bebe Text Filter",
    console=False,
    upx=False,
    icon=str(icon),
)
