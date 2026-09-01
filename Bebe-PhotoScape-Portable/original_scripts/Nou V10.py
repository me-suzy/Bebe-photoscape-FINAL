"""Nou V10 - restaurare statistica pentru fotografii de carte cu text mic.

Independenta de V6/V7/V8. Normalizeaza iluminarea, mareste 3x, estimeaza
contrastul paginii si combina doua praguri locale: unul sigur si unul sensibil
limitat la vecinatatea randurilor deja detectate.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from PIL import Image, ImageFilter, ImageOps
import numpy as np

EXTENSIONS={".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp"}

def _percentile_stretch(a, lo=1.0, hi=99.5):
    p0,p1=np.percentile(a,(lo,hi))
    if p1<=p0+1: return a.astype(np.uint8)
    return np.clip((a-p0)*255.0/(p1-p0),0,255).astype(np.uint8)

def _remove_tiny(binary, min_area=4):
    # La 3x, punctuatia si diacriticele pot fi foarte mici; le pastram.
    return binary

def process(image, scale=3.0, preset="auto"):
    if not isinstance(image,Image.Image): image=Image.fromarray(image)
    rgb=np.asarray(image.convert("RGB"),dtype=np.float32)
    # Canal robust pentru hartie alb-galbuie si cerneala gri.
    gray=np.minimum(0.22*rgb[:,:,0]+0.70*rgb[:,:,1]+0.08*rgb[:,:,2], rgb.min(axis=2))
    g=Image.fromarray(np.clip(gray,0,255).astype(np.uint8),"L")
    radius=max(15.0,min(g.size)*0.022)
    background=np.asarray(g.filter(ImageFilter.GaussianBlur(radius)),dtype=np.float32)
    normalized=np.clip(gray/np.maximum(background,12)*238.0,0,255)
    page_area = background > max(58.0, float(np.percentile(background, 8)) * 0.72)
    normalized=_percentile_stretch(normalized,0.5,99.6)

    contrast=float(np.percentile(normalized,90)-np.percentile(normalized,15))
    if preset=="soft": strong_off,weak_off=10.0,5.0
    elif preset=="bold": strong_off,weak_off=6.0,2.0
    elif preset=="clean": strong_off,weak_off=13.0,7.0
    elif preset=="fine": strong_off,weak_off=16.0,10.0
    else:
        # Statistic: contrast mic => prag mai sensibil; contrast mare => mai curat.
        strong_off=float(np.clip(20.0-0.07*contrast,13.5,16.5))
        weak_off=max(2.0,strong_off-5.0)

    up=Image.fromarray(normalized,"L").resize(
        (round(g.width*scale),round(g.height*scale)),Image.Resampling.LANCZOS)
    up=up.filter(ImageFilter.UnsharpMask(radius=1.25,percent=145,threshold=2))
    a=np.asarray(up,dtype=np.int16)
    local=np.asarray(up.filter(ImageFilter.GaussianBlur(max(14.0,7.5*scale))),dtype=np.int16)
    strong=a < (local-strong_off)
    weak=a < (local-weak_off)
    # Suport lat pe orizontala, ingust vertical: completeaza capetele literelor/randurilor.
    support_im=Image.fromarray(np.where(strong,255,0).astype(np.uint8),"L")
    support=np.asarray(support_im.filter(ImageFilter.MaxFilter(15)))>0
    ink=strong | (weak & support)
    # Nuclee foarte intunecate, utile pentru punctuatie si diacritice.
    ink |= a < max(78,int(np.percentile(a,5)*0.82))
    page_mask = Image.fromarray(np.where(page_area,255,0).astype(np.uint8),"L").resize(up.size,Image.Resampling.NEAREST)
    page_mask = np.asarray(page_mask.filter(ImageFilter.MaxFilter(21))) > 0
    ink &= page_mask
    out=np.where(ink,0,255).astype(np.uint8)
    return _remove_tiny(out), {"contrast":round(contrast,2),"strong_offset":round(strong_off,2),"weak_offset":round(weak_off,2),"scale":scale,"ink_percent":round(float(np.mean(ink)*100),3)}

def read_image(path): return Image.open(path).convert("RGB")
def write_png(path,array):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(array,"L").save(path,compress_level=3)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--input",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--preset",choices=("auto","soft","bold","clean","fine"),default="auto");ap.add_argument("--scale",type=float,default=3.0);a=ap.parse_args()
    files=[a.input] if a.input.is_file() else sorted(x for x in a.input.iterdir() if x.suffix.lower() in EXTENSIONS)
    for i,f in enumerate(files,1):
        result,stats=process(read_image(f),a.scale,a.preset);dest=a.output/f"{f.stem}_V10.png" if not a.output.suffix else a.output
        write_png(dest,result);print(f"[{i}/{len(files)}] {f.name} -> {dest.name} | {stats}")
if __name__=="__main__": main()




