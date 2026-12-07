"""Print poster HTML to PDF with headless Edge, then check fonts and render PNG previews.

Usage: python poster/tools/render.py poster/poster.html [--dpi 20]
Writes <name>.pdf next to the HTML and <name>-p<N>.png previews in poster/out/.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pymupdf as fitz

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("html")
    ap.add_argument("--dpi", type=int, default=20, help="preview resolution at final print size")
    ap.add_argument("--out", default=None, help="PDF path (default: poster/out/<name>.pdf)")
    a = ap.parse_args()
    html = Path(a.html).resolve()
    outdir = Path(__file__).resolve().parent.parent / "out"
    outdir.mkdir(exist_ok=True)
    pdf = Path(a.out).resolve() if a.out else outdir / f"{html.stem}.pdf"
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=5000",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    doc = fitz.open(pdf)
    bad = False
    for i, page in enumerate(doc):
        w_mm, h_mm = page.rect.width / 72 * 25.4, page.rect.height / 72 * 25.4
        print(f"page {i + 1}: {w_mm:.0f} x {h_mm:.0f} mm")
        for f in page.get_fonts():
            ftype, name = f[2], f[3]
            flag = "" if ftype in ("TrueType", "Type0", "CIDFontType2") else "  <-- check"
            bad |= ftype == "Type3"
            print(f"  font {name} ({ftype}, {f[1]}){flag}")
        pix = page.get_pixmap(dpi=int(a.dpi))
        png = outdir / f"{html.stem}-p{i + 1}.png"
        pix.save(png)
        print(f"  preview {png} ({pix.width}x{pix.height})")
    print(f"pdf {pdf}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
