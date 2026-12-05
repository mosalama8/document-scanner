"""Command-line interface for the Automatic Document & ID Scanner.

Examples
--------
  python main.py data/samples                      # batch-scan a folder
  python main.py photo.jpg --mode bw --debug       # one image, B&W, side-by-side debug
  python main.py cards/ --id --pdf out.pdf         # ID cards -> ID-1 ratio -> PDF
  python main.py data/samples --manual             # click corners when auto fails
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from src.scanner import MODES, process_image, save_pdf, select_corners_manually  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args():
    p = argparse.ArgumentParser(description="Turn angled phone photos of pages/IDs into flat scans.")
    p.add_argument("input", help="image file or folder of images")
    p.add_argument("-o", "--out", default="results", help="output folder (default: results)")
    p.add_argument("--mode", choices=MODES, default="magic", help="enhancement style (default: magic)")
    p.add_argument("--id", action="store_true", dest="id_card", help="ID-card mode: enforce 85.6x54 mm aspect ratio")
    p.add_argument("--manual", action="store_true", help="open a window to click corners when auto-detection fails")
    p.add_argument("--debug", action="store_true", help="also save a side-by-side (detection | scan) image")
    p.add_argument("--pdf", metavar="FILE", help="combine all scans into this PDF")
    p.add_argument("--searchable", action="store_true", help="OCR the PDF (needs pytesseract + Tesseract)")
    p.add_argument("--lang", default="eng", help="Tesseract language(s), e.g. ara+eng (default: eng)")
    return p.parse_args()


def side_by_side(annotated, scan, height=700):
    if scan.ndim == 2:
        scan = cv2.cvtColor(scan, cv2.COLOR_GRAY2BGR)
    def fit(img):
        s = height / img.shape[0]
        return cv2.resize(img, (max(1, int(img.shape[1] * s)), height), interpolation=cv2.INTER_AREA)
    gap = np.full((height, 12, 3), 255, np.uint8)
    return np.hstack([fit(annotated), gap, fit(scan)])


def main():
    args = parse_args()
    src = Path(args.input)
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in EXTS) if src.is_dir() else [src]
    if not files:
        sys.exit(f"No images found in {src}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ext = ".png" if args.mode == "bw" else ".jpg"
    saved, rows = [], []

    for f in files:
        img = cv2.imread(str(f))   # EXIF rotation is applied automatically
        if img is None:
            print(f"- {f.name}: could not read, skipped")
            continue

        res = process_image(img, mode=args.mode, id_card=args.id_card)
        if res.corners is None and args.manual:
            print(f"- {f.name}: auto-detect failed, opening manual selector...")
            manual = select_corners_manually(img)
            if manual is not None:
                res = process_image(img, mode=args.mode, id_card=args.id_card, corners=manual)

        target = out / f"{f.stem}_scan{ext}"
        cv2.imwrite(str(target), res.scan, [cv2.IMWRITE_JPEG_QUALITY, 95] if ext == ".jpg" else [])
        if args.debug:
            cv2.imwrite(str(out / f"{f.stem}_debug.jpg"), side_by_side(res.annotated, res.scan))
        saved.append(str(target))
        rows.append({"file": f.name, "method": res.method, "found": res.corners is not None})
        status = "OK " if res.corners is not None else "FAILED (used full frame)"
        print(f"- {f.name}: {status} [{res.method}] -> {target.name}")

    with open(out / "report.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "method", "found"])
        writer.writeheader()
        writer.writerows(rows)

    found = sum(r["found"] for r in rows)
    print(f"\nDetected a page in {found}/{len(rows)} images. Report: {out / 'report.csv'}")

    if args.pdf and saved:
        save_pdf(saved, args.pdf, searchable=args.searchable, lang=args.lang)
        print(f"PDF written: {args.pdf}")


if __name__ == "__main__":
    main()
