"""Measure corner-detection accuracy against known ground-truth corners.

    python evaluate.py                          # the 4 built-in samples
    python evaluate.py data/benchmark           # a benchmark from make_benchmark.py

A detection counts as a SUCCESS when the mean corner error is below
SUCCESS_PX (20 px, i.e. ~1.25% of a 1600 px-wide image) - i.e. the warped page
would be visually correct. Results are grouped by background type, which is
encoded as the last part of the file name (e.g. 002_light.jpg).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.scanner import find_document_corners, order_points

SUCCESS_PX = 20.0


def group_of(name: str) -> str:
    tail = name.split("_")[-1]
    return tail if tail in ("dark", "mid", "light", "color") else "all"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="data/samples")
    ap.add_argument("--verbose", action="store_true", help="print every image")
    args = ap.parse_args()

    folder = Path(args.folder)
    truth = json.loads((folder / "ground_truth.json").read_text())
    groups = defaultdict(list)       # group -> list of (error or None)
    methods = defaultdict(int)

    for name, quad in truth.items():
        img = cv2.imread(str(folder / f"{name}.jpg"))
        corners, method = find_document_corners(img)
        methods[method] += 1
        err = None if corners is None else float(
            np.linalg.norm(corners - order_points(quad), axis=1).mean())
        groups[group_of(name)].append(err)
        if args.verbose:
            print(f"{name:<18}{method:<11}{'none' if err is None else f'{err:8.2f} px'}")

    print(f"\n{'group':<8}{'images':>7}{'correct':>9}{'wrong':>7}{'not found':>11}{'rate':>7}{'median err':>12}")
    tot = [0, 0, 0, 0]
    for g in sorted(groups):
        errs = groups[g]
        correct = [e for e in errs if e is not None and e < SUCCESS_PX]
        wrong = [e for e in errs if e is not None and e >= SUCCESS_PX]
        none = [e for e in errs if e is None]
        found = correct + wrong
        med = f"{np.median(found):.1f} px" if found else "-"
        print(f"{g:<8}{len(errs):>7}{len(correct):>9}{len(wrong):>7}{len(none):>11}{len(correct)/len(errs):>7.0%}{med:>12}")
        for k, v in enumerate((len(errs), len(correct), len(wrong), len(none))):
            tot[k] += v
    print(f"{'TOTAL':<8}{tot[0]:>7}{tot[1]:>9}{tot[2]:>7}{tot[3]:>11}{tot[1]/tot[0]:>7.0%}")
    print("\n'wrong' = confident but inaccurate (the dangerous case); 'not found' = no page detected (use --manual).")
    print(f"\nDetection strategies used: {dict(methods)}")
    print(f"(success = mean corner error < {SUCCESS_PX:.0f} px)")


if __name__ == "__main__":
    main()
