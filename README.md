# Automatic Document & ID Scanner

Turn an angled phone photo of a page or ID card into a flat, clean, "scanned" image, using **only classical computer vision** (OpenCV). No black-box models: every step can be inspected and explained.

Built for *CSE381 Computer Vision, MSA University* (Project 1 of the capstone/portfolio catalog).

![Pipeline demo: detected corners (left) and rectified scan (right)](results/demo_pipeline.jpg)

## How it works

```
photo ──► Canny edges ──► contours ──► 4 page corners ──► homography ──► warpPerspective ──► enhancement
          (gray + per-    (largest     (approxPolyDP,     (map quad to   (flat, fronto-      (adaptive threshold /
           colour chan.)   convex       fallbacks below)   a rectangle)   parallel view)      lighting flattening)
                           quad)
```

1. **Edge detection**: Canny with thresholds derived from the median intensity (no manual tuning), run on the gray image and on each colour channel, then combined. The colour channels catch page edges that have similar brightness to the background but a different hue.
2. **Gap closing without bias**: edges are dilated and closed to form a connected outline, then eroded back by the same amount so the contour is not pushed outward (this removed an ~11 px systematic corner error).
3. **Corner detection**: the largest contour that simplifies to 4 points (`approxPolyDP` on the convex hull) is the page. If that fails, the minimum-area rotated rectangle of the biggest blob is tried; if there is still nothing, the image is reported as *not found* so you can click the corners with `--manual`. If nothing is found, detection is retried with a dark border added around the photo, so a page that touches or crosses the frame edge still forms a closed outline (its corners are then clamped to the frame). An Otsu-threshold fallback exists but is **off by default** (see Evaluation).
4. **Homography + warp**: corners are ordered TL/TR/BR/BL, the output size is taken from the quad's edge lengths, and `getPerspectiveTransform` + `warpPerspective` flatten the page.
5. **Enhancement**: four modes (see below).
6. **Batch + PDF**: process a whole folder and merge the scans into one PDF (optionally OCR'd/searchable).

### Enhancement modes

![Enhancement modes: color, gray, bw, magic](results/demo_modes.jpg)

| Mode | What it does | Best for |
|---|---|---|
| `color` | keeps original colours | IDs, colour documents |
| `gray` | grayscale | general |
| `bw` | adaptive (local) threshold | clean text, photocopy look |
| `magic` | divides by estimated background to remove shadows and uneven lighting | photos taken under uneven light (default) |

## Quick start

```bash
git clone https://github.com/<your-username>/document-scanner.git
cd document-scanner
pip install -r requirements.txt

python data/make_samples.py                  # optional: generate synthetic test photos
python main.py data/samples --debug          # batch-scan a folder, save detection|scan panels
python main.py photo.jpg --mode bw           # single image, black & white
python main.py cards/ --id --pdf cards.pdf   # ID cards at the real 85.6x54 mm ratio -> PDF
python main.py data/samples --manual         # click the 4 corners when auto-detect fails
```

Outputs go to `results/` (scans, optional `*_debug.jpg`, and `report.csv` listing which detection strategy worked per image).

### Searchable (OCR) PDF

```bash
pip install pytesseract pypdf        # plus the Tesseract binary and language data
python main.py scans/ --pdf out.pdf --searchable --lang ara+eng
```

Arabic + English works with Tesseract's `ara` and `eng` language packs, which is useful for digitizing Arabic textbook material.

## Evaluation

Real photos have no ground-truth corners, so accuracy is measured on a **synthetic benchmark** where the true page corners are known.

`data/make_benchmark.py` takes flat document images, pastes each on a random background, applies a random perspective warp and rotation (up to ±30°), then adds uneven lighting, shadow bands, blur and sensor noise. Backgrounds are balanced across four types so weaknesses show up per type:

| Background | Difficulty |
|---|---|
| `dark` | dark textured desk (high contrast) |
| `mid` | mid-gray desk |
| `color` | saturated coloured surface |
| `light` | white/light desk (page and desk look alike: hard) |

```bash
python data/make_benchmark.py path/to/flat_pages --n 100 --out data/benchmark
python evaluate.py data/benchmark
```

A detection is **correct** when the mean corner error is under 20 px (about 1.25% of a 1600 px-wide image). **Wrong** means a confident but inaccurate detection (the dangerous case, because no fallback triggers); **not found** means no page was detected (use `--manual`).

Results on 100 generated photos (the source pages were synthetic noisy medical statements from a public Kaggle dataset; the benchmark below used a single source page, so layout variety is low):

| Background | Images | Correct | Wrong | Not found | Median corner error |
|---|---|---|---|---|---|
| mid | 25 | 25 | 0 | 0 | 3.7 px |
| color | 25 | 23 | 0 | 2 | 3.6 px |
| dark | 25 | 19 | 6 | 0 | 4.5 px |
| light | 25 | 0 | 0 | 25 | n/a |
| **Total** | **100** | **67 (67%)** | **6** | **27** | |

### What the benchmark taught me

The first version of the detector scored 51% overall, and the failures led to three changes:

1. **Minimum page size 15% -> 7% of the frame.** Pages far from the camera were being rejected as "too small". This took correct detections from 51 to 67.
2. **Otsu threshold fallback turned off.** It assumes the page is brighter than the background, so on light desks it locked onto shadows with high confidence: 25 silent wrong answers. Removing it kept the same 67 correct detections and cut confident-wrong results from 33 to 6. The 27 undetected images now correctly fall through to manual selection.
3. **Source frame trimmed in the generator.** The source images had a thin black border that made the ground truth wrong on dark desks.

The 6 remaining wrong detections on dark desks come from strong shadow bands next to the page edge.

> **Caveat:** the detector settings were tuned on this synthetic benchmark. A synthetic score is not a real-world score. See *Real-photo results* below.

The 4 hand-made samples in `data/samples` (`python data/make_samples.py`, `python evaluate.py`) are kept as a quick regression check, and `pytest` covers corner ordering, warp correctness, detection vs ground truth, ID aspect ratio and the no-page case.

## Real-photo results

<!-- TODO: add your own photos. Suggested: 30-50 images (varied angle, lighting, backgrounds).
     Run `python main.py my_photos --debug`, then report:
     - auto-detect success rate (report.csv, `found` column) and which strategy was used
     - 2-3 before/after examples
     - failure cases and why (see Limitations) -->

| Metric | Result |
|---|---|
| Photos tested | _N_ |
| Page auto-detected | _x / N_ |
| Needed manual corners | _y / N_ |

## Limitations

- **White page on a white/light desk is not detected** (0 of 25 on the benchmark). The edge contrast is too low, and the tool reports "not found" rather than guessing, so use `--manual`.
- **Strong shadow bands beside the page edge** can pull a corner off (6 of 25 dark-desk cases).
- **Pages cut off by the frame**: the padded retry finds an approximate quad and clamps corners to the frame, so the result is best-effort, not exact.
- **Stacks of overlapping papers** and pages on a surface of similar brightness are often not detected (use `--manual`).
- **Small pages**: a page covering under about 7% of the frame is not detected.
- **Detection is sensitive to the per-channel blur size** (`BLUR_K` in `src/scanner.py`): 15 worked, but 21 broke the ID-card sample.
- **No automatic orientation correction**: a page rotated far beyond 45° comes out sideways.
- **Curled or bent pages** are not flattened: a homography assumes a perfectly planar page.
- **Several rectangles in view** (e.g. a page on a book): the largest quad wins.

## Future work

- Hough-line intersection corner detection (no contour needed), aimed at the light-on-light failures.
- Auto-rotation using text orientation (OCR orientation detection).
- Dewarping curled pages.
- Validate and tune on a labelled set of real photos.

## Project structure

```
document-scanner/
├── main.py              # command-line interface
├── evaluate.py          # accuracy vs ground truth, grouped by background type
├── src/scanner.py       # detection, homography, enhancement, PDF export
├── data/make_samples.py   # 4 hand-made synthetic samples (+ ground truth)
├── data/make_benchmark.py # N-image benchmark from any flat document images
├── tests/               # pytest suite
└── results/             # demo outputs
```

## License

MIT
