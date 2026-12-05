"""Core computer-vision pipeline for the Automatic Document & ID Scanner.

Pipeline
--------
    photo -> Canny edges -> contour / 4-corner detection -> homography
          -> warpPerspective -> enhancement (adaptive threshold, etc.)

Everything here is classical OpenCV; no learned models are involved, so each
step can be inspected and explained.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

DETECT_HEIGHT = 500          # detection runs on a downscaled copy for speed/stability
MIN_AREA_FRACTION = 0.07     # a page must cover at least 7% of the frame (swept on the benchmark)
ID_CARD_RATIO = 85.6 / 54.0  # ISO/IEC 7810 ID-1 (credit-card / national-ID size)

USE_CHANNELS = True   # also run Canny per colour channel (helps when page and background have similar brightness)
BLUR_K = 15          # heavier blur for the per-channel pass suppresses background texture
USE_THRESHOLD = False     # Otsu fallback: OFF by default - on the benchmark it never added a correct detection but produced 27 confident-wrong ones on light backgrounds
PAD = 12                  # dark border (px, at detection scale) so pages touching the frame edge still form a closed outline
MAX_AREA_FRACTION = 0.95  # a 'page' covering >95% of the frame is the frame itself; caller falls back to the full frame
MODES = ("color", "gray", "bw", "magic")


@dataclass
class ScanResult:
    scan: np.ndarray                    # final rectified + enhanced image
    corners: Optional[np.ndarray]       # 4x2 corners in ORIGINAL image coords (TL,TR,BR,BL)
    method: str                         # which detection strategy succeeded
    annotated: np.ndarray               # original with the detected quad drawn on it


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def order_points(pts: Sequence) -> np.ndarray:
    """Return the 4 points ordered as top-left, top-right, bottom-right, bottom-left.

    TL has the smallest x+y, BR the largest x+y; TR has the smallest y-x,
    BL the largest y-x.
    """
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    rect = np.zeros((4, 2), dtype="float32")
    rect[0] = pts[np.argmin(s)]   # top-left
    rect[2] = pts[np.argmax(s)]   # bottom-right
    rect[1] = pts[np.argmin(d)]   # top-right
    rect[3] = pts[np.argmax(d)]   # bottom-left
    return rect


def four_point_transform(image: np.ndarray, pts: Sequence,
                         target_size: Optional[tuple] = None):
    """Warp the quadrilateral `pts` to a flat, axis-aligned rectangle.

    The output size is estimated from the lengths of the quad's edges so the
    scan keeps (approximately) the real aspect ratio of the page.
    Returns (warped_image, homography_matrix).
    """
    rect = order_points(pts)
    tl, tr, br, bl = rect
    width = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    height = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    if target_size is not None:
        width, height = target_size
    width, height = max(width, 2), max(height, 2)

    dst = np.array([[0, 0], [width - 1, 0],
                    [width - 1, height - 1], [0, height - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_CUBIC)
    return warped, matrix


# --------------------------------------------------------------------------- #
# Corner detection
# --------------------------------------------------------------------------- #
def _auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Canny with thresholds derived from the median intensity (no manual tuning)."""
    v = float(np.median(gray))
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    return cv2.Canny(gray, lower, upper)


def _quad_from_contour(contour: np.ndarray) -> Optional[np.ndarray]:
    """Approximate a contour by a 4-point polygon (None if that is not possible)."""
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.04, 0.05, 0.07):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype("float32")
    return None


def _best_quad(contours, min_area: float, max_area: float = float('inf')):
    """Pick the largest contour that yields a valid 4-corner polygon."""
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        if cv2.contourArea(c) >= max_area:
            continue                      # the frame itself (or the padding ring), not a page
        if cv2.contourArea(c) < min_area:
            break
        quad = _quad_from_contour(c)
        if quad is not None and min_area <= cv2.contourArea(quad) < max_area:
            return quad
    return None


def find_document_corners(image: np.ndarray):
    """Find the 4 corners of the page / card in `image`.

    Two stages:
      1. plain detection (the page is fully inside the frame);
      2. if nothing is found, retry with a dark border added around the image so
         a page that touches or crosses the frame edge still forms a closed
         outline; corners are then clamped to the frame (best effort).
    Returns (corners_in_original_coords or None, method_name).
    """
    corners, method = _find_corners(image, pad=0)
    if corners is None and PAD:
        corners, method = _find_corners(image, pad=PAD)
        if corners is not None:
            method += "+pad"
    return corners, method


def _find_corners(image: np.ndarray, pad: int):
    """Find the 4 corners of the page / card in `image`.

    Strategies, tried in order:
      1. "canny"      - Canny edges -> closed contours -> 4-point polygon
      2. "threshold"  - Otsu threshold -> contour (OFF by default, see USE_THRESHOLD)
      3. "min-rect"   - minimum-area rotated rectangle of the biggest blob

    Returns (corners_in_original_coords or None, method_name).
    """
    h, w = image.shape[:2]
    scale = DETECT_HEIGHT / float(h)
    small = cv2.resize(image, (int(w * scale), DETECT_HEIGHT), interpolation=cv2.INTER_AREA)
    if pad:
        small = cv2.copyMakeBorder(small, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    inner_area = (small.shape[0] - 2 * pad) * (small.shape[1] - 2 * pad)
    min_area = MIN_AREA_FRACTION * inner_area
    max_area = MAX_AREA_FRACTION * inner_area
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    # 1) Canny-based. Run on every colour channel + gray and OR the results so a
    #    page edge that is invisible in grayscale (similar brightness, different
    #    hue) is still caught.
    edges = _auto_canny(blur)
    if USE_CHANNELS:
        small_blur = cv2.GaussianBlur(small, (BLUR_K, BLUR_K), 0)
        for ch in cv2.split(small_blur):
            edges = cv2.bitwise_or(edges, _auto_canny(ch))
    # Close small gaps in the outline. Dilating pushes the contour outward by
    # the kernel radius, so erode back by the same amount to remove that bias.
    tight = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, tight, iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    edges = cv2.erode(edges, tight, iterations=2)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    quad = _best_quad(cnts, min_area, max_area)
    method = "canny"

    # 2) Threshold-based
    all_cnts = list(cnts)
    if quad is None and USE_THRESHOLD:
        _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        t_cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        all_cnts += list(t_cnts)
        quad = _best_quad(t_cnts, min_area, max_area)
        method = "threshold"

    # 3) Minimum-area rectangle of the largest blob
    if quad is None and all_cnts:
        candidates = [c for c in all_cnts if cv2.contourArea(c) < max_area]
        biggest = max(candidates, key=cv2.contourArea) if candidates else None
        if biggest is not None and cv2.contourArea(biggest) >= min_area:
            quad = cv2.boxPoints(cv2.minAreaRect(biggest)).astype("float32")
            method = "min-rect"

    if quad is None:
        return None, "none"
    corners = order_points((quad - pad) / scale)
    # a page cut off by the frame yields corners just outside it: clamp them in
    corners[:, 0] = np.clip(corners[:, 0], 0, w - 1)
    corners[:, 1] = np.clip(corners[:, 1], 0, h - 1)
    return corners, method


def select_corners_manually(image: np.ndarray) -> Optional[np.ndarray]:
    """Let the user click the 4 corners (fallback when auto-detection fails).

    Controls: left-click x4, R = reset, Enter = confirm, Esc = skip.
    """
    h, w = image.shape[:2]
    scale = min(1.0, 900.0 / max(h, w))
    view = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    points: list = []
    win = "Click the 4 corners | Enter=OK  R=reset  Esc=skip"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x / scale, y / scale))

    try:
        cv2.namedWindow(win)
        cv2.setMouseCallback(win, on_mouse)
        while True:
            canvas = view.copy()
            for p in points:
                cv2.circle(canvas, (int(p[0] * scale), int(p[1] * scale)), 6, (0, 0, 255), -1)
            if len(points) == 4:
                poly = np.array([[int(x * scale), int(y * scale)] for x, y in order_points(points)])
                cv2.polylines(canvas, [poly], True, (0, 255, 0), 2)
            cv2.imshow(win, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key == 27:
                result = None
                break
            if key in (ord("r"), ord("R")):
                points.clear()
            if key in (13, 10) and len(points) == 4:
                result = order_points(points)
                break
        cv2.destroyWindow(win)
        return result
    except cv2.error:
        print("  ! No GUI available for manual corner selection (headless OpenCV?).")
        return None


# --------------------------------------------------------------------------- #
# Enhancement
# --------------------------------------------------------------------------- #
def enhance(image: np.ndarray, mode: str = "magic") -> np.ndarray:
    """Give the rectified page a clean 'scanned' look.

    color : keep the colours as-is
    gray  : grayscale
    bw    : pure black & white via adaptive (local) thresholding
    magic : flatten uneven lighting/shadows (divide by estimated background),
            keeps a natural grayscale look - usually the best for photos
    """
    if mode == "color":
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if mode == "gray":
        return gray
    if mode == "bw":
        block = max(15, (min(gray.shape) // 30) | 1)  # odd, scales with resolution
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, block, 10)
    if mode == "magic":
        k = max(7, (min(gray.shape) // 40) | 1)
        background = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), k)
        flat = cv2.divide(gray, background, scale=255)
        return cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX)
    raise ValueError(f"Unknown mode '{mode}'. Choose from {MODES}.")


# --------------------------------------------------------------------------- #
# End-to-end
# --------------------------------------------------------------------------- #
def process_image(image: np.ndarray, mode: str = "magic", id_card: bool = False,
                  corners: Optional[np.ndarray] = None) -> ScanResult:
    """Run the full pipeline on one BGR image.

    If `corners` is given (e.g. from manual selection) detection is skipped.
    If no page is found, the whole frame is used so the caller still gets output.
    """
    method = "manual" if corners is not None else None
    if corners is None:
        corners, method = find_document_corners(image)

    annotated = image.copy()
    if corners is None:
        h, w = image.shape[:2]
        quad = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    else:
        quad = corners
        thickness = max(3, image.shape[1] // 250)
        cv2.polylines(annotated, [quad.astype(np.int32)], True, (0, 255, 0), thickness)
        for p in quad:
            cv2.circle(annotated, tuple(int(v) for v in p), thickness * 3, (0, 0, 255), -1)

    target = None
    if id_card:  # force the real ID-1 aspect ratio so the card is not stretched
        probe, _ = four_point_transform(image, quad)
        hh, ww = probe.shape[:2]
        target = (ww, int(round(ww / ID_CARD_RATIO))) if ww >= hh else (int(round(hh / ID_CARD_RATIO)), hh)

    warped, _ = four_point_transform(image, quad, target_size=target)
    return ScanResult(scan=enhance(warped, mode), corners=corners, method=method, annotated=annotated)


# --------------------------------------------------------------------------- #
# PDF export
# --------------------------------------------------------------------------- #
def save_pdf(image_paths: Sequence[str], pdf_path: str,
             searchable: bool = False, lang: str = "eng") -> None:
    """Combine scans into one PDF.

    searchable=True runs Tesseract OCR per page and embeds an invisible text
    layer (needs `pytesseract`, `pypdf` and the Tesseract binary; use
    lang="ara+eng" for Arabic + English).
    """
    from PIL import Image

    if not searchable:
        pages = [Image.open(p).convert("RGB") for p in image_paths]
        pages[0].save(pdf_path, save_all=True, append_images=pages[1:], resolution=150.0)
        return

    import io
    import pytesseract
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    for p in image_paths:
        pdf_bytes = pytesseract.image_to_pdf_or_hocr(Image.open(p), extension="pdf", lang=lang)
        for page in PdfReader(io.BytesIO(pdf_bytes)).pages:
            writer.add_page(page)
    with open(pdf_path, "wb") as f:
        writer.write(f)
