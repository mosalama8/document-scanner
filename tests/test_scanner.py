import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scanner import (ID_CARD_RATIO, enhance, find_document_corners,  # noqa: E402
                         four_point_transform, order_points, process_image)

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


def test_order_points_any_permutation():
    quad = np.array([[10, 10], [200, 20], [210, 300], [5, 290]], dtype="float32")
    expected = order_points(quad)
    for perm in ([2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
        assert np.allclose(order_points(quad[perm]), expected)
    assert np.allclose(expected[0], [10, 10])      # top-left
    assert np.allclose(expected[2], [210, 300])    # bottom-right


def test_four_point_transform_flattens_a_known_quad():
    img = np.zeros((400, 400, 3), np.uint8)
    quad = np.array([[50, 60], [300, 40], [330, 350], [20, 320]], dtype="float32")
    cv2.fillPoly(img, [quad.astype(np.int32)], (255, 255, 255))
    warped, _ = four_point_transform(img, quad)
    inner = warped[5:-5, 5:-5]
    assert inner.mean() > 245  # almost entirely white once flattened


def test_corner_detection_matches_ground_truth():
    truth = json.loads((SAMPLES / "ground_truth.json").read_text())
    for name, quad in truth.items():
        img = cv2.imread(str(SAMPLES / f"{name}.jpg"))
        corners, method = find_document_corners(img)
        assert corners is not None, name
        err = np.linalg.norm(corners - order_points(quad), axis=1).mean()
        assert err < 12, f"{name}: mean corner error {err:.1f}px"


def test_id_mode_enforces_card_aspect_ratio():
    img = cv2.imread(str(SAMPLES / "id_card_angle.jpg"))
    res = process_image(img, mode="color", id_card=True)
    h, w = res.scan.shape[:2]
    assert abs(w / h - ID_CARD_RATIO) < 0.02


def test_all_enhance_modes_return_same_size():
    img = cv2.imread(str(SAMPLES / "doc_angle_mild.jpg"))
    for mode in ("color", "gray", "bw", "magic"):
        assert enhance(img, mode).shape[:2] == img.shape[:2]


def test_blank_frame_never_yields_a_spurious_small_page():
    blank = np.full((600, 800, 3), 120, np.uint8)
    res = process_image(blank)
    assert res.scan.size > 0
    if res.corners is not None:  # a "page" on a blank frame can only be the whole frame
        area = cv2.contourArea(res.corners.astype("float32"))
        assert area > 0.9 * 600 * 800
