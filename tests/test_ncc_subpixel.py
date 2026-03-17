from __future__ import annotations

import cv2
import numpy as np
import pytest

from wsi_align_and_analyse.logic.aligners.grid_ncc_suggester import GridNccSuggester
from wsi_align_and_analyse.logic.aligners.ncc_utils import subpixel_peak_offset
from wsi_align_and_analyse.logic.aligners.smart_landmark_aligner import SmartLandmarkAligner


def _synthetic_pair(shift_x: float = 2.4, shift_y: float = -1.7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(123)
    base = rng.normal(110.0, 35.0, (256, 256)).astype(np.float32)
    cv2.circle(base, (128, 128), 22, 240.0, thickness=-1)
    cv2.line(base, (70, 180), (190, 40), 200.0, thickness=4)
    base = cv2.GaussianBlur(base, (0, 0), 1.2)
    M = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32)
    shifted = cv2.warpAffine(base, M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return base.astype(np.uint8), shifted.astype(np.uint8), np.array([128.0 + shift_x, 128.0 + shift_y])


def test_subpixel_peak_offset_returns_fractional_peak() -> None:
    result = np.array(
        [
            [0.1, 0.2, 0.1],
            [0.3, 1.0, 0.7],
            [0.2, 0.6, 0.4],
        ],
        dtype=np.float32,
    )

    dx, dy = subpixel_peak_offset(result, (1, 1))

    assert 0.19 < dx < 0.5
    assert 0.1 < dy < 0.4


def test_subpixel_peak_offset_returns_zero_on_border() -> None:
    result = np.ones((3, 3), dtype=np.float32)
    assert subpixel_peak_offset(result, (0, 1)) == (0.0, 0.0)


def test_smart_landmark_refine_returns_fractional_coordinate() -> None:
    ref_img, mov_img, expected = _synthetic_pair()
    refined_src, _refined_dst, scores, accepted = SmartLandmarkAligner.refine_landmarks_ncc(
        ref_img,
        mov_img,
        src_pts=np.array([[128.0, 128.0]], dtype=np.float64),
        dst_pts=np.array([[128.0, 128.0]], dtype=np.float64),
        mov_scale=(1.0, 1.0),
        ref_scale=(1.0, 1.0),
        min_score=0.05,
    )

    assert accepted.tolist() == [True]
    assert scores[0] > 0.05
    assert abs(refined_src[0, 0] - round(refined_src[0, 0])) > 1e-3 or abs(refined_src[0, 1] - round(refined_src[0, 1])) > 1e-3
    assert np.linalg.norm(refined_src[0] - expected) < 0.75


def test_grid_ncc_batch_returns_fractional_coordinate() -> None:
    ref_img, mov_img, expected = _synthetic_pair(shift_x=2.35, shift_y=-1.45)
    refined_src, scores, accepted = GridNccSuggester._ncc_match_batch(
        ref_img,
        mov_img,
        src_pts=np.array([[128.0, 128.0]], dtype=np.float64),
        dst_pts=np.array([[128.0, 128.0]], dtype=np.float64),
        mov_scale=(1.0, 1.0),
        ref_scale=(1.0, 1.0),
        ncc_min_score=0.05,
        progress_cb=None,
    )

    assert accepted.tolist() == [True]
    assert scores[0] > 0.05
    assert abs(refined_src[0, 0] - round(refined_src[0, 0])) > 1e-3 or abs(refined_src[0, 1] - round(refined_src[0, 1])) > 1e-3
    assert np.linalg.norm(refined_src[0] - expected) < 0.75


def test_smart_landmark_refine_uses_fullres_tile_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    ref_img, mov_img, _expected = _synthetic_pair()
    calls: list[tuple[str, tuple[int, int], int, tuple[int, int]]] = []

    class _FakeImporter:
        def __init__(self, path, lazy=True):
            self.path = str(path)

        def open(self):
            return None

        def close(self):
            return None

        def read_region(self, location, level, size):
            calls.append((self.path, location, level, size))
            src = ref_img if "ref" in self.path else mov_img
            x, y = location
            w, h = size
            out = np.zeros((h, w), dtype=src.dtype)
            x0 = max(0, x)
            y0 = max(0, y)
            x1 = min(src.shape[1], x + w)
            y1 = min(src.shape[0], y + h)
            if x1 > x0 and y1 > y0:
                out[(y0 - y):(y1 - y), (x0 - x):(x1 - x)] = src[y0:y1, x0:x1]
            return out

    monkeypatch.setattr(
        "wsi_align_and_analyse.wsi.importer.WSIImporter",
        _FakeImporter,
        raising=False,
    )

    refined_src, _refined_dst, scores, accepted = SmartLandmarkAligner.refine_landmarks_ncc(
        ref_img,
        mov_img,
        src_pts=np.array([[128.0, 128.0]], dtype=np.float64),
        dst_pts=np.array([[128.0, 128.0]], dtype=np.float64),
        mov_scale=(1.0, 1.0),
        ref_scale=(1.0, 1.0),
        min_score=0.05,
        ref_wsi_path="ref.vsi",
        mov_wsi_path="mov.vsi",
    )

    assert accepted.tolist() == [True]
    assert scores[0] > 0.05
    assert len(calls) >= 2
