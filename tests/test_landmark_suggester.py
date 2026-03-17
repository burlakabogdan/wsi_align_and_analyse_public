from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from wsi_align_and_analyse.logic.config_loader import SuggestPointsConfig
from wsi_align_and_analyse.logic.landmark_suggester import (
    SuggestedLandmark,
    SuggestedLandmarkSet,
    _MatchedCandidate,
    _PassResult,
    _spatially_thin,
    suggest_landmark_sets,
    suggest_landmarks,
)
import wsi_align_and_analyse.logic.landmark_suggester as suggester_module


class _ImporterStub:
    def __init__(self, path):
        self.level_dimensions = [(512, 512)]

    def open(self):
        return None



def _make_feature_images() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ref = np.zeros((512, 512, 3), dtype=np.uint8)
    for idx, x in enumerate(range(60, 460, 70)):
        cv2.circle(ref, (x, 80 + (idx % 3) * 90), 18, (255, 255, 255), -1)
        cv2.rectangle(ref, (x - 25, 260 + (idx % 2) * 70), (x + 20, 300 + (idx % 2) * 70), (180, 220, 255), -1)
        cv2.putText(ref, f"{idx}", (x - 10, 430 - (idx % 3) * 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    forward = cv2.getRotationMatrix2D((256, 256), 4.0, 1.0)
    forward[:, 2] += (18.0, -14.0)
    moving = cv2.warpAffine(ref, forward, (512, 512))
    inverse = cv2.invertAffineTransform(forward)
    return ref, moving, inverse



def _patch_external_dependencies(monkeypatch: pytest.MonkeyPatch, ref: np.ndarray, mov: np.ndarray) -> None:
    monkeypatch.setattr(suggester_module, "WSIImporter", _ImporterStub)
    monkeypatch.setattr(
        suggester_module.ThumbnailLoader,
        "get",
        staticmethod(lambda path, size: ref.copy() if "ref" in str(path) else mov.copy()),
    )
    monkeypatch.setattr(suggester_module, "get_tissue_mask", lambda path, img, cache_dir=None: np.ones(img.shape[:2], dtype=np.uint8))



def test_suggest_landmarks_returns_raw_fullres_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    ref, mov, inverse = _make_feature_images()
    _patch_external_dependencies(monkeypatch, ref, mov)

    summary: dict[str, object] = {}
    suggestions = suggest_landmarks(
        "ref.svs",
        "mov.svs",
        initial_affine_fullres=inverse,
        suggest_cfg=SuggestPointsConfig(
            detector="ORB",
            thumb_size=512,
            retry_thumb_size=1024,
            max_features=4000,
            target_count=6,
            min_spacing_px=48,
            min_inliers=4,
            ransac_thresh=5.0,
            ransac_iters=2000,
            ncc_min_score=0.15,
        ),
        knn_ratio=0.85,
        summary=summary,
    )

    assert suggestions
    assert summary["final_suggested_points"] == len(suggestions)
    assert summary["ransac_inliers"] >= 4
    assert all(isinstance(item, SuggestedLandmark) for item in suggestions)
    assert all(item.detector_name == "ORB" for item in suggestions)
    assert all(0.0 <= item.mov_xy_fullres[0] <= 512.0 for item in suggestions)
    assert all(0.0 <= item.mov_xy_fullres[1] <= 512.0 for item in suggestions)



def test_spatial_thinning_skips_nearby_candidates_and_existing_confirmed_points() -> None:
    candidates = [
        _MatchedCandidate(np.array([10.0, 10.0]), np.array([12.0, 12.0]), 1.0, True),
        _MatchedCandidate(np.array([20.0, 20.0]), np.array([22.0, 22.0]), 2.0, True),
        _MatchedCandidate(np.array([200.0, 200.0]), np.array([202.0, 202.0]), 3.0, True),
    ]

    selected = _spatially_thin(
        candidates,
        detector_used="ORB",
        target_count=10,
        min_spacing_px=30.0,
        confirmed_ref_pts=[(15.0, 15.0)],
        confirmed_mov_pts=[(17.0, 17.0)],
        ref_scale=(1.0, 1.0),
        mov_scale=(1.0, 1.0),
    )

    assert len(selected) == 1
    assert selected[0].ref_xy_fullres == (200.0, 200.0)



def test_suggest_landmarks_retry_uses_better_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    primary = _PassResult([], "ORB", 10, 2, 0.0, False, "weak primary", 8192)
    retry = _PassResult(
        [SuggestedLandmark((1.0, 1.0), (2.0, 2.0), "ORB", 0.5, 0.7, True, True)],
        "ORB",
        15,
        8,
        0.7,
        False,
        "",
        16000,
    )
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(kwargs["thumb_size"])
        return primary if len(calls) == 1 else retry

    monkeypatch.setattr(suggester_module, "_run_single_pass", fake_run)

    summary: dict[str, object] = {}
    suggestions = suggest_landmarks(
        "ref.svs",
        "mov.svs",
        suggest_cfg=SuggestPointsConfig(min_inliers=8),
        summary=summary,
    )

    assert calls == [8192, 16000]
    assert len(suggestions) == 1
    assert suggestions[0].ncc_score == 0.7
    assert summary["retry_used"] is True
    assert summary["working_thumb_size"] == 16000



def test_suggest_landmarks_reports_status_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    primary = _PassResult([], "ORB", 10, 2, 0.0, False, "weak primary", 8192)
    retry = _PassResult(
        [SuggestedLandmark((1.0, 1.0), (2.0, 2.0), "ORB", 0.5, 0.7, True, True)],
        "ORB",
        15,
        8,
        0.7,
        False,
        "",
        16000,
    )
    messages = []
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(kwargs["thumb_size"])
        status_cb = kwargs.get("status_cb")
        if status_cb is not None:
            status_cb(f"pass {kwargs['thumb_size']}")
        return primary if len(calls) == 1 else retry

    monkeypatch.setattr(suggester_module, "_run_single_pass", fake_run)

    suggest_landmarks(
        "ref.svs",
        "mov.svs",
        suggest_cfg=SuggestPointsConfig(min_inliers=8),
        status_cb=messages.append,
    )

    assert calls == [8192, 16000]
    assert messages[0] == "Running suggest-points primary pass?"
    assert "pass 8192" in messages
    assert "Primary pass was weak, retrying with a larger thumbnail?" in messages
    assert "pass 16000" in messages



def test_suggest_landmarks_survives_ncc_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    ref, mov, inverse = _make_feature_images()
    _patch_external_dependencies(monkeypatch, ref, mov)
    monkeypatch.setattr(
        suggester_module.SmartLandmarkAligner,
        "refine_landmarks_ncc",
        staticmethod(lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("ncc failed"))),
    )

    suggestions = suggest_landmarks(
        "ref.svs",
        "mov.svs",
        initial_affine_fullres=inverse,
        suggest_cfg=SuggestPointsConfig(
            detector="ORB",
            thumb_size=512,
            retry_thumb_size=1024,
            max_features=4000,
            target_count=4,
            min_spacing_px=48,
            min_inliers=4,
            ransac_thresh=5.0,
            ransac_iters=2000,
            ncc_min_score=0.15,
        ),
        knn_ratio=0.85,
    )

    assert suggestions
    assert all(item.ncc_score == 0.0 for item in suggestions)
    assert all(item.ncc_refined is False for item in suggestions)


def test_choose_detector_rejects_unsupported_name() -> None:
    with pytest.raises(ValueError, match="Unsupported suggest-points detector"):
        suggester_module._choose_detector("BRISK", 1000)


def test_ensure_affine_matrix_rejects_invalid_shape() -> None:
    with pytest.raises(ValueError, match="Expected 2x3 or 3x3 affine matrix"):
        suggester_module._ensure_affine_matrix(np.zeros((4, 4), dtype=np.float64))


def test_sanitize_mask_resizes_and_drops_empty() -> None:
    resized = suggester_module._sanitize_mask(np.array([[1, 0], [0, 1]], dtype=np.uint8), (4, 4))
    assert resized is not None
    assert resized.shape == (4, 4)

    empty = suggester_module._sanitize_mask(np.zeros((2, 2), dtype=np.uint8), (2, 2))
    assert empty is None


def test_knn_good_matches_falls_back_to_bfmatcher(monkeypatch: pytest.MonkeyPatch) -> None:
    class FailingMatcher:
        def knnMatch(self, des_ref, des_mov, k):
            raise cv2.error("matcher", "knnMatch", "boom")

    class FakeBFMatcher:
        def __init__(self, norm_type, crossCheck=False) -> None:
            self.norm_type = norm_type

        def knnMatch(self, des_ref, des_mov, k):
            return [[cv2.DMatch(_queryIdx=0, _trainIdx=0, _distance=1.0), cv2.DMatch(_queryIdx=0, _trainIdx=1, _distance=4.0)]]

    monkeypatch.setattr(cv2, "BFMatcher", FakeBFMatcher)

    good = suggester_module._knn_good_matches(
        FailingMatcher(),
        np.array([[1, 2, 3]], dtype=np.uint8),
        np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8),
        0.8,
    )

    assert len(good) == 1
    assert good[0].distance == 1.0


def test_run_single_pass_returns_reason_when_no_features(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDetector:
        def detectAndCompute(self, gray, mask):
            return [], None

    monkeypatch.setattr(suggester_module.ThumbnailLoader, "get", staticmethod(lambda path, size: np.zeros((32, 32, 3), dtype=np.uint8)))
    monkeypatch.setattr(suggester_module, "_load_full_size", lambda path: (32, 32))
    monkeypatch.setattr(suggester_module, "get_tissue_mask", lambda path, img, cache_dir=None: np.ones(img.shape[:2], dtype=np.uint8))
    monkeypatch.setattr(suggester_module, "_choose_detector", lambda detector_name, max_features: (FakeDetector(), cv2.NORM_HAMMING, "ORB"))

    result = suggester_module._run_single_pass(
        "ref.svs",
        "mov.svs",
        thumb_size=32,
        initial_affine_fullres=None,
        confirmed_ref_pts=(),
        confirmed_mov_pts=(),
        suggest_cfg=SuggestPointsConfig(),
        knn_ratio=0.8,
        ref_cache_dir=None,
        mov_cache_dir=None,
    )

    assert result.suggestions == []
    assert result.reason == "No features were detected in the overlap region."


def test_suggest_landmarks_retry_keeps_primary_when_primary_is_better(monkeypatch: pytest.MonkeyPatch) -> None:
    primary = _PassResult(
        [SuggestedLandmark((1.0, 1.0), (2.0, 2.0), "ORB", 0.5, 0.9, True, True)],
        "ORB",
        20,
        1,
        0.9,
        False,
        "",
        8192,
    )
    retry = _PassResult([], "ORB", 10, 0, 0.0, False, "still weak", 16000)
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(kwargs["thumb_size"])
        return primary if len(calls) == 1 else retry

    monkeypatch.setattr(suggester_module, "_run_single_pass", fake_run)

    summary: dict[str, object] = {}
    suggestions = suggest_landmarks(
        "ref.svs",
        "mov.svs",
        suggest_cfg=SuggestPointsConfig(min_inliers=4, thumb_size=8192, retry_thumb_size=16000),
        summary=summary,
    )

    assert calls == [8192, 16000]
    assert suggestions == primary.suggestions
    assert summary["working_thumb_size"] == 8192


def test_suggest_landmark_sets_summary_when_no_sets_are_produced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(suggester_module, "suggest_landmarks", lambda *args, **kwargs: [])

    summary: dict[str, object] = {}
    sets = suggest_landmark_sets("ref.svs", "mov.svs", suggest_cfg=SuggestPointsConfig(), summary=summary)

    assert sets == []
    assert summary["generated_sets"] == 0
    assert summary["reason"] == "No suggestion set produced usable landmark points."


def test_compute_loo_tre_stats_uses_in_sample_for_three_points() -> None:
    suggestions = [
        SuggestedLandmark((10.0, 10.0), (12.0, 12.0), "ORB", 1.0, 0.8, True, True),
        SuggestedLandmark((110.0, 10.0), (112.0, 12.0), "ORB", 1.0, 0.8, True, True),
        SuggestedLandmark((10.0, 110.0), (12.0, 112.0), "ORB", 1.0, 0.8, True, True),
    ]

    mean_loo, p90_loo, dists = suggester_module._compute_loo_tre_stats(suggestions, regularization=0.0)

    assert mean_loo is not None
    assert p90_loo is not None
    assert len(dists) == 3
    assert max(dists) < 1e-6


def test_suggest_landmark_sets_ranks_by_tre_and_deduplicates(monkeypatch: pytest.MonkeyPatch) -> None:
    def _mk(seed: float) -> list[SuggestedLandmark]:
        return [
            SuggestedLandmark((seed + 0.0, seed + 0.0), (seed + 2.0, seed + 1.0), "ORB", 1.0, 0.7, True, True),
            SuggestedLandmark((seed + 40.0, seed + 0.0), (seed + 42.0, seed + 1.0), "ORB", 1.1, 0.6, True, True),
            SuggestedLandmark((seed + 0.0, seed + 40.0), (seed + 2.0, seed + 41.0), "ORB", 1.2, 0.5, True, True),
            SuggestedLandmark((seed + 30.0, seed + 30.0), (seed + 32.0, seed + 31.0), "ORB", 1.3, 0.4, True, True),
        ]

    balanced = _mk(20.0)
    high_recall = _mk(10.0)
    large_context = _mk(30.0)
    orb_duplicate = _mk(30.0)

    calls: list[int] = []

    def fake_suggest(*args, **kwargs):
        call_id = len(calls)
        calls.append(call_id)
        summary = kwargs["summary"]
        if call_id == 0:  # Balanced
            summary.update(detector_used="AUTO", matched_features=20, ransac_inliers=10, mean_ncc=0.60, working_thumb_size=1000)
            return balanced
        if call_id == 1:  # High Precision
            summary.update(reason="too strict")
            return []
        if call_id == 2:  # High Recall
            summary.update(detector_used="AUTO", matched_features=30, ransac_inliers=14, mean_ncc=0.55, working_thumb_size=1000)
            return high_recall
        if call_id == 3:  # Large Context
            summary.update(detector_used="AUTO", matched_features=25, ransac_inliers=11, mean_ncc=0.58, working_thumb_size=1350)
            return large_context
        if call_id == 4:  # ORB duplicate
            summary.update(detector_used="ORB", matched_features=26, ransac_inliers=12, mean_ncc=0.57, working_thumb_size=1000)
            return orb_duplicate
        raise RuntimeError("SIFT unavailable")

    monkeypatch.setattr(suggester_module, "suggest_landmarks", fake_suggest)
    monkeypatch.setattr(
        suggester_module,
        "_compute_loo_tre_stats",
        lambda suggestions, *, regularization: (
            float(suggestions[0].ref_xy_fullres[0]),
            float(suggestions[0].ref_xy_fullres[0]) + 3.0,
            [float(suggestions[0].ref_xy_fullres[0])],
        ),
    )

    summary: dict[str, object] = {}
    sets = suggest_landmark_sets(
        "ref.svs",
        "mov.svs",
        suggest_cfg=SuggestPointsConfig(
            detector="AUTO",
            thumb_size=1000,
            retry_thumb_size=1500,
            max_features=1000,
            target_count=4,
            min_spacing_px=100,
            min_inliers=3,
            ransac_thresh=4.0,
            ransac_iters=500,
            ncc_min_score=0.20,
        ),
        knn_ratio=0.80,
        summary=summary,
    )

    assert len(calls) == 6
    assert all(isinstance(item, SuggestedLandmarkSet) for item in sets)
    assert len(sets) == 3
    assert [item.name for item in sets] == ["High Recall", "Balanced", "Large Context"]
    assert summary["generated_sets"] == 3
    assert summary["attempted_presets"] == 6
    assert summary["best_set_name"] == "High Recall"
    failed_presets = summary.get("failed_presets", [])
    assert isinstance(failed_presets, list)
    assert len(failed_presets) == 2
