from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence
import logging

import cv2  # type: ignore
import numpy as np

from .aligners.smart_landmark_aligner import SmartLandmarkAligner
from .config_loader import SuggestPointsConfig, get_config
from .thumbnail_loader import ThumbnailLoader
from .tissue_mask_cache import get_tissue_mask
from ..wsi.importer import WSIImporter

log = logging.getLogger(__name__)


@dataclass
class SuggestedLandmark:
    ref_xy_fullres: tuple[float, float]
    mov_xy_fullres: tuple[float, float]
    detector_name: str
    match_distance: float
    ncc_score: float
    ncc_refined: bool
    inlier: bool


@dataclass
class SuggestedLandmarkSet:
    name: str
    suggestions: list[SuggestedLandmark]
    detector_name: str
    matched_features: int
    ransac_inliers: int
    mean_ncc: float
    tre_loo_mean: float | None
    tre_loo_p90: float | None
    tre_loo_dists: list[float] = field(default_factory=list)
    working_thumb_size: int = 0
    retry_used: bool = False
    reason: str = ""
    config_overrides: dict[str, Any] = field(default_factory=dict)


@dataclass
class _MatchedCandidate:
    ref_xy_thumb: np.ndarray
    mov_xy_thumb_raw: np.ndarray
    match_distance: float
    inlier: bool


@dataclass
class _PassResult:
    suggestions: list[SuggestedLandmark]
    detector_used: str
    matched_features: int
    inliers: int
    mean_ncc: float
    retry_used: bool
    reason: str
    working_thumb_size: int


__all__ = ["SuggestedLandmark", "SuggestedLandmarkSet", "suggest_landmarks", "suggest_landmark_sets"]


def _emit_status(status_cb: Callable[[str], None] | None, text: str) -> None:
    if status_cb is None:
        return
    status_cb(text)


def _load_full_size(path: str | Path) -> tuple[int, int]:
    importer = WSIImporter(path)
    importer.open()
    try:
        return tuple(map(int, importer.level_dimensions[0]))
    finally:
        close = getattr(importer, "close", None)
        if callable(close):
            close()


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def _sanitize_mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray | None:
    if mask is None:
        return None
    clean = (np.asarray(mask) > 0).astype(np.uint8) * 255
    if clean.shape != shape:
        clean = cv2.resize(clean, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    if np.count_nonzero(clean) == 0:
        return None
    return clean


def _choose_detector(detector_name: str, max_features: int) -> tuple[cv2.Feature2D, int, str]:
    detector_key = detector_name.upper()
    if detector_key == "AUTO":
        detector_key = "SIFT" if hasattr(cv2, "SIFT_create") else "ORB"

    if detector_key == "SIFT":
        if not hasattr(cv2, "SIFT_create"):
            raise RuntimeError("SIFT detector is not available in this OpenCV build.")
        return cv2.SIFT_create(nfeatures=max_features), cv2.NORM_L2, "SIFT"

    if detector_key == "ORB":
        return cv2.ORB_create(nfeatures=max_features, fastThreshold=5), cv2.NORM_HAMMING, "ORB"

    raise ValueError(f"Unsupported suggest-points detector: {detector_name}")


def _build_matcher(norm_type: int):
    if norm_type == cv2.NORM_L2:
        index_params = dict(algorithm=1, trees=5)
        return cv2.FlannBasedMatcher(index_params, dict(checks=32))
    index_params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)
    return cv2.FlannBasedMatcher(index_params, dict(checks=32))


def _ensure_affine_matrix(matrix: np.ndarray | None) -> np.ndarray | None:
    if matrix is None:
        return None
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.shape == (2, 3):
        return np.vstack([arr, [0.0, 0.0, 1.0]])
    if arr.shape == (3, 3):
        return arr
    raise ValueError(f"Expected 2x3 or 3x3 affine matrix, got {arr.shape}")


def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.copy()
    homo = np.c_[points, np.ones(len(points), dtype=np.float64)]
    mapped = (matrix @ homo.T).T
    return mapped[:, :2]


def _scale_matrix(scale_x: float, scale_y: float) -> np.ndarray:
    return np.array(
        [[1.0 / float(scale_x), 0.0, 0.0], [0.0, 1.0 / float(scale_y), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _inverse_affine(matrix: np.ndarray | None) -> np.ndarray | None:
    if matrix is None:
        return None
    return np.linalg.inv(matrix)


def _knn_good_matches(matcher, des_ref: np.ndarray, des_mov: np.ndarray, ratio: float):
    try:
        knn = matcher.knnMatch(des_ref, des_mov, k=2)
    except cv2.error:
        norm_type = cv2.NORM_L2 if des_ref.dtype == np.float32 else cv2.NORM_HAMMING
        matcher = cv2.BFMatcher(norm_type, crossCheck=False)
        knn = matcher.knnMatch(des_ref, des_mov, k=2)

    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def _distance(point: tuple[float, float], others: Iterable[tuple[float, float]]) -> float:
    px, py = point
    distances = [float(np.hypot(px - ox, py - oy)) for ox, oy in others]
    return min(distances) if distances else float("inf")


def _spatially_thin(
    candidates: list[_MatchedCandidate],
    *,
    detector_used: str,
    target_count: int,
    min_spacing_px: float,
    confirmed_ref_pts: Sequence[tuple[float, float]],
    confirmed_mov_pts: Sequence[tuple[float, float]],
    ref_scale: tuple[float, float],
    mov_scale: tuple[float, float],
) -> list[SuggestedLandmark]:
    selected: list[SuggestedLandmark] = []
    selected_ref: list[tuple[float, float]] = []
    selected_mov: list[tuple[float, float]] = []

    for candidate in sorted(candidates, key=lambda item: float(item.match_distance)):
        ref_full = (
            float(candidate.ref_xy_thumb[0] * ref_scale[0]),
            float(candidate.ref_xy_thumb[1] * ref_scale[1]),
        )
        mov_full = (
            float(candidate.mov_xy_thumb_raw[0] * mov_scale[0]),
            float(candidate.mov_xy_thumb_raw[1] * mov_scale[1]),
        )

        if _distance(ref_full, confirmed_ref_pts) < min_spacing_px:
            continue
        if _distance(mov_full, confirmed_mov_pts) < min_spacing_px:
            continue
        if _distance(ref_full, selected_ref) < min_spacing_px:
            continue
        if _distance(mov_full, selected_mov) < min_spacing_px:
            continue

        selected.append(
            SuggestedLandmark(
                ref_xy_fullres=ref_full,
                mov_xy_fullres=mov_full,
                detector_name=detector_used,
                match_distance=float(candidate.match_distance),
                ncc_score=0.0,
                ncc_refined=False,
                inlier=bool(candidate.inlier),
            )
        )
        selected_ref.append(ref_full)
        selected_mov.append(mov_full)
        if len(selected) >= target_count:
            break

    return selected


def _run_single_pass(
    ref_wsi_path: str | Path,
    mov_wsi_path: str | Path,
    *,
    thumb_size: int,
    initial_affine_fullres: np.ndarray | None,
    confirmed_ref_pts: Sequence[tuple[float, float]],
    confirmed_mov_pts: Sequence[tuple[float, float]],
    suggest_cfg: SuggestPointsConfig,
    knn_ratio: float,
    ref_cache_dir: Path | None,
    mov_cache_dir: Path | None,
    status_cb: Callable[[str], None] | None = None,
) -> _PassResult:
    _emit_status(status_cb, f"Loading {thumb_size}px thumbnails?")
    ref_img = ThumbnailLoader.get(ref_wsi_path, size=int(thumb_size))
    mov_img_raw = ThumbnailLoader.get(mov_wsi_path, size=int(thumb_size))

    ref_full_w, ref_full_h = _load_full_size(ref_wsi_path)
    mov_full_w, mov_full_h = _load_full_size(mov_wsi_path)
    ref_scale = (ref_full_w / ref_img.shape[1], ref_full_h / ref_img.shape[0])
    mov_scale = (mov_full_w / mov_img_raw.shape[1], mov_full_h / mov_img_raw.shape[0])

    _emit_status(status_cb, "Computing tissue masks?")
    ref_mask = _sanitize_mask(get_tissue_mask(ref_wsi_path, ref_img, cache_dir=ref_cache_dir), ref_img.shape[:2])
    mov_mask_raw = _sanitize_mask(get_tissue_mask(mov_wsi_path, mov_img_raw, cache_dir=mov_cache_dir), mov_img_raw.shape[:2])

    mov_img_for_detection = mov_img_raw
    mov_mask_for_detection = mov_mask_raw
    inv_prewarp = None

    affine_full = _ensure_affine_matrix(initial_affine_fullres)
    if affine_full is not None:
        _emit_status(status_cb, "Applying saved rough alignment prior?")
        ref_scale_m = _scale_matrix(*ref_scale)
        mov_scale_m = _scale_matrix(*mov_scale)
        thumb_affine = ref_scale_m @ affine_full @ np.linalg.inv(mov_scale_m)
        inv_prewarp = _inverse_affine(thumb_affine)
        mov_img_for_detection = cv2.warpAffine(
            mov_img_raw,
            thumb_affine[:2],
            (ref_img.shape[1], ref_img.shape[0]),
            flags=cv2.INTER_LINEAR,
        )
        if mov_mask_raw is not None:
            mov_mask_for_detection = cv2.warpAffine(
                mov_mask_raw,
                thumb_affine[:2],
                (ref_img.shape[1], ref_img.shape[0]),
                flags=cv2.INTER_NEAREST,
            )

    _emit_status(status_cb, "Detecting local features?")
    detector, norm_type, detector_used = _choose_detector(suggest_cfg.detector, suggest_cfg.max_features)
    ref_gray = _to_gray(ref_img)
    mov_gray = _to_gray(mov_img_for_detection)

    kp_ref, des_ref = detector.detectAndCompute(ref_gray, ref_mask)
    kp_mov, des_mov = detector.detectAndCompute(mov_gray, mov_mask_for_detection)
    if des_ref is None or des_mov is None or len(kp_ref) < 2 or len(kp_mov) < 2:
        return _PassResult([], detector_used, 0, 0, 0.0, False, "No features were detected in the overlap region.", thumb_size)

    _emit_status(status_cb, f"Matching descriptors with {detector_used}?")
    good_matches = _knn_good_matches(_build_matcher(norm_type), des_ref, des_mov, knn_ratio)
    if len(good_matches) < 4:
        return _PassResult([], detector_used, len(good_matches), 0, 0.0, False, "Descriptor matching produced too few reliable correspondences.", thumb_size)

    _emit_status(status_cb, "Filtering matches with RANSAC?")
    pts_ref = np.float32([kp_ref[m.queryIdx].pt for m in good_matches])
    pts_mov_prewarped = np.float32([kp_mov[m.trainIdx].pt for m in good_matches])
    _, inlier_mask = cv2.estimateAffine2D(
        pts_mov_prewarped,
        pts_ref,
        method=cv2.RANSAC,
        ransacReprojThreshold=float(suggest_cfg.ransac_thresh),
        maxIters=int(suggest_cfg.ransac_iters),
        confidence=0.995,
        refineIters=10,
    )
    if inlier_mask is None:
        return _PassResult([], detector_used, len(good_matches), 0, 0.0, False, "RANSAC could not find a stable affine consensus.", thumb_size)

    inlier_flags = inlier_mask.ravel().astype(bool)
    inlier_count = int(np.count_nonzero(inlier_flags))
    if inlier_count < int(suggest_cfg.min_inliers):
        return _PassResult([], detector_used, len(good_matches), inlier_count, 0.0, False, "Too few inlier matches survived RANSAC.", thumb_size)

    candidates: list[_MatchedCandidate] = []
    for match, ref_pt, mov_prewarped_pt, is_inlier in zip(good_matches, pts_ref, pts_mov_prewarped, inlier_flags):
        if not is_inlier:
            continue
        mov_raw_pt = np.asarray(mov_prewarped_pt, dtype=np.float64)
        if inv_prewarp is not None:
            mov_raw_pt = _transform_points(np.asarray([mov_raw_pt], dtype=np.float64), inv_prewarp)[0]
        candidates.append(
            _MatchedCandidate(
                ref_xy_thumb=np.asarray(ref_pt, dtype=np.float64),
                mov_xy_thumb_raw=np.asarray(mov_raw_pt, dtype=np.float64),
                match_distance=float(match.distance),
                inlier=True,
            )
        )

    _emit_status(status_cb, "Selecting well-spaced landmark candidates?")
    suggestions = _spatially_thin(
        candidates,
        detector_used=detector_used,
        target_count=int(suggest_cfg.target_count),
        min_spacing_px=float(suggest_cfg.min_spacing_px),
        confirmed_ref_pts=confirmed_ref_pts,
        confirmed_mov_pts=confirmed_mov_pts,
        ref_scale=ref_scale,
        mov_scale=mov_scale,
    )
    if not suggestions:
        return _PassResult([], detector_used, len(good_matches), inlier_count, 0.0, False, "Inlier matches were discarded by spacing and duplicate filters.", thumb_size)

    _emit_status(status_cb, "Refining candidates with NCC?")
    try:
        refined_src, _, scores, accepted = SmartLandmarkAligner.refine_landmarks_ncc(
            ref_img,
            mov_img_raw,
            np.asarray([item.mov_xy_fullres for item in suggestions], dtype=np.float64),
            np.asarray([item.ref_xy_fullres for item in suggestions], dtype=np.float64),
            mov_scale=mov_scale,
            ref_scale=ref_scale,
            min_score=float(suggest_cfg.ncc_min_score),
        )
    except Exception as exc:  # pragma: no cover - exercised in tests via monkeypatch
        log.warning("Suggest-points NCC refinement failed: %s", exc)
        refined_src = np.asarray([item.mov_xy_fullres for item in suggestions], dtype=np.float64)
        scores = np.zeros(len(suggestions), dtype=np.float32)
        accepted = np.zeros(len(suggestions), dtype=bool)

    final_suggestions: list[SuggestedLandmark] = []
    for item, refined_xy, score, was_refined in zip(suggestions, refined_src, scores, accepted):
        mov_xy = item.mov_xy_fullres
        if bool(was_refined):
            mov_xy = (float(refined_xy[0]), float(refined_xy[1]))
        final_suggestions.append(
            SuggestedLandmark(
                ref_xy_fullres=item.ref_xy_fullres,
                mov_xy_fullres=mov_xy,
                detector_name=item.detector_name,
                match_distance=item.match_distance,
                ncc_score=float(score),
                ncc_refined=bool(was_refined),
                inlier=item.inlier,
            )
        )

    mean_ncc = float(np.mean([item.ncc_score for item in final_suggestions])) if final_suggestions else 0.0
    return _PassResult(
        suggestions=final_suggestions,
        detector_used=detector_used,
        matched_features=len(good_matches),
        inliers=inlier_count,
        mean_ncc=mean_ncc,
        retry_used=False,
        reason="",
        working_thumb_size=thumb_size,
    )


def _is_better_result(candidate: _PassResult, incumbent: _PassResult) -> bool:
    candidate_key = (len(candidate.suggestions), candidate.inliers, candidate.mean_ncc, candidate.matched_features)
    incumbent_key = (len(incumbent.suggestions), incumbent.inliers, incumbent.mean_ncc, incumbent.matched_features)
    return candidate_key > incumbent_key


def _compute_loo_tre_stats(
    suggestions: Sequence[SuggestedLandmark],
    *,
    regularization: float,
) -> tuple[float | None, float | None, list[float]]:
    n = len(suggestions)
    if n < 3:
        return None, None, []

    src = np.asarray([item.mov_xy_fullres for item in suggestions], dtype=np.float64)
    dst = np.asarray([item.ref_xy_fullres for item in suggestions], dtype=np.float64)
    aligner = SmartLandmarkAligner(src_pts=src, dst_pts=dst, regularization=float(regularization))

    dists: list[float] = []
    if n >= 4:
        for i in range(n):
            keep = [j for j in range(n) if j != i]
            wf_loo = aligner.fit_tps(src[keep], dst[keep], regularization=float(regularization))
            predicted = wf_loo.apply_to_points(src[[i]])
            dists.append(abs(float(np.linalg.norm(predicted[0] - dst[i]))))
    else:
        wf = aligner.fit_tps(src, dst, regularization=float(regularization))
        predicted = wf.apply_to_points(src)
        for i in range(n):
            dists.append(abs(float(np.linalg.norm(predicted[i] - dst[i]))))

    if not dists:
        return None, None, []
    arr = np.asarray(dists, dtype=np.float64)
    return float(np.mean(arr)), float(np.percentile(arr, 90)), dists


def _build_set_presets(
    base_cfg: SuggestPointsConfig,
    *,
    base_knn_ratio: float,
) -> list[tuple[str, SuggestPointsConfig, float, dict[str, Any]]]:
    def _clip(value: float, lo: float, hi: float) -> float:
        return float(max(lo, min(hi, value)))

    presets: list[tuple[str, SuggestPointsConfig, float, dict[str, Any]]] = []

    presets.append(
        (
            "Balanced",
            base_cfg,
            float(base_knn_ratio),
            {"profile": "balanced"},
        )
    )

    precision_cfg = base_cfg.model_copy(
        update={
            "ncc_min_score": _clip(float(base_cfg.ncc_min_score) + 0.10, 0.0, 1.0),
            "min_spacing_px": max(1, int(round(float(base_cfg.min_spacing_px) * 1.25))),
            "ransac_thresh": _clip(float(base_cfg.ransac_thresh) * 0.90, 0.1, 50.0),
            "max_features": max(100, int(round(float(base_cfg.max_features) * 0.85))),
        }
    )
    presets.append(
        (
            "High Precision",
            precision_cfg,
            _clip(float(base_knn_ratio) - 0.05, 0.5, 0.95),
            {
                "profile": "precision",
                "ncc_min_score": precision_cfg.ncc_min_score,
                "min_spacing_px": precision_cfg.min_spacing_px,
            },
        )
    )

    recall_cfg = base_cfg.model_copy(
        update={
            "ncc_min_score": _clip(float(base_cfg.ncc_min_score) - 0.10, 0.0, 1.0),
            "min_spacing_px": max(1, int(round(float(base_cfg.min_spacing_px) * 0.75))),
            "max_features": max(100, int(round(float(base_cfg.max_features) * 1.20))),
            "target_count": max(1, int(round(float(base_cfg.target_count) * 1.30))),
            "ransac_thresh": _clip(float(base_cfg.ransac_thresh) * 1.10, 0.1, 50.0),
        }
    )
    presets.append(
        (
            "High Recall",
            recall_cfg,
            _clip(float(base_knn_ratio) + 0.05, 0.5, 0.95),
            {
                "profile": "recall",
                "ncc_min_score": recall_cfg.ncc_min_score,
                "target_count": recall_cfg.target_count,
            },
        )
    )

    large_thumb_cfg = base_cfg.model_copy(
        update={
            "thumb_size": max(512, int(round(float(base_cfg.thumb_size) * 1.35))),
            "retry_thumb_size": max(512, int(round(float(base_cfg.retry_thumb_size) * 1.20))),
        }
    )
    presets.append(
        (
            "Large Context",
            large_thumb_cfg,
            float(base_knn_ratio),
            {
                "profile": "large_context",
                "thumb_size": large_thumb_cfg.thumb_size,
                "retry_thumb_size": large_thumb_cfg.retry_thumb_size,
            },
        )
    )

    orb_cfg = base_cfg.model_copy(update={"detector": "ORB"})
    presets.append(("ORB", orb_cfg, float(base_knn_ratio), {"profile": "orb", "detector": "ORB"}))

    sift_cfg = base_cfg.model_copy(update={"detector": "SIFT"})
    presets.append(("SIFT", sift_cfg, float(base_knn_ratio), {"profile": "sift", "detector": "SIFT"}))

    return presets


def _suggestion_signature(suggestions: Sequence[SuggestedLandmark]) -> tuple[tuple[float, float, float, float], ...]:
    return tuple(
        (
            round(float(item.ref_xy_fullres[0]), 1),
            round(float(item.ref_xy_fullres[1]), 1),
            round(float(item.mov_xy_fullres[0]), 1),
            round(float(item.mov_xy_fullres[1]), 1),
        )
        for item in suggestions
    )


def suggest_landmark_sets(
    ref_wsi_path: str | Path,
    mov_wsi_path: str | Path,
    *,
    initial_affine_fullres: np.ndarray | None = None,
    confirmed_ref_pts: Sequence[tuple[float, float]] = (),
    confirmed_mov_pts: Sequence[tuple[float, float]] = (),
    suggest_cfg: SuggestPointsConfig | None = None,
    knn_ratio: float | None = None,
    tps_regularization: float = 0.0,
    max_sets: int = 6,
    ref_cache_dir: Path | None = None,
    mov_cache_dir: Path | None = None,
    summary: dict[str, Any] | None = None,
    status_cb: Callable[[str], None] | None = None,
) -> list[SuggestedLandmarkSet]:
    cfg = get_config()
    suggest_cfg = suggest_cfg or cfg.landmarks.suggest_points
    knn_ratio = float(cfg.alignment.fine.knn_ratio if knn_ratio is None else knn_ratio)

    presets = _build_set_presets(suggest_cfg, base_knn_ratio=knn_ratio)
    generated_sets: list[SuggestedLandmarkSet] = []
    failed_presets: list[dict[str, str]] = []
    seen_signatures: set[tuple[tuple[float, float, float, float], ...]] = set()

    for idx, (preset_name, preset_cfg, preset_knn_ratio, preset_meta) in enumerate(presets, start=1):
        _emit_status(status_cb, f"Suggest-point set {idx}/{len(presets)}: {preset_name}?")

        preset_summary: dict[str, Any] = {}
        try:
            suggestions = suggest_landmarks(
                ref_wsi_path,
                mov_wsi_path,
                initial_affine_fullres=initial_affine_fullres,
                confirmed_ref_pts=confirmed_ref_pts,
                confirmed_mov_pts=confirmed_mov_pts,
                suggest_cfg=preset_cfg,
                knn_ratio=float(preset_knn_ratio),
                ref_cache_dir=ref_cache_dir,
                mov_cache_dir=mov_cache_dir,
                summary=preset_summary,
                status_cb=None,
            )
        except Exception as exc:
            failed_presets.append({"name": preset_name, "reason": str(exc)})
            continue

        if not suggestions:
            failed_presets.append(
                {
                    "name": preset_name,
                    "reason": str(
                        preset_summary.get("reason")
                        or "No suitable suggestion points were produced."
                    ),
                }
            )
            continue

        signature = _suggestion_signature(suggestions)
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)

        try:
            tre_mean, tre_p90, tre_dists = _compute_loo_tre_stats(
                suggestions,
                regularization=float(tps_regularization),
            )
        except Exception as exc:
            log.warning("Suggest-point TRE(LOO) failed for preset '%s': %s", preset_name, exc)
            tre_mean, tre_p90, tre_dists = None, None, []

        generated_sets.append(
            SuggestedLandmarkSet(
                name=preset_name,
                suggestions=suggestions,
                detector_name=str(preset_summary.get("detector_used") or preset_cfg.detector),
                matched_features=int(preset_summary.get("matched_features", 0)),
                ransac_inliers=int(preset_summary.get("ransac_inliers", 0)),
                mean_ncc=float(preset_summary.get("mean_ncc", 0.0)),
                tre_loo_mean=tre_mean,
                tre_loo_p90=tre_p90,
                tre_loo_dists=tre_dists,
                working_thumb_size=int(preset_summary.get("working_thumb_size", preset_cfg.thumb_size)),
                retry_used=bool(preset_summary.get("retry_used", False)),
                reason=str(preset_summary.get("reason") or ""),
                config_overrides={
                    **preset_meta,
                    "knn_ratio": float(preset_knn_ratio),
                    "thumb_size": int(preset_cfg.thumb_size),
                    "retry_thumb_size": int(preset_cfg.retry_thumb_size),
                    "ncc_min_score": float(preset_cfg.ncc_min_score),
                    "min_spacing_px": int(preset_cfg.min_spacing_px),
                },
            )
        )

    generated_sets.sort(
        key=lambda item: (
            float(item.tre_loo_mean) if item.tre_loo_mean is not None else float("inf"),
            float(item.tre_loo_p90) if item.tre_loo_p90 is not None else float("inf"),
            -len(item.suggestions),
            -float(item.mean_ncc),
            -int(item.ransac_inliers),
            -int(item.matched_features),
        )
    )

    if max_sets > 0:
        generated_sets = generated_sets[: int(max_sets)]

    if summary is not None:
        summary.clear()
        best = generated_sets[0] if generated_sets else None
        summary.update(
            attempted_presets=len(presets),
            generated_sets=len(generated_sets),
            failed_presets=failed_presets,
            best_set_name=(best.name if best else ""),
            best_tre_loo_mean=(best.tre_loo_mean if best else None),
            best_tre_loo_p90=(best.tre_loo_p90 if best else None),
            reason=("" if generated_sets else "No suggestion set produced usable landmark points."),
            sets=[
                {
                    "name": item.name,
                    "points": len(item.suggestions),
                    "tre_loo_mean": item.tre_loo_mean,
                    "tre_loo_p90": item.tre_loo_p90,
                    "mean_ncc": item.mean_ncc,
                    "inliers": item.ransac_inliers,
                    "detector": item.detector_name,
                    "working_thumb_size": item.working_thumb_size,
                    "retry_used": item.retry_used,
                }
                for item in generated_sets
            ],
        )

    return generated_sets


def suggest_landmarks(
    ref_wsi_path: str | Path,
    mov_wsi_path: str | Path,
    *,
    initial_affine_fullres: np.ndarray | None = None,
    confirmed_ref_pts: Sequence[tuple[float, float]] = (),
    confirmed_mov_pts: Sequence[tuple[float, float]] = (),
    suggest_cfg: SuggestPointsConfig | None = None,
    knn_ratio: float | None = None,
    ref_cache_dir: Path | None = None,
    mov_cache_dir: Path | None = None,
    summary: dict[str, Any] | None = None,
    status_cb: Callable[[str], None] | None = None,
) -> list[SuggestedLandmark]:
    cfg = get_config()
    suggest_cfg = suggest_cfg or cfg.landmarks.suggest_points
    knn_ratio = float(cfg.alignment.fine.knn_ratio if knn_ratio is None else knn_ratio)

    _emit_status(status_cb, "Running suggest-points primary pass?")
    primary = _run_single_pass(
        ref_wsi_path,
        mov_wsi_path,
        thumb_size=int(suggest_cfg.thumb_size),
        initial_affine_fullres=initial_affine_fullres,
        confirmed_ref_pts=confirmed_ref_pts,
        confirmed_mov_pts=confirmed_mov_pts,
        suggest_cfg=suggest_cfg,
        knn_ratio=knn_ratio,
        ref_cache_dir=ref_cache_dir,
        mov_cache_dir=mov_cache_dir,
        status_cb=status_cb,
    )
    best = primary
    retry_used = False

    needs_retry = primary.inliers < int(suggest_cfg.min_inliers) or len(primary.suggestions) < int(suggest_cfg.min_inliers)
    if needs_retry and int(suggest_cfg.retry_thumb_size) != int(suggest_cfg.thumb_size):
        _emit_status(status_cb, "Primary pass was weak, retrying with a larger thumbnail?")
        retry = _run_single_pass(
            ref_wsi_path,
            mov_wsi_path,
            thumb_size=int(suggest_cfg.retry_thumb_size),
            initial_affine_fullres=initial_affine_fullres,
            confirmed_ref_pts=confirmed_ref_pts,
            confirmed_mov_pts=confirmed_mov_pts,
            suggest_cfg=suggest_cfg,
            knn_ratio=knn_ratio,
            ref_cache_dir=ref_cache_dir,
            mov_cache_dir=mov_cache_dir,
            status_cb=status_cb,
        )
        retry_used = True
        if _is_better_result(retry, best):
            best = retry

    if summary is not None:
        summary.clear()
        summary.update(
            detector_used=best.detector_used,
            matched_features=best.matched_features,
            ransac_inliers=best.inliers,
            final_suggested_points=len(best.suggestions),
            retry_used=retry_used,
            mean_ncc=best.mean_ncc,
            reason=best.reason or "",
            working_thumb_size=best.working_thumb_size,
        )

    return best.suggestions

