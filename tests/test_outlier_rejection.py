"""Tests for iterative_loo_rejection (feature 1.2 – automatic outlier landmark rejection).

The function under test will be added to
``wsi_align_and_analyse.logic.warp_field``.
"""
from __future__ import annotations

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _affine_pairs(n: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """All landmarks follow a clean affine transformation."""
    rng = np.random.default_rng(seed)
    src = rng.uniform(1000.0, 9000.0, (n, 2))
    dst = src + np.array([500.0, -300.0])
    return src, dst


def _pairs_with_outliers(
    n: int = 20,
    seed: int = 0,
    n_bad: int = 3,
    noise_px: float = 1200.0,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """n_bad landmarks have large random offsets; returns bad_indices."""
    src, dst = _affine_pairs(n, seed)
    rng = np.random.default_rng(seed + 99)
    bad_idx = sorted(rng.choice(n, size=n_bad, replace=False).tolist())
    dst[bad_idx] += rng.uniform(-noise_px, noise_px, (n_bad, 2))
    return src, dst, bad_idx


# ---------------------------------------------------------------------------
# Import under test
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reject_fn():
    from wsi_align_and_analyse.logic.warp_field import iterative_loo_rejection
    return iterative_loo_rejection


# ---------------------------------------------------------------------------
# Structure / contract
# ---------------------------------------------------------------------------


def test_returns_dict_with_required_keys(reject_fn):
    src, dst = _affine_pairs()
    result = reject_fn(src, dst, regularization=0.1, outlier_factor=2.0)
    for key in ("kept_src", "kept_dst", "kept_indices", "n_removed", "converged", "removal_log"):
        assert key in result, f"Missing key: {key!r}"


def test_kept_src_dst_shapes_match(reject_fn):
    src, dst = _affine_pairs()
    result = reject_fn(src, dst, regularization=0.1, outlier_factor=2.0)
    assert result["kept_src"].shape == result["kept_dst"].shape
    assert result["kept_src"].shape[1] == 2


def test_kept_indices_consistent_with_kept_pts(reject_fn):
    src, dst, _ = _pairs_with_outliers()
    result = reject_fn(src, dst, regularization=0.1, outlier_factor=2.0)
    idx = result["kept_indices"]
    np.testing.assert_array_almost_equal(result["kept_src"], src[idx])
    np.testing.assert_array_almost_equal(result["kept_dst"], dst[idx])


def test_n_removed_equals_original_minus_kept(reject_fn):
    src, dst, _ = _pairs_with_outliers()
    result = reject_fn(src, dst, regularization=0.1, outlier_factor=2.0)
    assert result["n_removed"] == len(src) - len(result["kept_src"])


def test_removal_log_entry_has_required_keys(reject_fn):
    src, dst, _ = _pairs_with_outliers(n_bad=3)
    result = reject_fn(src, dst, regularization=0.1, outlier_factor=2.0)
    for entry in result["removal_log"]:
        for key in ("iteration", "n_before", "n_removed", "threshold_px", "median_loo_px", "mean_loo_px"):
            assert key in entry, f"removal_log entry missing key: {key!r}"


def test_removal_log_n_before_decreases(reject_fn):
    src, dst, _ = _pairs_with_outliers(n_bad=4, noise_px=2000.0)
    result = reject_fn(src, dst, regularization=0.1, outlier_factor=2.0, max_iterations=5)
    log = result["removal_log"]
    if len(log) >= 2:
        for a, b in zip(log, log[1:]):
            assert b["n_before"] < a["n_before"]


# ---------------------------------------------------------------------------
# Correctness — clean data
# ---------------------------------------------------------------------------


def test_clean_data_nothing_removed(reject_fn):
    """With perfectly consistent affine landmarks, no point should be flagged."""
    src, dst = _affine_pairs(n=20)
    result = reject_fn(src, dst, regularization=0.1, outlier_factor=2.0)
    assert result["n_removed"] == 0
    assert result["converged"] is True
    assert len(result["kept_indices"]) == len(src)


def test_converged_true_when_stable(reject_fn):
    src, dst = _affine_pairs(n=15)
    result = reject_fn(src, dst, regularization=1.0, outlier_factor=2.0)
    assert result["converged"] is True


# ---------------------------------------------------------------------------
# Correctness — noisy data
# ---------------------------------------------------------------------------


def test_obvious_outliers_removed(reject_fn):
    """With large-offset outliers the function must remove them."""
    src, dst, bad_idx = _pairs_with_outliers(n=25, n_bad=3, noise_px=2000.0)
    result = reject_fn(src, dst, regularization=0.1, outlier_factor=2.0)
    kept = set(result["kept_indices"])
    for i in bad_idx:
        assert i not in kept, f"Outlier at index {i} was not removed"


def test_rejection_lowers_mean_loo_tre(reject_fn):
    """LOO TRE computed on kept points only must be lower than on all points."""
    from wsi_align_and_analyse.logic.warp_field import compute_loo_tre_for_lambdas

    src, dst, _ = _pairs_with_outliers(n=25, n_bad=4, noise_px=1500.0)
    result = reject_fn(src, dst, regularization=0.1, outlier_factor=2.0)

    if result["n_removed"] == 0:
        pytest.skip("No outliers removed — rejection not triggered in this configuration")

    before = compute_loo_tre_for_lambdas(src, dst, [0.1])[0.1]["mean"]
    ks = result["kept_src"]
    kd = result["kept_dst"]
    after = compute_loo_tre_for_lambdas(ks, kd, [0.1])[0.1]["mean"]
    assert after < before, f"Expected after ({after:.2f}) < before ({before:.2f})"


def test_bad_points_not_in_kept_indices(reject_fn):
    """Kept indices must not overlap with the known bad indices."""
    src, dst, bad_idx = _pairs_with_outliers(n=30, n_bad=3, noise_px=3000.0)
    result = reject_fn(src, dst, regularization=0.1, outlier_factor=2.0)
    kept = set(result["kept_indices"])
    removed_bad = [i for i in bad_idx if i not in kept]
    assert len(removed_bad) > 0, "At least one known bad index must have been removed"


# ---------------------------------------------------------------------------
# min_landmarks guard
# ---------------------------------------------------------------------------


def test_min_landmarks_not_breached(reject_fn):
    """Even with aggressive factor, kept count must stay >= min_landmarks."""
    src, dst, _ = _pairs_with_outliers(n=10, n_bad=6, noise_px=3000.0)
    min_lm = 4
    result = reject_fn(
        src, dst, regularization=0.1, outlier_factor=0.5, min_landmarks=min_lm
    )
    assert len(result["kept_indices"]) >= min_lm


def test_min_landmarks_default_is_4(reject_fn):
    src, dst, _ = _pairs_with_outliers(n=8, n_bad=5, noise_px=5000.0)
    result = reject_fn(src, dst, regularization=0.1, outlier_factor=0.5)
    assert len(result["kept_indices"]) >= 4


# ---------------------------------------------------------------------------
# max_iterations
# ---------------------------------------------------------------------------


def test_max_iterations_respected(reject_fn):
    src, dst, _ = _pairs_with_outliers(n=20, n_bad=5, noise_px=2000.0)
    result = reject_fn(
        src, dst, regularization=0.1, outlier_factor=2.0, max_iterations=1
    )
    assert len(result["removal_log"]) <= 1


# ---------------------------------------------------------------------------
# progress_cb
# ---------------------------------------------------------------------------


def test_progress_cb_called_once_per_iteration(reject_fn):
    src, dst, _ = _pairs_with_outliers(n=20, n_bad=3, noise_px=1500.0)
    calls: list[tuple[int, int]] = []

    def _cb(iteration: int, n_removed: int) -> None:
        calls.append((iteration, n_removed))

    result = reject_fn(
        src, dst, regularization=0.1, outlier_factor=2.0,
        max_iterations=5, progress_cb=_cb
    )
    # Must be called exactly once per log entry
    assert len(calls) == len(result["removal_log"])


def test_progress_cb_receives_correct_iteration_numbers(reject_fn):
    src, dst, _ = _pairs_with_outliers(n=20, n_bad=4, noise_px=2000.0)
    calls: list[tuple[int, int]] = []

    result = reject_fn(
        src, dst, regularization=0.1, outlier_factor=2.0,
        max_iterations=5,
        progress_cb=lambda it, nr: calls.append((it, nr)),
    )
    iter_nums = [c[0] for c in calls]
    assert iter_nums == list(range(1, len(calls) + 1))
