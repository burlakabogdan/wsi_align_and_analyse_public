"""Tests for Cross-Validation λ selection (compute_loo_tre_for_lambdas / optimal_lambda).

The functions under test will be added to
``wsi_align_and_analyse.logic.warp_field``.
"""
from __future__ import annotations

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Helpers to build synthetic landmark pairs
# ---------------------------------------------------------------------------


def _make_clean_pairs(n: int = 25, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """n landmarks following a smooth affine (translation + slight shear).

    All points are consistent, so a TPS with any reasonable λ should produce
    a low LOO TRE.
    """
    rng = np.random.default_rng(seed)
    src = rng.uniform(1000.0, 9000.0, (n, 2))
    A = np.array([[1.001, 0.002], [0.001, 0.999]])
    dst = (src @ A.T) + np.array([500.0, -300.0])
    return src, dst


def _make_noisy_pairs(
    n: int = 30,
    seed: int = 42,
    n_noisy: int = 5,
    noise_px: float = 1500.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Like _make_clean_pairs but with n_noisy outlier landmarks.

    Outliers have random offsets of ±noise_px, which is large enough to
    noticeably deform the TPS surface when λ is small.
    """
    src, dst = _make_clean_pairs(n, seed)
    rng = np.random.default_rng(seed + 7)
    idx = rng.choice(n, size=n_noisy, replace=False)
    dst[idx] += rng.uniform(-noise_px, noise_px, (n_noisy, 2))
    return src, dst


LAMBDAS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]


# ---------------------------------------------------------------------------
# Import under test (deferred so tests fail gracefully before implementation)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _fns():
    from wsi_align_and_analyse.logic.warp_field import (
        compute_loo_tre_for_lambdas,
        optimal_lambda,
    )

    return compute_loo_tre_for_lambdas, optimal_lambda


# ---------------------------------------------------------------------------
# Structure / contract tests
# ---------------------------------------------------------------------------


def test_returns_all_lambdas(_fns):
    compute, _ = _fns
    src, dst = _make_clean_pairs()
    result = compute(src, dst, LAMBDAS)
    assert set(result.keys()) == set(LAMBDAS)


def test_each_entry_has_required_keys(_fns):
    compute, _ = _fns
    src, dst = _make_clean_pairs()
    result = compute(src, dst, LAMBDAS)
    for lam, stats in result.items():
        for key in ("mean", "median", "p90", "max", "per_point"):
            assert key in stats, f"λ={lam}: missing key '{key}'"


def test_per_point_length_matches_landmarks(_fns):
    compute, _ = _fns
    n = 15
    src, dst = _make_clean_pairs(n=n)
    result = compute(src, dst, [0.1, 1.0])
    for lam, stats in result.items():
        assert len(stats["per_point"]) == n, f"λ={lam}: per_point length mismatch"


def test_all_per_point_values_are_nonnegative(_fns):
    compute, _ = _fns
    src, dst = _make_noisy_pairs()
    result = compute(src, dst, LAMBDAS)
    for lam, stats in result.items():
        assert all(v >= 0.0 for v in stats["per_point"]), (
            f"λ={lam}: negative LOO TRE found"
        )


# ---------------------------------------------------------------------------
# Metric ordering tests
# ---------------------------------------------------------------------------


def test_metrics_ordering_mean_le_p90_le_max(_fns):
    """Aggregated metrics must be ordered: mean ≤ p90 ≤ max."""
    compute, _ = _fns
    src, dst = _make_clean_pairs()
    result = compute(src, dst, LAMBDAS)
    for lam, stats in result.items():
        assert stats["mean"] <= stats["p90"] + 1e-9, f"λ={lam}: mean > p90"
        assert stats["p90"] <= stats["max"] + 1e-9, f"λ={lam}: p90 > max"


def test_median_le_max(_fns):
    compute, _ = _fns
    src, dst = _make_noisy_pairs()
    result = compute(src, dst, LAMBDAS)
    for lam, stats in result.items():
        assert stats["median"] <= stats["max"] + 1e-9, f"λ={lam}: median > max"


# ---------------------------------------------------------------------------
# Accuracy tests (clean data)
# ---------------------------------------------------------------------------


def test_clean_data_loo_tre_is_small(_fns):
    """With landmarks from a smooth affine, LOO TRE should stay small (< 20 px)
    for any candidate λ."""
    compute, _ = _fns
    src, dst = _make_clean_pairs(n=25)
    result = compute(src, dst, LAMBDAS)
    for lam, stats in result.items():
        assert stats["mean"] < 20.0, (
            f"λ={lam}: unexpected high LOO TRE {stats['mean']:.2f} px on clean data"
        )


# ---------------------------------------------------------------------------
# Regularization effect test (noisy data)
# ---------------------------------------------------------------------------


def test_high_lambda_preferred_for_noisy_data(_fns):
    """With several outlier landmarks, higher λ (smoother surface) should yield
    a lower mean LOO TRE than a very small λ (near-interpolation)."""
    compute, _ = _fns
    src, dst = _make_noisy_pairs(n=30, n_noisy=5, noise_px=1500.0)
    result = compute(src, dst, [0.001, 50.0])
    assert result[50.0]["mean"] < result[0.001]["mean"], (
        "Expected high λ to yield lower mean LOO TRE on noisy data"
    )


# ---------------------------------------------------------------------------
# optimal_lambda tests
# ---------------------------------------------------------------------------


def test_optimal_lambda_returns_min_mean(_fns):
    """optimal_lambda must return the key whose 'mean' value is smallest."""
    compute, optimal = _fns
    src, dst = _make_clean_pairs()
    result = compute(src, dst, LAMBDAS)
    rec = optimal(result)
    best_mean = min(stats["mean"] for stats in result.values())
    assert result[rec]["mean"] == pytest.approx(best_mean), (
        f"optimal_lambda returned λ={rec} but best mean is at a different key"
    )


def test_optimal_lambda_key_is_in_input_lambdas(_fns):
    compute, optimal = _fns
    src, dst = _make_noisy_pairs()
    result = compute(src, dst, LAMBDAS)
    rec = optimal(result)
    assert rec in LAMBDAS, f"optimal_lambda returned {rec!r} which is not in LAMBDAS"


def test_optimal_lambda_single_candidate(_fns):
    """With only one λ candidate, that λ must be returned."""
    compute, optimal = _fns
    src, dst = _make_clean_pairs()
    result = compute(src, dst, [5.0])
    assert optimal(result) == 5.0


# ---------------------------------------------------------------------------
# Progress callback test
# ---------------------------------------------------------------------------


def test_progress_callback_called_once_per_lambda(_fns):
    compute, _ = _fns
    src, dst = _make_clean_pairs(n=10)
    lambdas = [0.1, 1.0, 10.0]
    calls: list[tuple[int, int]] = []

    def _cb(done: int, total: int) -> None:
        calls.append((done, total))

    compute(src, dst, lambdas, progress_cb=_cb)
    assert len(calls) == len(lambdas), (
        f"Expected {len(lambdas)} callback calls, got {len(calls)}"
    )
    totals = {c[1] for c in calls}
    assert totals == {len(lambdas)}, "progress_cb total value must equal number of λ candidates"
    done_seq = [c[0] for c in calls]
    assert done_seq == list(range(1, len(lambdas) + 1)), (
        f"progress_cb 'done' must be 1, 2, … n, got {done_seq}"
    )
