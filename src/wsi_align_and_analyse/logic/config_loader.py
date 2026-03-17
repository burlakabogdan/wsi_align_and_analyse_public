from __future__ import annotations

"""Configuration loading and validation utilities for the application.

This module is part of the *logic* layer - it performs no UI work and
contains the business-level definition of configurable parameters.

Usage
-----
>>> from wsi_align_and_analyse.logic.config_loader import get_config
>>> cfg = get_config()  # loads once on first call

The configuration file path can be overridden via the ``WSI_APP_CONFIG``
environment variable, otherwise ``config.yaml`` in the repository root is
used.
"""

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, List, Literal, Optional
import os

import yaml
from pydantic import BaseModel, Field, ValidationError

# ---------------------------------------------------------------------------
# Pydantic models (strongly-typed access to config sections)
# ---------------------------------------------------------------------------


class ThumbnailConfig(BaseModel):
    """Thumbnail generation parameters."""

    max_side_thumb: int = Field(1536, ge=256, description="Max side (px) for initial thumbnails")
    hi_res_thumb: int = Field(4096, ge=512, description="Side (px) for fine alignment thumbnails")
    max_side_retry: int = Field(6144, ge=1024, description="Side (px) for retry step thumbnails")


class PhotometricConfig(BaseModel):
    """Photometric preprocessing parameters."""

    od_epsilon: float = Field(1e-6, gt=0, description="Numerical stability constant for OD conversion")
    deconv_matrix: List[List[float]] = Field(
        default_factory=lambda: [
            [0.650, 0.072, 0.268],
            [0.070, 0.990, 0.105],
            [0.268, 0.105, 0.954],
        ],
        description="3x3 color-deconvolution matrix (rows are stain vectors)",
    )
    morph_open_size: int = Field(5, ge=1, description="Kernel size for morphological opening")
    morph_close_size: int = Field(7, ge=1, description="Kernel size for morphological closing")


class RoughAlignmentConfig(BaseModel):
    log_polar_base: float = Field(1.2, gt=1.0, description="Base for log-polar scaling grid")


class FineAlignmentConfig(BaseModel):
    detector: Literal["AUTO", "AKAZE", "SIFT", "ORB"] = Field(
        "AKAZE", description="Default feature detector"
    )
    knn_ratio: float = Field(0.8, gt=0, lt=1, description="Lowe ratio for KNN matching")


class AlignmentConfig(BaseModel):
    rough: RoughAlignmentConfig = Field(default_factory=RoughAlignmentConfig)
    fine: FineAlignmentConfig = Field(default_factory=FineAlignmentConfig)


class QualityConfig(BaseModel):
    inlier_ratio_ok: float = Field(0.25, ge=0, le=1)
    ncc_ok: float = Field(0.60, ge=0, le=1)
    inlier_ratio_warn_low: float = Field(0.10, ge=0, le=1)
    ncc_warn_low: float = Field(0.40, ge=0, le=1)


class LandmarkDialogConfig(BaseModel):
    thumb_size: int = Field(8192, ge=512, description="Thumbnail max side used by LandmarkDialog")


class SuggestPointsConfig(BaseModel):
    detector: Literal["AUTO", "SIFT", "ORB"] = Field(
        "AUTO", description="Feature detector for suggested landmarks"
    )
    thumb_size: int = Field(8192, ge=512)
    retry_thumb_size: int = Field(16000, ge=512)
    max_features: int = Field(12000, ge=100)
    target_count: int = Field(12, ge=1)
    min_spacing_px: int = Field(256, ge=1)
    min_inliers: int = Field(8, ge=1)
    ransac_thresh: float = Field(4.0, gt=0)
    ransac_iters: int = Field(5000, ge=1)
    ncc_min_score: float = Field(0.20, ge=0, le=1)


class LandmarksConfig(BaseModel):
    dialog: LandmarkDialogConfig = Field(default_factory=LandmarkDialogConfig)
    suggest_points: SuggestPointsConfig = Field(default_factory=SuggestPointsConfig)


class DiagnosticsConfig(BaseModel):
    enabled_default: bool = Field(False, description="Enable diagnostics if --save-diagnostics not given")
    output_dir: str = Field("diagnostics", description="Directory for diagnostic outputs")


class DatabaseConfig(BaseModel):
    url: str = Field("sqlite:///wsi_align.db", description="SQLAlchemy DB URL")
    echo: bool = Field(False, description="Enable SQL echo for debugging")


class PathsConfig(BaseModel):
    temp_dir: str = Field("temp", description="Temporary file directory")


class AppConfig(BaseModel):
    """Root of the YAML configuration."""

    thumbnail: ThumbnailConfig = Field(default_factory=ThumbnailConfig)
    photometric: PhotometricConfig = Field(default_factory=PhotometricConfig)
    alignment: AlignmentConfig = Field(default_factory=AlignmentConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    landmarks: LandmarksConfig = Field(default_factory=LandmarksConfig)
    diagnostics: DiagnosticsConfig = Field(default_factory=DiagnosticsConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


_DEFAULT_CONFIG_FILE = Path(__file__).resolve().parents[3] / "config.yaml"
_ENV_VAR = "WSI_APP_CONFIG"
_QSETTINGS_ORG = "WSIAlignAndAnalyse"
_QSETTINGS_APP = "AppSettings"
_OVERRIDE_SPECS: tuple[tuple[str, type[Any]], ...] = (
    ("thumbnail/max_side_thumb", int),
    ("thumbnail/hi_res_thumb", int),
    ("thumbnail/max_side_retry", int),
    ("alignment/fine/detector", str),
    ("alignment/fine/knn_ratio", float),
    ("quality/inlier_ratio_ok", float),
    ("quality/inlier_ratio_warn_low", float),
    ("quality/ncc_ok", float),
    ("quality/ncc_warn_low", float),
    ("landmarks/dialog/thumb_size", int),
    ("landmarks/suggest_points/detector", str),
    ("landmarks/suggest_points/thumb_size", int),
    ("landmarks/suggest_points/retry_thumb_size", int),
    ("landmarks/suggest_points/max_features", int),
    ("landmarks/suggest_points/target_count", int),
    ("landmarks/suggest_points/min_spacing_px", int),
    ("landmarks/suggest_points/min_inliers", int),
    ("landmarks/suggest_points/ransac_thresh", float),
    ("landmarks/suggest_points/ransac_iters", int),
    ("landmarks/suggest_points/ncc_min_score", float),
)


def _resolve_config_path(path: Optional[str | Path] = None) -> Path:
    if path is not None:
        return Path(path).expanduser().resolve()
    if env_path := os.getenv(_ENV_VAR):
        return Path(env_path).expanduser().resolve()
    return _DEFAULT_CONFIG_FILE


def _set_nested_value(target: dict[str, Any], path: str, value: Any) -> None:
    cursor = target
    parts = path.split("/")
    for part in parts[:-1]:
        child = cursor.get(part)
        if not isinstance(child, dict):
            child = {}
            cursor[part] = child
        cursor = child
    cursor[parts[-1]] = value


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _read_qsettings_overrides() -> dict[str, Any]:
    try:
        from PyQt6.QtCore import QSettings
    except Exception:
        return {}

    overrides: dict[str, Any] = {}
    stores = (
        QSettings(_QSETTINGS_ORG, _QSETTINGS_APP),
        QSettings(_QSETTINGS_APP, _QSETTINGS_ORG),
    )
    seen_keys: set[str] = set()
    for settings in stores:
        settings.setFallbacksEnabled(False)
        for key, value_type in _OVERRIDE_SPECS:
            if key in seen_keys or not settings.contains(key):
                continue
            value = settings.value(key, None, type=value_type)
            if value is None:
                continue
            _set_nested_value(overrides, key, value)
            seen_keys.add(key)
    return overrides


def clear_config_cache() -> None:
    load_config.cache_clear()


@lru_cache(maxsize=1)
def load_config(path: Optional[str | Path] = None) -> AppConfig:
    """Load the YAML config, merge runtime overrides and validate it.

    Parameters
    ----------
    path:
        Optional explicit path to configuration YAML. If *None*, resolves via
        ``WSI_APP_CONFIG`` env var or defaults to *config.yaml* in repo root.
    """
    cfg_path = _resolve_config_path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    merged = _deep_merge(data, _read_qsettings_overrides())

    try:
        return AppConfig.model_validate(merged)
    except ValidationError as exc:
        raise ValueError(f"Invalid configuration.\n{exc}") from None


def get_config() -> AppConfig:
    """Convenience alias for :func:`load_config` without arguments."""

    return load_config()


__all__ = [
    "AppConfig",
    "LandmarksConfig",
    "LandmarkDialogConfig",
    "SuggestPointsConfig",
    "clear_config_cache",
    "load_config",
    "get_config",
]


