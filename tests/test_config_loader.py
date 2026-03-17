from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QSettings

from wsi_align_and_analyse.logic.config_loader import clear_config_cache, load_config


CONFIG_TEXT = """
thumbnail:
  max_side_thumb: 1536
  hi_res_thumb: 4096
  max_side_retry: 6144
alignment:
  fine:
    detector: "AKAZE"
    knn_ratio: 0.8
quality:
  inlier_ratio_ok: 0.25
  inlier_ratio_warn_low: 0.10
  ncc_ok: 0.60
  ncc_warn_low: 0.40
landmarks:
  dialog:
    thumb_size: 8192
  suggest_points:
    detector: "AUTO"
    thumb_size: 8192
    retry_thumb_size: 16000
    max_features: 12000
    target_count: 12
    min_spacing_px: 256
    min_inliers: 8
    ransac_thresh: 4.0
    ransac_iters: 5000
    ncc_min_score: 0.20
photometric:
  od_epsilon: 1e-6
  morph_open_size: 5
  morph_close_size: 7
diagnostics:
  enabled_default: false
  output_dir: diagnostics
database:
  url: sqlite:///test.db
  echo: false
paths:
  temp_dir: temp
"""


def _configure_qsettings_root(tmp_path: Path, activate_isolated_qsettings) -> tuple[QSettings, QSettings]:
    activate_isolated_qsettings(tmp_path)
    current_settings = QSettings("WSIAlignAndAnalyse", "AppSettings")
    legacy_settings = QSettings("AppSettings", "WSIAlignAndAnalyse")
    current_settings.clear()
    current_settings.sync()
    legacy_settings.clear()
    legacy_settings.sync()
    return current_settings, legacy_settings


def test_load_config_reads_yaml_defaults_without_qsettings_overrides(
    tmp_path: Path,
    qsettings_state_guard,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(CONFIG_TEXT, encoding="utf-8")
    _configure_qsettings_root(tmp_path / "settings", qsettings_state_guard)

    clear_config_cache()
    cfg = load_config(config_path)

    assert cfg.alignment.fine.detector == "AKAZE"
    assert cfg.landmarks.dialog.thumb_size == 8192
    assert cfg.landmarks.suggest_points.detector == "AUTO"
    assert cfg.photometric.morph_open_size == 5


def test_qsettings_overrides_replace_alignment_runtime_values_only(
    tmp_path: Path,
    qsettings_state_guard,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(CONFIG_TEXT, encoding="utf-8")
    current_settings, _ = _configure_qsettings_root(tmp_path / "settings", qsettings_state_guard)
    current_settings.setValue("alignment/fine/detector", "ORB")
    current_settings.setValue("landmarks/suggest_points/target_count", 7)
    current_settings.setValue("thumbnail/max_side_thumb", 2048)
    current_settings.sync()

    clear_config_cache()
    cfg = load_config(config_path)

    assert cfg.alignment.fine.detector == "ORB"
    assert cfg.landmarks.suggest_points.target_count == 7
    assert cfg.thumbnail.max_side_thumb == 2048
    assert cfg.photometric.morph_close_size == 7


def test_clear_config_cache_refreshes_qsettings_overrides(
    tmp_path: Path,
    qsettings_state_guard,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(CONFIG_TEXT, encoding="utf-8")
    current_settings, _ = _configure_qsettings_root(tmp_path / "settings", qsettings_state_guard)
    current_settings.setValue("alignment/fine/detector", "SIFT")
    current_settings.sync()

    clear_config_cache()
    cfg = load_config(config_path)
    assert cfg.alignment.fine.detector == "SIFT"

    current_settings.setValue("alignment/fine/detector", "ORB")
    current_settings.sync()

    cached_cfg = load_config(config_path)
    assert cached_cfg.alignment.fine.detector == "SIFT"

    clear_config_cache()
    refreshed_cfg = load_config(config_path)
    assert refreshed_cfg.alignment.fine.detector == "ORB"


def test_load_config_prefers_current_store_over_legacy_store(
    tmp_path: Path,
    qsettings_state_guard,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(CONFIG_TEXT, encoding="utf-8")
    current_settings, legacy_settings = _configure_qsettings_root(
        tmp_path / "settings",
        qsettings_state_guard,
    )
    current_settings.setValue("alignment/fine/detector", "SIFT")
    legacy_settings.setValue("alignment/fine/detector", "ORB")
    current_settings.sync()
    legacy_settings.sync()

    clear_config_cache()
    cfg = load_config(config_path)

    assert cfg.alignment.fine.detector == "SIFT"


def test_load_config_falls_back_to_legacy_store(
    tmp_path: Path,
    qsettings_state_guard,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(CONFIG_TEXT, encoding="utf-8")
    _, legacy_settings = _configure_qsettings_root(tmp_path / "settings", qsettings_state_guard)
    legacy_settings.setValue("alignment/fine/detector", "ORB")
    legacy_settings.sync()

    clear_config_cache()
    cfg = load_config(config_path)

    assert cfg.alignment.fine.detector == "ORB"
