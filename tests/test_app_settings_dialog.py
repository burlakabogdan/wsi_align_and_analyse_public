from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QMessageBox

from wsi_align_and_analyse.db.models import Project, WsiFile
from wsi_align_and_analyse.gui.dialogs.app_settings_dialog import AppSettingsDialog
from wsi_align_and_analyse.gui.dialogs.landmark_dialog import LandmarkDialog
from wsi_align_and_analyse.logic.config_loader import clear_config_cache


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


def _configure_qsettings_root(tmp_path: Path, activate_isolated_qsettings) -> None:
    activate_isolated_qsettings(tmp_path)


def _isolated_qsettings(tmp_path: Path, activate_isolated_qsettings) -> QSettings:
    _configure_qsettings_root(tmp_path, activate_isolated_qsettings)
    settings = QSettings("WSIAlignAndAnalyse", "AppSettings")
    settings.clear()
    settings.sync()
    legacy_settings = QSettings("AppSettings", "WSIAlignAndAnalyse")
    legacy_settings.clear()
    legacy_settings.sync()
    return settings


def _legacy_qsettings(tmp_path: Path, activate_isolated_qsettings) -> QSettings:
    _isolated_qsettings(tmp_path, activate_isolated_qsettings)
    return QSettings("AppSettings", "WSIAlignAndAnalyse")


def test_app_settings_dialog_uses_legacy_defaults_without_overrides(
    qtbot,
    monkeypatch,
    tmp_path,
    qsettings_state_guard,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(CONFIG_TEXT, encoding="utf-8")
    _isolated_qsettings(tmp_path / "settings", qsettings_state_guard)
    monkeypatch.setenv("WSI_APP_CONFIG", str(config_path))
    clear_config_cache()

    dialog = AppSettingsDialog()
    qtbot.addWidget(dialog)

    assert dialog.thumb_max_side_spin.value() == 1536
    assert dialog.alignment_detector_combo.currentText() == "AKAZE"
    assert dialog.landmark_dialog_thumb_spin.value() == 8192
    assert dialog.suggest_detector_combo.currentText() == "AUTO"


def test_app_settings_dialog_loads_general_settings_from_current_store(
    qtbot,
    monkeypatch,
    tmp_path,
    qsettings_state_guard,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(CONFIG_TEXT, encoding="utf-8")
    settings = _isolated_qsettings(tmp_path / "settings", qsettings_state_guard)
    settings.setValue("db_backup_path", str(tmp_path / "backups"))
    settings.setValue("cache/feature_cache_dir", str(tmp_path / "cache"))
    settings.setValue("performance/tile_cache_size", 4096)
    settings.setValue("performance/memory_limit_mb", 2048)
    settings.setValue("github_token", "ghp_current_store")
    settings.sync()
    monkeypatch.setenv("WSI_APP_CONFIG", str(config_path))
    clear_config_cache()

    dialog = AppSettingsDialog()
    qtbot.addWidget(dialog)

    assert dialog.tabs.count() == 5
    assert dialog.path_edit.text() == str(tmp_path / "backups")
    assert dialog.cache_dir_edit.text() == str(tmp_path / "cache")
    assert dialog.cache_size_spin.value() == 4096
    assert dialog.memory_limit_spin.value() == 2048
    assert dialog.token_edit.text() == "ghp_current_store"
    assert dialog.path_edit.toolTip()
    assert dialog.cache_size_spin.toolTip()
    assert dialog.token_edit.toolTip()


def test_app_settings_dialog_loads_general_settings_from_legacy_store(
    qtbot,
    monkeypatch,
    tmp_path,
    qsettings_state_guard,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(CONFIG_TEXT, encoding="utf-8")
    settings = _legacy_qsettings(tmp_path / "settings", qsettings_state_guard)
    settings.setValue("db_backup_path", str(tmp_path / "legacy_backups"))
    settings.setValue("cache/feature_cache_dir", str(tmp_path / "legacy_cache"))
    settings.setValue("performance/tile_cache_size", 3072)
    settings.setValue("performance/memory_limit_mb", 1536)
    settings.setValue("github_token", "ghp_legacy_store")
    settings.sync()
    monkeypatch.setenv("WSI_APP_CONFIG", str(config_path))
    clear_config_cache()

    dialog = AppSettingsDialog()
    qtbot.addWidget(dialog)

    assert dialog.path_edit.text() == str(tmp_path / "legacy_backups")
    assert dialog.cache_dir_edit.text() == str(tmp_path / "legacy_cache")
    assert dialog.cache_size_spin.value() == 3072
    assert dialog.memory_limit_spin.value() == 1536
    assert dialog.token_edit.text() == "ghp_legacy_store"


def test_app_settings_dialog_save_updates_new_landmark_dialog_thumb_size(
    qtbot,
    monkeypatch,
    tmp_path,
    project_manager,
    db_session,
    qsettings_state_guard,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(CONFIG_TEXT, encoding="utf-8")
    settings = _isolated_qsettings(tmp_path / "settings", qsettings_state_guard)
    monkeypatch.setenv("WSI_APP_CONFIG", str(config_path))
    clear_config_cache()

    monkeypatch.setattr(
        QMessageBox,
        "information",
        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Ok),
    )

    dialog = AppSettingsDialog()
    qtbot.addWidget(dialog)
    dialog.landmark_dialog_thumb_spin.setValue(9000)
    dialog._save_settings()

    assert settings.value("landmarks/dialog/thumb_size", type=int) == 9000

    project = Project(name="proj", status="active")
    db_session.add(project)
    db_session.flush()
    ref = WsiFile(path="ref.svs", project_id=project.id)
    mov = WsiFile(path="mov.svs", project_id=project.id)
    db_session.add_all([ref, mov])
    db_session.commit()

    captured = {}
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dialogs.landmark_dialog._LandmarkView.load_slide",
        lambda self, path, thumb_size=8192: captured.setdefault(path, thumb_size),
    )

    landmark_dialog = LandmarkDialog(
        project_manager=project_manager,
        moving_wsi_id=mov.id,
        ref_wsi_id=ref.id,
        ref_path=ref.path,
        mov_path=mov.path,
        initial_affine_fullres=np.eye(2, 3),
    )
    qtbot.addWidget(landmark_dialog)

    assert captured[ref.path] == 9000
    assert captured[mov.path] == 9000
