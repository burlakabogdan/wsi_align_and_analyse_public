from __future__ import annotations

import json
import types

import numpy as np
import pytest
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QMessageBox

from wsi_align_and_analyse.db.models import (
    Feature,
    Project,
    WsiFile,
    WsiImportedMetadata,
    WsiLandmark,
    WsiSelectedLandmarkSetMetric,
)
from wsi_align_and_analyse.gui.dialogs.landmark_dialog import LandmarkDialog
from wsi_align_and_analyse.logic.landmark_suggester import SuggestedLandmark, SuggestedLandmarkSet


@pytest.fixture

def landmark_pair(project_manager, db_session):
    project = Project(name="proj", status="active")
    db_session.add(project)
    db_session.flush()
    ref = WsiFile(path="ref.svs", project_id=project.id)
    mov = WsiFile(path="mov.svs", project_id=project.id)
    db_session.add_all([ref, mov])
    db_session.commit()
    return ref, mov



def _build_dialog(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
    landmark_pair,
    *,
    initial_affine=None,
    initial_class_visibility=None,
):
    monkeypatch.setattr("wsi_align_and_analyse.gui.dialogs.landmark_dialog._LandmarkView.load_slide", lambda self, path, thumb_size=8192: None)
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Ok))
    ref, mov = landmark_pair
    dialog = LandmarkDialog(
        project_manager=project_manager,
        moving_wsi_id=mov.id,
        ref_wsi_id=ref.id,
        ref_path=ref.path,
        mov_path=mov.path,
        initial_affine_fullres=initial_affine,
        initial_moving_class_visibility=initial_class_visibility,
    )
    qtbot.addWidget(dialog)
    return dialog



def test_loo_review_threshold_uses_dynamic_rule() -> None:
    # median([90, 100, 110, 350]) = 105.0 → threshold = max(8.0, 2.0 × 105) = 210.0
    threshold, median_loo = LandmarkDialog._loo_review_threshold([90.0, 100.0, 110.0, 350.0])

    assert threshold == 210.0
    assert median_loo == 105.0


def test_loo_review_threshold_uses_absolute_floor() -> None:
    # With very small LOO values the floor of 8.0 must kick in
    threshold, median_loo = LandmarkDialog._loo_review_threshold([1.0, 2.0, 3.0, 4.0])
    assert median_loo == pytest.approx(2.5)
    assert threshold == pytest.approx(max(8.0, 2.0 * 2.5))


def test_loo_item_details_marks_only_true_outliers_for_review() -> None:
    threshold, median_loo = LandmarkDialog._loo_review_threshold([90.0, 100.0, 110.0, 350.0])

    regular = LandmarkDialog._loo_item_details(
        110.0,
        review_threshold=threshold,
        median_loo=median_loo,
    )
    review = LandmarkDialog._loo_item_details(
        350.0,
        review_threshold=threshold,
        median_loo=median_loo,
    )

    assert regular[0] is False
    assert "⚠" not in regular[1]
    assert "210.00 px" in regular[2]

    assert review[0] is True
    assert "⚠" in review[1]
    assert "210.00 px" in review[2]



def test_suggest_points_disabled_without_confirmed_rough_alignment(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=None)

    assert dialog._suggest_sets_btn.isEnabled() is False
    assert "Save Manual Alignment first" in dialog._suggest_sets_btn.toolTip()


def test_moving_class_panel_uses_initial_visibility_and_builds_overlay(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
    landmark_pair,
    db_session,
) -> None:
    _ref, mov = landmark_pair
    db_session.add_all(
        [
            Feature(
                wsi_id=mov.id,
                object_type="annotation",
                class_name="Tumor",
                classification_color=[255, 0, 0],
                geometry_json=json.dumps({"type": "Polygon", "coordinates": [[[10, 10], [20, 10], [20, 20], [10, 10]]]}),
            ),
            Feature(
                wsi_id=mov.id,
                object_type="annotation",
                class_name="Stroma",
                classification_color=[0, 255, 0],
                geometry_json=json.dumps({"type": "Polygon", "coordinates": [[[30, 30], [40, 30], [40, 40], [30, 30]]]}),
            ),
        ]
    )
    db_session.commit()

    dialog = _build_dialog(
        qtbot,
        monkeypatch,
        project_manager,
        landmark_pair,
        initial_affine=None,
        initial_class_visibility={"Tumor": True, "Stroma": False},
    )

    assert dialog._class_panel.classes_list.count() == 2
    assert dialog._moving_class_visibility == {"Tumor": True, "Stroma": False}
    assert set(dialog._mov_view._feature_groups) == {"Tumor", "Stroma"}
    assert dialog._mov_view._feature_groups["Tumor"].isVisible() is True
    assert dialog._mov_view._feature_groups["Stroma"].isVisible() is False


def test_moving_class_panel_toggle_updates_overlay_and_count(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
    landmark_pair,
    db_session,
) -> None:
    _ref, mov = landmark_pair
    db_session.add(
        Feature(
            wsi_id=mov.id,
            object_type="annotation",
            class_name="Tumor",
            classification_color=[255, 0, 0],
            geometry_json=json.dumps({"type": "Polygon", "coordinates": [[[10, 10], [20, 10], [20, 20], [10, 10]]]}),
        )
    )
    db_session.commit()

    dialog = _build_dialog(
        qtbot,
        monkeypatch,
        project_manager,
        landmark_pair,
        initial_affine=None,
        initial_class_visibility={"Tumor": True},
    )

    item = dialog._class_panel.classes_list.item(0)
    assert item is not None
    assert item.text() == "Tumor"
    assert dialog._mov_view._feature_groups["Tumor"].isVisible() is True

    item.setCheckState(Qt.CheckState.Unchecked)
    assert dialog._moving_class_visibility["Tumor"] is False
    assert dialog._mov_view._feature_groups["Tumor"].isVisible() is False

    item.setCheckState(Qt.CheckState.Checked)
    dialog._class_panel.class_clicked.emit("Tumor")
    assert dialog._moving_class_visibility["Tumor"] is True
    assert dialog._mov_view._feature_groups["Tumor"].isVisible() is True
    assert dialog._class_panel.class_objects_label.text() == "Objects: 1"


def test_dialog_uses_imported_qpproj_metadata_when_live_wsi_metadata_unavailable(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
    landmark_pair,
    db_session,
) -> None:
    ref, _mov = landmark_pair
    db_session.add(
        WsiImportedMetadata(
            wsi_id=ref.id,
            source_type="qpproj",
            width=63414,
            height=64215,
            pixel_size_x=0.273629605377999,
            pixel_size_y=0.27362779392964287,
            objective_magnification=20.0,
            level_downsamples_json="[1.0, 2.0, 4.0]",
        )
    )
    db_session.flush()

    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=None)

    assert dialog._ref_mpp == pytest.approx(0.273629605377999)
    assert dialog._ref_mpp_y == pytest.approx(0.27362779392964287)
    assert dialog._ref_metadata_source == "qpproj"
    assert dialog._ref_objective_label == "20x"
    tooltip = dialog._build_tre_tooltip(2.0)
    assert "Metadata source: qpproj" in tooltip
    assert "Slide objective: 20x" in tooltip
    assert "Slide mpp X: 0.2736" in tooltip
    assert "Reference conversion table" in tooltip
    assert "This slide TRE:" in tooltip


def test_tre_suffix_prefers_explicit_objective_over_mpp_heuristic(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
    landmark_pair,
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=None)
    dialog._ref_mpp = 0.2736
    dialog._ref_objective_label = "20x"

    suffix = dialog._tre_physical_suffix(4.0)
    tooltip = dialog._build_tre_tooltip(4.0)

    assert "(20x)" in suffix
    assert "20x" in tooltip and "◀ this slide" in tooltip
    assert "This slide TRE:" in tooltip



def test_suggested_rows_do_not_enable_fit_or_apply_until_accepted(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    dialog._suggested_pairs = [
        SuggestedLandmark((10.0, 10.0), (12.0, 12.0), "ORB", 1.0, 0.8, True, True),
        SuggestedLandmark((50.0, 50.0), (55.0, 55.0), "ORB", 1.1, 0.7, True, True),
        SuggestedLandmark((100.0, 100.0), (108.0, 108.0), "ORB", 1.2, 0.6, False, True),
    ]
    dialog._refresh_table()
    dialog._refresh_markers()
    dialog._update_action_states()

    assert dialog._fit_btn.isEnabled() is False
    assert dialog._apply_btn.isEnabled() is False

    dialog._on_accept_all_suggested()

    assert len(dialog._ref_pts) == 3
    assert len(dialog._suggested_pairs) == 0
    assert dialog._fit_btn.isEnabled() is True
    assert dialog._apply_btn.isEnabled() is True



def test_delete_selected_handles_mixed_rows(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    dialog._ref_pts = [(10.0, 10.0)]
    dialog._mov_pts = [(11.0, 11.0)]
    dialog._suggested_pairs = [SuggestedLandmark((20.0, 20.0), (21.0, 21.0), "ORB", 1.0, 0.8, True, True)]
    dialog._refresh_table()
    dialog._refresh_markers()

    dialog._table.selectRow(1)
    dialog._on_delete_selected()

    assert dialog._ref_pts == [(10.0, 10.0)]
    assert dialog._mov_pts == [(11.0, 11.0)]
    assert dialog._suggested_pairs == []



def test_suggest_points_shows_progress_updates(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    messages = []

    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.landmark_suggester.suggest_landmarks",
        lambda *args, **kwargs: (
            kwargs["status_cb"]("Loading thumbnails?"),
            kwargs["status_cb"]("Refining candidates with NCC?"),
            [SuggestedLandmark((10.0, 10.0), (12.0, 12.0), "ORB", 1.0, 0.8, True, True)],
        )[-1],
    )
    monkeypatch.setattr(
        dialog,
        "_create_busy_progress_dialog",
        lambda text: types.SimpleNamespace(show=lambda: None, close=lambda: None, deleteLater=lambda: None),
    )
    monkeypatch.setattr(dialog, "_update_busy_progress_dialog", lambda progress, text: messages.append(text))

    dialog._on_suggest_points()

    assert messages[0].startswith("Preparing Suggest Points")
    assert any(msg.startswith("Loading thumbnails") for msg in messages)
    assert any(msg.startswith("Refining candidates with NCC") for msg in messages)
    assert len(dialog._suggested_pairs) == 1


def test_suggest_points_warns_when_slide_paths_are_missing(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *args, **kwargs: messages.append((args[1], args[2])) or QMessageBox.StandardButton.Ok))
    dialog._ref_path = ""

    dialog._on_suggest_points()

    assert messages == [("Suggest Points", "Slide paths are not available for landmark suggestion.")]


def test_suggest_points_shows_error_dialog_when_suggester_fails(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *args, **kwargs: errors.append((args[1], args[2])) or QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.landmark_suggester.suggest_landmarks",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    monkeypatch.setattr(
        dialog,
        "_create_busy_progress_dialog",
        lambda text: types.SimpleNamespace(show=lambda: None, close=lambda: None, deleteLater=lambda: None),
    )
    monkeypatch.setattr(dialog, "_update_busy_progress_dialog", lambda progress, text: None)

    dialog._on_suggest_points()

    assert errors == [("Suggest Points", "Failed to suggest landmarks:\nboom")]


def test_suggest_points_shows_empty_result_reason(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    infos = []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *args, **kwargs: infos.append((args[1], args[2])) or QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.landmark_suggester.suggest_landmarks",
        lambda *args, **kwargs: kwargs["summary"].update(reason="No overlap") or [],
    )
    monkeypatch.setattr(
        dialog,
        "_create_busy_progress_dialog",
        lambda text: types.SimpleNamespace(show=lambda: None, close=lambda: None, deleteLater=lambda: None),
    )
    monkeypatch.setattr(dialog, "_update_busy_progress_dialog", lambda progress, text: None)

    dialog._on_suggest_points()

    assert infos == [("Suggest Points", "No suggestions were created.\n\nReason: No overlap")]


def test_suggest_point_sets_loads_selected_set(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    messages = []

    set_a_points = [
        SuggestedLandmark((10.0, 10.0), (12.0, 12.0), "ORB", 1.0, 0.7, True, True),
        SuggestedLandmark((40.0, 40.0), (42.0, 42.0), "ORB", 1.1, 0.6, True, True),
        SuggestedLandmark((70.0, 70.0), (72.0, 72.0), "ORB", 1.2, 0.5, True, True),
    ]
    set_b_points = [
        SuggestedLandmark((100.0, 100.0), (104.0, 104.0), "SIFT", 0.9, 0.8, True, True),
        SuggestedLandmark((150.0, 140.0), (154.0, 144.0), "SIFT", 1.0, 0.7, True, True),
        SuggestedLandmark((190.0, 180.0), (194.0, 184.0), "SIFT", 1.1, 0.6, True, True),
    ]
    sets = [
        SuggestedLandmarkSet(
            name="Balanced",
            suggestions=set_a_points,
            detector_name="ORB",
            matched_features=20,
            ransac_inliers=10,
            mean_ncc=0.6,
            tre_loo_mean=15.0,
            tre_loo_p90=20.0,
            tre_loo_dists=[15.0, 14.0, 16.0],
            working_thumb_size=8192,
        ),
        SuggestedLandmarkSet(
            name="High Recall",
            suggestions=set_b_points,
            detector_name="SIFT",
            matched_features=24,
            ransac_inliers=12,
            mean_ncc=0.7,
            tre_loo_mean=10.0,
            tre_loo_p90=13.0,
            tre_loo_dists=[10.0, 9.0, 11.0],
            working_thumb_size=12000,
        ),
    ]

    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.landmark_suggester.suggest_landmark_sets",
        lambda *args, **kwargs: (
            kwargs["status_cb"]("Generating set candidates?"),
            kwargs["summary"].update(
                attempted_presets=6,
                generated_sets=2,
                best_tre_loo_mean=10.0,
                best_tre_loo_p90=13.0,
            ),
            sets,
        )[-1],
    )
    monkeypatch.setattr(
        dialog,
        "_create_busy_progress_dialog",
        lambda text: types.SimpleNamespace(show=lambda: None, close=lambda: None, deleteLater=lambda: None),
    )
    monkeypatch.setattr(dialog, "_update_busy_progress_dialog", lambda progress, text: messages.append(text))
    monkeypatch.setattr(dialog, "_pick_suggested_set", lambda suggested_sets: suggested_sets[1])

    dialog._on_suggest_point_sets()

    assert messages[0].startswith("Preparing Suggest Point Sets")
    assert any(msg.startswith("Generating set candidates") for msg in messages)
    assert len(dialog._suggested_sets) == 2
    assert dialog._suggested_pairs == set_b_points


def test_suggest_point_sets_shows_error_dialog_when_generation_fails(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *args, **kwargs: errors.append((args[1], args[2])) or QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.landmark_suggester.suggest_landmark_sets",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("set boom")),
    )
    monkeypatch.setattr(
        dialog,
        "_create_busy_progress_dialog",
        lambda text: types.SimpleNamespace(show=lambda: None, close=lambda: None, deleteLater=lambda: None),
    )
    monkeypatch.setattr(dialog, "_update_busy_progress_dialog", lambda progress, text: None)

    dialog._on_suggest_point_sets()

    assert errors == [("Suggest Point Sets", "Failed to suggest landmark sets:\nset boom")]


def test_suggest_point_sets_shows_empty_result_reason(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    infos = []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *args, **kwargs: infos.append((args[1], args[2])) or QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.landmark_suggester.suggest_landmark_sets",
        lambda *args, **kwargs: kwargs["summary"].update(reason="All presets failed") or [],
    )
    monkeypatch.setattr(
        dialog,
        "_create_busy_progress_dialog",
        lambda text: types.SimpleNamespace(show=lambda: None, close=lambda: None, deleteLater=lambda: None),
    )
    monkeypatch.setattr(dialog, "_update_busy_progress_dialog", lambda progress, text: None)

    dialog._on_suggest_point_sets()

    assert infos == [("Suggest Point Sets", "No suggestion sets were created.\n\nReason: All presets failed")]


def test_suggest_point_sets_cancels_without_mutating_selection(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    suggested = [
        SuggestedLandmarkSet(
            name="Balanced",
            suggestions=[SuggestedLandmark((10.0, 10.0), (12.0, 12.0), "ORB", 1.0, 0.7, True, True)],
            detector_name="ORB",
            matched_features=12,
            ransac_inliers=8,
            mean_ncc=0.7,
            tre_loo_mean=5.0,
            tre_loo_p90=6.0,
            tre_loo_dists=[5.0],
            working_thumb_size=8192,
        )
    ]
    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.landmark_suggester.suggest_landmark_sets",
        lambda *args, **kwargs: suggested,
    )
    monkeypatch.setattr(dialog, "_pick_suggested_set", lambda suggested_sets: None)
    monkeypatch.setattr(
        dialog,
        "_create_busy_progress_dialog",
        lambda text: types.SimpleNamespace(show=lambda: None, close=lambda: None, deleteLater=lambda: None),
    )
    monkeypatch.setattr(dialog, "_update_busy_progress_dialog", lambda progress, text: None)

    dialog._on_suggest_point_sets()

    assert dialog._suggested_sets == []
    assert dialog._suggested_pairs == []


def test_update_fold_risk_clears_warning_when_stats_missing(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    dialog._fold_warning_lbl.setText("existing warning")
    dialog._fold_warning_lbl.show()

    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.visual_qa.compute_tps_jacobian_stats",
        lambda *args, **kwargs: None,
    )

    dialog._update_fold_risk(object(), show_message=True, fit_signature=((1,),))

    assert dialog._last_jacobian_stats is None
    assert dialog._fold_warning_lbl.text() == ""
    assert dialog._fold_warning_lbl.isHidden() is True


def test_update_fold_risk_shows_label_and_warning_once_per_signature(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *args, **kwargs: warnings.append((args[1], args[2])) or QMessageBox.StandardButton.Ok))
    stats = {
        "has_folds": True,
        "n_fold": 12,
        "pct_fold": 3.5,
        "roi_width": 100,
        "roi_height": 80,
        "roi_origin_x": 5,
        "roi_origin_y": 7,
        "roi_step_px": 4,
        "mean_j": 0.85,
        "min_j": -0.10,
        "max_j": 1.20,
    }
    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.visual_qa.compute_tps_jacobian_stats",
        lambda *args, **kwargs: stats,
    )

    fit_signature = ((1.0, 2.0),)
    dialog._update_fold_risk(object(), show_message=True, fit_signature=fit_signature)
    dialog._update_fold_risk(object(), show_message=True, fit_signature=fit_signature)

    assert dialog._last_jacobian_stats == stats
    assert "Fold risk in landmark ROI preview: 12 pixels (3.50%)" in dialog._fold_warning_lbl.text()
    assert "Jacobian preview over landmark ROI" in dialog._fold_warning_lbl.toolTip()
    assert dialog._fold_warning_lbl.isHidden() is False
    assert warnings == [
        (
            "Topology Inversions Detected",
            "12 fold pixels detected (3.50%) in the landmark ROI preview.\n"
            "The TPS deformation field contains topology inversions. "
            "Consider adding more landmarks or increasing regularization.",
        )
    ]


def test_update_fold_risk_clears_label_without_warning_when_no_folds(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    dialog._fold_warning_lbl.setText("existing warning")
    dialog._fold_warning_lbl.show()
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *args, **kwargs: warnings.append(args) or QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.visual_qa.compute_tps_jacobian_stats",
        lambda *args, **kwargs: {"has_folds": False},
    )

    dialog._update_fold_risk(object(), show_message=True, fit_signature=((2,),))

    assert dialog._fold_warning_lbl.text() == ""
    assert dialog._fold_warning_lbl.isHidden() is True
    assert warnings == []



def test_apply_save_persists_only_confirmed_rows(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair, db_session) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    dialog._ref_pts = [(10.0, 10.0), (20.0, 20.0), (30.0, 30.0)]
    dialog._mov_pts = [(12.0, 12.0), (22.0, 22.0), (32.0, 32.0)]
    dialog._suggested_pairs = [SuggestedLandmark((40.0, 40.0), (42.0, 42.0), "ORB", 1.0, 0.8, True, True)]

    monkeypatch.setattr(dialog, "_fit_current", lambda show_fold_warning=True: object())
    monkeypatch.setattr(dialog, "_save_warp_field_to_db", lambda wf, commit=True: None)

    dialog._on_apply_save()

    rows = db_session.query(WsiLandmark).order_by(WsiLandmark.order_idx).all()
    assert [(row.ref_x, row.ref_y, row.mov_x, row.mov_y) for row in rows] == [
        (10.0, 10.0, 12.0, 12.0),
        (20.0, 20.0, 22.0, 22.0),
        (30.0, 30.0, 32.0, 32.0),
    ]


def test_apply_save_rolls_back_landmarks_when_warp_save_fails(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair, db_session) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    dialog._ref_pts = [(10.0, 10.0), (20.0, 20.0), (30.0, 30.0)]
    dialog._mov_pts = [(12.0, 12.0), (22.0, 22.0), (32.0, 32.0)]

    monkeypatch.setattr(dialog, "_fit_current", lambda show_fold_warning=True: object())

    def _fail_save(_wf, commit=True):
        raise RuntimeError("boom")

    monkeypatch.setattr(dialog, "_save_warp_field_to_db", _fail_save)

    dialog._on_apply_save()

    rows = db_session.query(WsiLandmark).order_by(WsiLandmark.order_idx).all()
    assert rows == []


def test_apply_save_persists_auto_selected_landmark_metrics(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
    landmark_pair,
    db_session,
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    set_points = [
        SuggestedLandmark((10.0, 10.0), (12.0, 12.0), "SIFT", 1.0, 0.8, True, True),
        SuggestedLandmark((20.0, 20.0), (22.0, 22.0), "SIFT", 1.1, 0.7, True, True),
        SuggestedLandmark((30.0, 30.0), (32.0, 32.0), "SIFT", 1.2, 0.6, True, True),
    ]
    selected_set = SuggestedLandmarkSet(
        name="Balanced",
        suggestions=set_points,
        detector_name="SIFT",
        matched_features=120,
        ransac_inliers=42,
        mean_ncc=0.71,
        tre_loo_mean=9.5,
        tre_loo_p90=12.0,
        tre_loo_dists=[8.0, 9.0, 11.5],
        working_thumb_size=8192,
    )
    dialog._capture_selected_set_context(selected_set)

    dialog._ref_pts = [(10.0, 10.0), (20.0, 20.0), (30.0, 30.0)]
    dialog._mov_pts = [(12.0, 12.0), (22.0, 22.0), (32.0, 32.0)]
    dialog._last_tre = 4.0
    dialog._last_loo_dists = [2.0, 4.0, 6.0]

    monkeypatch.setattr(dialog, "_fit_current", lambda show_fold_warning=True: object())
    monkeypatch.setattr(dialog, "_save_warp_field_to_db", lambda wf, commit=True: None)

    dialog._on_apply_save()

    row = db_session.query(WsiSelectedLandmarkSetMetric).one()
    assert row.stats_source == "auto_selected"
    assert row.detector_name == "SIFT"
    assert row.points_count == 3
    assert row.mean_ncc == pytest.approx(0.71)
    assert row.inliers == 42
    assert row.thumb_size == 8192


def test_apply_save_recomputes_landmark_metrics_after_manual_edit(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
    landmark_pair,
    db_session,
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    set_points = [
        SuggestedLandmark((10.0, 10.0), (12.0, 12.0), "ORB", 1.0, 0.8, True, True),
        SuggestedLandmark((20.0, 20.0), (22.0, 22.0), "ORB", 1.1, 0.7, True, True),
        SuggestedLandmark((30.0, 30.0), (32.0, 32.0), "ORB", 1.2, 0.6, True, True),
    ]
    selected_set = SuggestedLandmarkSet(
        name="High Recall",
        suggestions=set_points,
        detector_name="ORB",
        matched_features=90,
        ransac_inliers=35,
        mean_ncc=0.66,
        tre_loo_mean=11.0,
        tre_loo_p90=14.0,
        tre_loo_dists=[9.0, 11.0, 13.0],
        working_thumb_size=12000,
    )
    dialog._capture_selected_set_context(selected_set)

    warning_messages = []

    def _warn(*args, **kwargs):
        warning_messages.append(str(args[2]) if len(args) > 2 else "")
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(_warn))

    dialog._ref_pts = [(10.0, 10.0), (20.0, 20.0), (30.0, 30.0)]
    dialog._mov_pts = [(12.0, 12.0), (24.0, 24.0), (32.0, 32.0)]
    dialog._last_tre = 5.5
    dialog._last_loo_dists = [4.0, 5.0, 7.5]

    monkeypatch.setattr(dialog, "_fit_current", lambda show_fold_warning=True: object())
    monkeypatch.setattr(dialog, "_save_warp_field_to_db", lambda wf, commit=True: None)

    dialog._on_apply_save()

    row = db_session.query(WsiSelectedLandmarkSetMetric).one()
    assert row.stats_source == "manual_recomputed"
    assert row.detector_name == "auto->manual"
    assert row.mean_ncc is None
    assert row.inliers is None
    assert row.thumb_size == 12000
    assert any("Statistics will be recalculated" in msg for msg in warning_messages)


def test_apply_save_persists_manual_landmark_metrics_without_selected_set(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
    landmark_pair,
    db_session,
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    dialog._ref_pts = [(10.0, 10.0), (20.0, 20.0), (30.0, 30.0)]
    dialog._mov_pts = [(12.0, 12.0), (22.0, 22.0), (32.0, 32.0)]
    dialog._last_tre = 3.0
    dialog._last_loo_dists = [2.0, 3.0, 4.0]

    monkeypatch.setattr(dialog, "_fit_current", lambda show_fold_warning=True: object())
    monkeypatch.setattr(dialog, "_save_warp_field_to_db", lambda wf, commit=True: None)

    dialog._on_apply_save()

    row = db_session.query(WsiSelectedLandmarkSetMetric).one()
    assert row.stats_source == "manual_recomputed"
    assert row.detector_name == "manual"
    assert row.mean_ncc is None
    assert row.inliers is None
    assert row.thumb_size is None


def test_clear_saved_alignment_also_removes_saved_landmark_metrics(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
    landmark_pair,
    db_session,
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    ref, mov = landmark_pair

    metric = WsiSelectedLandmarkSetMetric(
        moving_wsi_id=mov.id,
        ref_wsi_id=ref.id,
        set_name="Balanced",
        points_count=3,
        tre_loo_mean=4.0,
        tre_loo_p90=6.0,
        mean_ncc=0.7,
        inliers=20,
        detector_name="SIFT",
        thumb_size=8192,
        stats_source="auto_selected",
    )
    db_session.add(metric)
    db_session.commit()

    dialog._ref_pts = [(10.0, 10.0), (20.0, 20.0), (30.0, 30.0)]
    dialog._mov_pts = [(12.0, 12.0), (22.0, 22.0), (32.0, 32.0)]
    dialog._has_saved_alignment = True

    dialog._clear_saved_alignment()

    remaining = db_session.query(WsiSelectedLandmarkSetMetric).all()
    assert remaining == []

def test_apply_button_click_triggers_save_and_signal(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair, db_session) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    dialog._ref_pts = [(10.0, 10.0), (20.0, 20.0), (30.0, 30.0)]
    dialog._mov_pts = [(12.0, 12.0), (22.0, 22.0), (32.0, 32.0)]
    dialog._refresh_table()
    dialog._refresh_markers()
    dialog._update_action_states()

    warp_field = object()
    monkeypatch.setattr(dialog, "_fit_current", lambda show_fold_warning=True: warp_field)
    monkeypatch.setattr(dialog, "_save_warp_field_to_db", lambda wf, commit=True: None)

    dialog.show()

    with qtbot.waitSignal(dialog.tps_applied, timeout=1000) as blocker:
        dialog._apply_btn.click()

    rows = db_session.query(WsiLandmark).order_by(WsiLandmark.order_idx).all()
    assert [(row.ref_x, row.ref_y, row.mov_x, row.mov_y) for row in rows] == [
        (10.0, 10.0, 12.0, 12.0),
        (20.0, 20.0, 22.0, 22.0),
        (30.0, 30.0, 32.0, 32.0),
    ]
    assert blocker.args == [landmark_pair[1].id, landmark_pair[0].id, warp_field]
    assert dialog.result() == dialog.DialogCode.Accepted

def test_zoom_together_uses_fit_relative_zoom_levels(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))

    dialog._ref_view._base_zoom = 0.25
    dialog._mov_view._base_zoom = 0.50
    dialog._ref_view.resetTransform()
    dialog._mov_view.resetTransform()
    dialog._ref_view.scale(0.50, 0.50)
    dialog._mov_view.scale(0.50, 0.50)

    dialog._on_ref_zoom_changed(dialog._ref_view.current_zoom_ratio())

    assert dialog._ref_view.current_zoom_ratio() == pytest.approx(2.0)
    assert dialog._mov_view.current_zoom_ratio() == pytest.approx(dialog._ref_view.current_zoom_ratio())
    assert dialog._mov_view.current_zoom() == pytest.approx(1.0)


def test_zoom_together_toggle_syncs_current_zoom_immediately(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))

    dialog._zoom_together_chk.setChecked(False)
    dialog._ref_view._base_zoom = 0.25
    dialog._mov_view._base_zoom = 0.50
    dialog._ref_view.resetTransform()
    dialog._mov_view.resetTransform()
    dialog._ref_view.scale(0.625, 0.625)
    dialog._mov_view.scale(0.375, 0.375)

    dialog._zoom_together_chk.setChecked(True)

    assert dialog._ref_view.current_zoom_ratio() == pytest.approx(2.5)
    assert dialog._mov_view.current_zoom_ratio() == pytest.approx(dialog._ref_view.current_zoom_ratio())
    assert dialog._mov_view.current_zoom() == pytest.approx(1.25)


def test_table_selection_highlights_landmark_in_both_views(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    dialog._ref_pts = [(10.0, 10.0)]
    dialog._mov_pts = [(20.0, 20.0)]
    dialog._refresh_table()
    dialog._refresh_markers()

    dialog._table.selectRow(0)
    dialog._on_table_selection_changed()

    assert len(dialog._ref_view._selected_marker) == 2
    assert len(dialog._mov_view._selected_marker) == 2
def test_refresh_markers_labels_confirmed_pairs_in_both_views(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    dialog._ref_pts = [(10.0, 10.0), (20.0, 20.0)]
    dialog._mov_pts = [(11.0, 11.0), (21.0, 21.0)]

    dialog._refresh_markers()

    assert [text.toPlainText() for _, text, _ in dialog._ref_view._markers] == ["1", "2"]
    assert [text.toPlainText() for _, text, _ in dialog._mov_view._markers] == ["1", "2"]

def test_confirmed_marker_labels_are_red_bold_and_centered_on_pin_head(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    dialog._ref_pts = [(10.0, 10.0)]
    dialog._mov_pts = [(11.0, 11.0)]

    dialog._refresh_markers()

    _, text, _ = dialog._ref_view._markers[0]
    assert text is not None
    assert text.defaultTextColor() == QColor(220, 20, 60)
    assert text.font().weight() == QFont.Weight.Bold
    expected_y = 10.0 - max(12.0, 8.0 * 1.8) - max(5.0, 8.0 * 0.7) - text.boundingRect().height() * 0.5
    assert text.pos().y() == pytest.approx(expected_y)



def test_table_selection_dims_other_pairs_while_keeping_selected_pair_emphasized(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, landmark_pair) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair, initial_affine=np.eye(2, 3))
    dialog._ref_pts = [(10.0, 10.0), (20.0, 20.0)]
    dialog._mov_pts = [(11.0, 11.0), (21.0, 21.0)]
    dialog._refresh_table()
    dialog._refresh_markers()

    dialog._table.selectRow(1)
    dialog._on_table_selection_changed()

    first_ref_ellipse, first_ref_text, first_ref_pin = dialog._ref_view._markers[0]
    second_ref_ellipse, second_ref_text, second_ref_pin = dialog._ref_view._markers[1]
    first_mov_ellipse, first_mov_text, first_mov_pin = dialog._mov_view._markers[0]
    second_mov_ellipse, second_mov_text, second_mov_pin = dialog._mov_view._markers[1]

    assert first_ref_ellipse.opacity() == pytest.approx(0.35)
    assert first_ref_text.opacity() == pytest.approx(0.35)
    assert first_ref_pin.opacity() == pytest.approx(0.35)
    assert second_ref_ellipse.opacity() == pytest.approx(1.0)
    assert second_ref_text.opacity() == pytest.approx(1.0)
    assert second_ref_pin.opacity() == pytest.approx(1.0)
    assert first_mov_ellipse.opacity() == pytest.approx(0.35)
    assert first_mov_text.opacity() == pytest.approx(0.35)
    assert first_mov_pin.opacity() == pytest.approx(0.35)
    assert second_mov_ellipse.opacity() == pytest.approx(1.0)
    assert second_mov_text.opacity() == pytest.approx(1.0)
    assert second_mov_pin.opacity() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Auto-λ (CV) GUI tests
# ---------------------------------------------------------------------------

def _add_confirmed_landmarks(dialog, n: int) -> None:
    """Add n synthetic confirmed landmarks spaced across a 10000×10000 grid."""
    rng = np.random.default_rng(99)
    src = rng.uniform(500.0, 9500.0, (n, 2)).tolist()
    dst = [(x + 500.0, y - 300.0) for x, y in src]
    dialog._ref_pts = [tuple(p) for p in dst]
    dialog._mov_pts = [tuple(p) for p in src]
    dialog._refresh_table()
    dialog._update_action_states()


def test_auto_lambda_btn_disabled_with_fewer_than_4_confirmed(
    qtbot, monkeypatch, project_manager, landmark_pair
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair)
    for n in (0, 1, 2, 3):
        _add_confirmed_landmarks(dialog, n)
        assert not dialog._auto_lambda_btn.isEnabled(), (
            f"Expected button disabled for n={n} confirmed landmarks"
        )


def test_auto_lambda_btn_enabled_with_4_or_more_confirmed(
    qtbot, monkeypatch, project_manager, landmark_pair
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair)
    _add_confirmed_landmarks(dialog, 4)
    assert dialog._auto_lambda_btn.isEnabled()


def test_on_auto_lambda_shows_info_when_fewer_than_4_landmarks(
    qtbot, monkeypatch, project_manager, landmark_pair
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair)
    _add_confirmed_landmarks(dialog, 3)

    shown: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "information",
        staticmethod(lambda *a, **kw: shown.append(a[2]) or QMessageBox.StandardButton.Ok),
    )

    dialog._on_auto_lambda()

    assert len(shown) == 1
    assert "4" in shown[0]


def _mock_progress_dialog(monkeypatch) -> None:
    """Replace QProgressDialog with a no-op stub to avoid Qt/COM warnings in tests."""
    import wsi_align_and_analyse.gui.dialogs.landmark_dialog as _ld_mod

    class _FakeProgress:
        def __init__(self, *a, **kw): pass
        def setWindowTitle(self, *a): pass
        def setWindowModality(self, *a): pass
        def setMinimumDuration(self, *a): pass
        def setValue(self, *a): pass
        def show(self): pass
        def close(self): pass
        def deleteLater(self): pass
        def wasCanceled(self): return False

    monkeypatch.setattr(_ld_mod, "QProgressDialog", _FakeProgress)


def test_on_auto_lambda_applies_optimal_lambda_on_accept(
    qtbot, monkeypatch, project_manager, landmark_pair
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair)
    _add_confirmed_landmarks(dialog, 10)
    _mock_progress_dialog(monkeypatch)

    # Fake CV results: λ=5.0 has the lowest mean
    fake_results = {
        lam: {"mean": 10.0 - (1.0 if lam == 5.0 else 0.0), "median": 9.0, "p90": 12.0, "max": 15.0, "per_point": [9.0] * 10}
        for lam in [0.001, 0.01, 0.1, 1.0, 5.0, 10.0]
    }
    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.warp_field.compute_loo_tre_for_lambdas",
        lambda *a, **kw: fake_results,
    )
    # Patch _show_lambda_cv_dialog to simulate user clicking Apply
    applied: list = []

    def _fake_show(results, lambdas, rec):
        applied.append(rec)
        dialog._reg_spin.setValue(rec)

    monkeypatch.setattr(dialog, "_show_lambda_cv_dialog", _fake_show)

    dialog._on_auto_lambda()

    assert len(applied) == 1
    assert applied[0] == pytest.approx(5.0)
    assert dialog._reg_spin.value() == pytest.approx(5.0)


def test_on_auto_lambda_does_not_change_lambda_on_cancel(
    qtbot, monkeypatch, project_manager, landmark_pair
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair)
    _add_confirmed_landmarks(dialog, 6)
    dialog._reg_spin.setValue(0.1)
    _mock_progress_dialog(monkeypatch)

    fake_results = {
        lam: {"mean": 8.0, "median": 7.0, "p90": 10.0, "max": 12.0, "per_point": [8.0] * 6}
        for lam in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    }
    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.warp_field.compute_loo_tre_for_lambdas",
        lambda *a, **kw: fake_results,
    )
    # Simulate user clicking Cancel — do NOT modify reg_spin
    monkeypatch.setattr(dialog, "_show_lambda_cv_dialog", lambda *a: None)

    dialog._on_auto_lambda()

    assert dialog._reg_spin.value() == pytest.approx(0.1)


def test_show_lambda_cv_dialog_accept_sets_reg_spin(
    qtbot, monkeypatch, project_manager, landmark_pair
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair)
    _add_confirmed_landmarks(dialog, 6)
    dialog._reg_spin.setValue(0.0)

    results = {
        lam: {"mean": 5.0 + lam, "median": 4.0, "p90": 7.0, "max": 9.0, "per_point": [5.0] * 6}
        for lam in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    }
    rec = 0.001  # lowest mean

    # Simulate user accepting the dialog
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
    # Suppress the Fit TPS call that follows accept
    monkeypatch.setattr(dialog, "_fit_current", lambda **kw: None)

    dialog._show_lambda_cv_dialog(results, list(results.keys()), rec)

    assert dialog._reg_spin.value() == pytest.approx(rec)


# ---------------------------------------------------------------------------
# Clean Outliers GUI tests
# ---------------------------------------------------------------------------

def _fake_rejection_result(n_original: int, bad_indices: list[int]) -> dict:
    """Build a fake iterative_loo_rejection result dict."""
    kept = [i for i in range(n_original) if i not in bad_indices]
    return {
        "kept_src": np.zeros((len(kept), 2)),
        "kept_dst": np.zeros((len(kept), 2)),
        "kept_indices": kept,
        "n_removed": len(bad_indices),
        "converged": True,
        "removal_log": [
            {
                "iteration": 1,
                "n_before": n_original,
                "n_removed": len(bad_indices),
                "threshold_px": 20.0,
                "median_loo_px": 10.0,
                "mean_loo_px": 12.0,
            }
        ],
    }


def test_clean_outliers_btn_disabled_with_fewer_than_4_confirmed(
    qtbot, monkeypatch, project_manager, landmark_pair
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair)
    for n in (0, 1, 2, 3):
        _add_confirmed_landmarks(dialog, n)
        assert not dialog._clean_outliers_btn.isEnabled(), (
            f"Expected disabled for n={n}"
        )


def test_clean_outliers_btn_enabled_with_4_or_more_confirmed(
    qtbot, monkeypatch, project_manager, landmark_pair
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair)
    _add_confirmed_landmarks(dialog, 4)
    assert dialog._clean_outliers_btn.isEnabled()


def test_on_clean_outliers_shows_info_when_fewer_than_4(
    qtbot, monkeypatch, project_manager, landmark_pair
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair)
    _add_confirmed_landmarks(dialog, 3)
    shown: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "information",
        staticmethod(lambda *a, **kw: shown.append(a[2]) or QMessageBox.StandardButton.Ok),
    )
    dialog._on_clean_outliers()
    assert len(shown) == 1
    assert "4" in shown[0]


def test_on_clean_outliers_shows_info_when_nothing_removed(
    qtbot, monkeypatch, project_manager, landmark_pair
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair)
    _add_confirmed_landmarks(dialog, 8)
    _mock_progress_dialog(monkeypatch)

    # No outliers found
    no_removal = {
        "kept_src": np.zeros((8, 2)), "kept_dst": np.zeros((8, 2)),
        "kept_indices": list(range(8)), "n_removed": 0,
        "converged": True, "removal_log": [],
    }
    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.warp_field.iterative_loo_rejection",
        lambda *a, **kw: no_removal,
    )
    shown: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "information",
        staticmethod(lambda *a, **kw: shown.append(a[2]) or QMessageBox.StandardButton.Ok),
    )
    dialog._on_clean_outliers()
    assert any("No outlier" in s for s in shown)


def test_on_clean_outliers_removes_bad_points_on_accept(
    qtbot, monkeypatch, project_manager, landmark_pair
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair)
    n = 8
    _add_confirmed_landmarks(dialog, n)
    bad = [2, 5]
    _mock_progress_dialog(monkeypatch)

    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.warp_field.iterative_loo_rejection",
        lambda *a, **kw: _fake_rejection_result(n, bad),
    )
    fit_called: list[bool] = []
    monkeypatch.setattr(dialog, "_fit_current", lambda **kw: fit_called.append(True))
    monkeypatch.setattr(dialog, "_show_clean_outliers_dialog", lambda result, n_orig: (
        # Simulate user accepting: apply kept_indices
        setattr(dialog, "_ref_pts", [dialog._ref_pts[i] for i in result["kept_indices"]]),
        setattr(dialog, "_mov_pts", [dialog._mov_pts[i] for i in result["kept_indices"]]),
        fit_called.append(True),
    ))

    dialog._on_clean_outliers()

    assert len(fit_called) >= 1


def test_on_clean_outliers_does_not_change_on_cancel(
    qtbot, monkeypatch, project_manager, landmark_pair
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair)
    n = 8
    _add_confirmed_landmarks(dialog, n)
    _mock_progress_dialog(monkeypatch)

    monkeypatch.setattr(
        "wsi_align_and_analyse.logic.warp_field.iterative_loo_rejection",
        lambda *a, **kw: _fake_rejection_result(n, [1, 3]),
    )
    # Cancel: _show_clean_outliers_dialog does nothing
    monkeypatch.setattr(dialog, "_show_clean_outliers_dialog", lambda *a: None)

    original_n = len(dialog._ref_pts)
    dialog._on_clean_outliers()
    assert len(dialog._ref_pts) == original_n


def test_show_clean_outliers_dialog_accept_removes_pts_and_fits(
    qtbot, monkeypatch, project_manager, landmark_pair
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair)
    n = 10
    _add_confirmed_landmarks(dialog, n)
    bad = [0, 4, 7]
    result = _fake_rejection_result(n, bad)

    fit_called: list[bool] = []
    monkeypatch.setattr(dialog, "_fit_current", lambda **kw: fit_called.append(True))
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.DialogCode.Accepted)

    dialog._show_clean_outliers_dialog(result, n)

    assert len(dialog._ref_pts) == n - len(bad)
    assert len(dialog._mov_pts) == n - len(bad)
    assert len(fit_called) == 1


def test_show_clean_outliers_dialog_cancel_leaves_pts_unchanged(
    qtbot, monkeypatch, project_manager, landmark_pair
) -> None:
    dialog = _build_dialog(qtbot, monkeypatch, project_manager, landmark_pair)
    n = 10
    _add_confirmed_landmarks(dialog, n)
    result = _fake_rejection_result(n, [1, 2])

    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.DialogCode.Rejected)

    dialog._show_clean_outliers_dialog(result, n)

    assert len(dialog._ref_pts) == n
