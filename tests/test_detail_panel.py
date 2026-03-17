from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import json

import pytest
from PyQt6.QtCore import QItemSelectionModel, QPoint, Qt
from PyQt6.QtWidgets import QCheckBox, QDialog, QMenu, QMessageBox

from wsi_align_and_analyse.db.models import Feature, ProcessingStat, ProcessingStatWSI, Project, WsiFile, WsiImportedMetadata, WsiTpsWarpField
from wsi_align_and_analyse.gui.detail_panel import DetailPanel
from wsi_align_and_analyse.gui.detail_panels.alignment_panel import AlignmentPanel


@pytest.fixture

def detail_project(project_manager, db_session, tmp_path):
    project = Project(name="proj", status="active")
    db_session.add(project)
    db_session.flush()
    ref_path = tmp_path / "ref.svs"
    mov_path = tmp_path / "mov.svs"
    ref_path.write_text("ref", encoding="utf-8")
    mov_path.write_text("mov", encoding="utf-8")
    ref = WsiFile(path=str(ref_path), project_id=project.id)
    mov = WsiFile(path=str(mov_path), project_id=project.id)
    db_session.add_all([ref, mov])
    db_session.commit()
    return project, ref, mov



def _row_checkbox(panel: DetailPanel, row: int) -> QCheckBox:
    cell_widget = panel.wsi_list_panel.wsi_table.cellWidget(row, 0)
    assert cell_widget is not None
    checkbox = cell_widget.findChild(QCheckBox)
    assert checkbox is not None
    return checkbox


def _load_panel_with_project(panel: DetailPanel, project_manager, project, ref, mov, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(panel, "_update_classes_list", lambda _wsi_id: None)
    monkeypatch.setattr(project_manager, "get_project_by_id", lambda project_id: project if project_id == project.id else None)
    monkeypatch.setattr(project_manager, "get_wsi_files_by_project", lambda project_id: [ref, mov] if project_id == project.id else [])
    panel.load_project_details(project.id)



def test_load_project_details_preserves_checked_and_selected_rows(qtbot, project_manager, detail_project, monkeypatch: pytest.MonkeyPatch) -> None:
    project, ref, mov = detail_project
    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    monkeypatch.setattr(panel, "_update_classes_list", lambda _wsi_id: None)
    monkeypatch.setattr(project_manager, "get_project_by_id", lambda project_id: project if project_id == project.id else None)
    monkeypatch.setattr(project_manager, "get_wsi_files_by_project", lambda project_id: [ref, mov] if project_id == project.id else [])

    panel.load_project_details(project.id)

    _row_checkbox(panel, 0).setChecked(True)
    _row_checkbox(panel, 1).setChecked(True)
    panel.wsi_list_panel.wsi_table.selectRow(1)

    panel.load_project_details(project.id)

    visible_ids = [info["id"] for info in panel.wsi_list_panel.get_visible_wsi_ids_and_paths()]
    selected_ids = panel.wsi_list_panel.get_selected_wsi_ids()

    assert visible_ids == [ref.id, mov.id]
    assert selected_ids == [mov.id]


def test_wsi_row_tooltip_shows_imported_metadata(
    qtbot,
    project_manager,
    detail_project,
    db_session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project
    meta = WsiImportedMetadata(
        wsi_id=ref.id,
        source_type="qpproj",
        pixel_size_x=0.2736,
        pixel_size_y=0.2736,
        objective_magnification=20.0,
    )
    db_session.add(meta)
    db_session.flush()
    ref.imported_metadata = meta

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    monkeypatch.setattr(panel, "_update_classes_list", lambda _wsi_id: None)
    monkeypatch.setattr(project_manager, "get_project_by_id", lambda project_id: project if project_id == project.id else None)
    monkeypatch.setattr(project_manager, "get_wsi_files_by_project", lambda project_id: [ref, mov] if project_id == project.id else [])

    panel.load_project_details(project.id)

    item = panel.wsi_list_panel.wsi_table.item(0, 1)
    assert item is not None
    tooltip = item.toolTip()
    assert "Imported pixel size: 0.2736 x 0.2736 um/px" in tooltip
    assert "Imported magnification: 20x" in tooltip
    assert "Metadata source: qpproj" in tooltip


def test_load_project_details_uses_local_project_id_for_tps_rows_and_restore(
    qtbot,
    project_manager,
    detail_project,
    db_session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project
    warp_row = WsiTpsWarpField(moving_wsi_id=mov.id, ref_wsi_id=ref.id, n_landmarks=4, regularization=0.0)
    warp_row.set_warp_data(
        {
            "src_pts": [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]],
            "dst_pts": [[1.0, 1.0], [11.0, 1.0], [1.0, 11.0], [11.0, 11.0]],
            "regularization": 0.0,
            "residual_rms": 0.0,
        }
    )
    db_session.add(warp_row)
    db_session.commit()

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    monkeypatch.setattr(panel, "_update_classes_list", lambda _wsi_id: None)

    global_project_id = project.id + 100
    monkeypatch.setattr(
        project_manager,
        "get_project_by_id",
        lambda project_id: project if project_id == global_project_id else None,
    )
    monkeypatch.setattr(
        project_manager,
        "get_wsi_files_by_project",
        lambda project_id: [ref, mov] if project_id == global_project_id else [],
    )

    restored_pairs: list[tuple[int, int, int]] = []

    class DummyViewer:
        def clear_tps_warp_fields(self) -> None:
            return None

        def register_tps_warp_field(self, ref_wsi_id: int, moving_wsi_id: int, warp_field) -> None:
            restored_pairs.append((ref_wsi_id, moving_wsi_id, warp_field.n_landmarks))

        def hide_slide_label(self) -> None:
            return None

    monkeypatch.setattr(panel, "window", lambda: SimpleNamespace(viewer=DummyViewer()))

    panel.load_project_details(global_project_id)

    item = panel.wsi_list_panel.wsi_table.item(1, 1)
    assert item is not None
    assert "TPS landmark alignment saved" in item.toolTip()
    assert restored_pairs == [(ref.id, mov.id, 4)]


def test_on_tps_applied_auto_checks_pair_when_live_ui_has_no_visible_rows(
    qtbot,
    project_manager,
    detail_project,
    db_session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project
    warp_row = WsiTpsWarpField(moving_wsi_id=mov.id, ref_wsi_id=ref.id, n_landmarks=3, regularization=0.0)
    warp_row.set_warp_data(
        {
            "src_pts": [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]],
            "dst_pts": [[1.0, 1.0], [11.0, 1.0], [1.0, 11.0]],
            "regularization": 0.0,
            "residual_rms": 0.0,
        }
    )
    db_session.add(warp_row)
    db_session.commit()

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    monkeypatch.setattr(panel, "_update_classes_list", lambda _wsi_id: None)
    monkeypatch.setattr(project_manager, "get_project_by_id", lambda project_id: project if project_id == project.id else None)
    monkeypatch.setattr(project_manager, "get_wsi_files_by_project", lambda project_id: [ref, mov] if project_id == project.id else [])

    viewer_regs: list[tuple[int, int]] = []

    class DummyViewer:
        def clear_tps_warp_fields(self) -> None:
            return None

        def register_tps_warp_field(self, ref_wsi_id: int, moving_wsi_id: int, warp_field) -> None:
            viewer_regs.append((ref_wsi_id, moving_wsi_id))

        def remove_tps_warp_field(self, ref_wsi_id: int, moving_wsi_id: int) -> None:
            return None

        def hide_slide_label(self) -> None:
            return None

    monkeypatch.setattr(panel, "window", lambda: SimpleNamespace(viewer=DummyViewer()))

    panel.load_project_details(project.id)
    panel.wsi_list_panel.wsi_table.selectRow(1)

    class WarpField:
        n_landmarks = 3

        def __repr__(self) -> str:
            return "<TPSWarpField n_landmarks=3 reg=0.0 res=0.0µm/px>"

    panel._on_tps_applied(mov.id, ref.id, WarpField())

    visible_ids = [info["id"] for info in panel.wsi_list_panel.get_visible_wsi_ids_and_paths()]
    selected_ids = panel.wsi_list_panel.get_selected_wsi_ids()

    assert visible_ids == [ref.id, mov.id]
    assert selected_ids == [mov.id]
    assert (ref.id, mov.id) in viewer_regs


def test_clicked_row_controls_classes_list_when_two_visible_wsis_selected(
    qtbot,
    project_manager,
    detail_project,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project
    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    monkeypatch.setattr(project_manager, "get_project_by_id", lambda project_id: project if project_id == project.id else None)
    monkeypatch.setattr(project_manager, "get_wsi_files_by_project", lambda project_id: [ref, mov] if project_id == project.id else [])

    panel.load_project_details(project.id)

    _row_checkbox(panel, 0).setChecked(True)
    _row_checkbox(panel, 1).setChecked(True)

    calls: list[int | None] = []
    monkeypatch.setattr(panel, "_update_classes_list", lambda wsi_id: calls.append(wsi_id))

    table = panel.wsi_list_panel.wsi_table
    table.selectRow(0)

    idx_row1 = table.model().index(1, 1)
    table.selectionModel().select(
        idx_row1,
        QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
    )

    table.setCurrentCell(0, 1)
    qtbot.wait(1)
    table.setCurrentCell(1, 1)
    qtbot.wait(1)

    assert panel._get_current_wsi_id_for_classes() == mov.id
    assert calls
    assert calls[-1] == mov.id


def test_class_count_request_uses_active_visible_wsi(qtbot, project_manager, detail_project, monkeypatch: pytest.MonkeyPatch) -> None:
    project, ref, mov = detail_project
    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    monkeypatch.setattr(project_manager, "get_project_by_id", lambda project_id: project if project_id == project.id else None)
    monkeypatch.setattr(project_manager, "get_wsi_files_by_project", lambda project_id: [ref, mov] if project_id == project.id else [])
    monkeypatch.setattr(project_manager, "get_wsi_classes", lambda _wsi_id: [])

    panel.load_project_details(project.id)

    _row_checkbox(panel, 0).setChecked(True)
    _row_checkbox(panel, 1).setChecked(True)

    table = panel.wsi_list_panel.wsi_table
    table.selectRow(1)
    table.setCurrentCell(1, 1)
    qtbot.wait(1)

    captured: list[tuple[int, str]] = []

    def _count(wsi_id: int, class_name: str) -> int:
        captured.append((wsi_id, class_name))
        return 12

    monkeypatch.setattr(project_manager, "count_features_by_class", _count)

    panel._on_class_count_requested("Tumor")

    assert captured == [(mov.id, "Tumor")]
    assert panel.layer_controls_panel.class_objects_label.text() == "Objects: 12"


def test_classes_are_unchecked_by_default_for_new_wsi(
    qtbot,
    project_manager,
    detail_project,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project
    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    monkeypatch.setattr(project_manager, "get_project_by_id", lambda project_id: project if project_id == project.id else None)
    monkeypatch.setattr(project_manager, "get_wsi_files_by_project", lambda project_id: [ref, mov] if project_id == project.id else [])
    monkeypatch.setattr(
        project_manager,
        "get_wsi_classes",
        lambda _wsi_id: [{"name": "Tumor", "color": (255, 0, 0)}],
    )

    panel.load_project_details(project.id)
    panel._update_classes_list(ref.id)

    item = panel.layer_controls_panel.classes_list.item(0)
    assert item is not None
    assert item.checkState() == Qt.CheckState.Unchecked


def test_alignment_panel_manual_buttons_follow_checkbox_state(qtbot) -> None:
    panel = AlignmentPanel()
    qtbot.addWidget(panel)

    assert panel.auto_alignment_button.isEnabled() is True
    assert panel.align_btn.isEnabled() is False
    assert panel.reset_btn.isEnabled() is False
    assert panel.step_spin.isEnabled() is False

    panel.use_manual_align_chk.setChecked(True)

    assert panel.align_btn.isEnabled() is True
    assert panel.reset_btn.isEnabled() is True
    assert panel.step_spin.isEnabled() is True

    panel.use_manual_align_chk.setChecked(False)

    assert panel.align_btn.isEnabled() is False
    assert panel.reset_btn.isEnabled() is False


def test_detail_panel_auto_alignment_button_opens_dialog_with_visible_pair(
    qtbot,
    project_manager,
    detail_project,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project
    ref.is_locked = True
    mov.is_locked = False

    class DummySignal:
        def __init__(self) -> None:
            self.callbacks = []

        def connect(self, callback):
            self.callbacks.append(callback)

    captured: dict[str, object] = {}

    class FakeAlignmentDialog:
        def __init__(self, project_manager_arg, project_id, **kwargs) -> None:
            captured["project_id"] = project_id
            captured["kwargs"] = kwargs
            self.alignment_saved = DummySignal()
            self.tps_applied = DummySignal()

        def exec(self) -> int:
            captured["executed"] = True
            return QDialog.DialogCode.Accepted

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    panel.current_project_id = project.id
    panel._viewer = object()

    monkeypatch.setattr(
        panel.wsi_list_panel,
        "get_visible_wsi_ids_and_paths",
        lambda: [{"id": ref.id, "wsi_file": ref}, {"id": mov.id, "wsi_file": mov}],
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dialogs.alignment_dialog.AlignmentDialog",
        FakeAlignmentDialog,
    )

    panel.alignment_panel.auto_alignment_button.click()

    assert captured["executed"] is True
    assert captured["project_id"] == project.id
    assert captured["kwargs"] == {
        "initial_ref_wsi_id": ref.id,
        "initial_mov_wsi_id": mov.id,
        "viewer": panel._viewer,
        "parent": panel,
    }


def test_detail_panel_manual_align_button_saves_manual_alignment(
    qtbot,
    project_manager,
    detail_project,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project
    ref.is_locked = True
    mov.is_locked = False

    class DummyPos:
        def __init__(self, x: float, y: float) -> None:
            self._x = x
            self._y = y

        def x(self) -> float:
            return self._x

        def y(self) -> float:
            return self._y

    class DummySlide:
        def pos(self):
            return DummyPos(100.0, 200.0)

    class DummyViewer:
        def __init__(self) -> None:
            self._slides = {mov.id: DummySlide()}

        def get_slide_transform(self, wsi_id: int):
            return (1.0, 0.0, 10.0, 0.0, 1.0, 20.0)

        def get_turn_degree(self, wsi_id: int) -> float:
            return 15.0

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    panel.current_project_id = project.id
    panel._viewer = DummyViewer()

    monkeypatch.setattr(
        panel.wsi_list_panel,
        "get_visible_wsi_ids_and_paths",
        lambda: [{"id": ref.id, "wsi_file": ref}, {"id": mov.id, "wsi_file": mov}],
    )
    monkeypatch.setattr(project_manager, "get_wsi_files_by_project", lambda project_id: [ref, mov])
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes),
    )

    infos: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        staticmethod(lambda *args, **kwargs: infos.append((args[1], args[2])) or QMessageBox.StandardButton.Ok),
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panels.alignment_mixin.calculate_dice_for_transform",
        lambda ref_path, mov_path, matrix: 0.75,
    )

    saved_transform: dict[str, object] = {}
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panels.alignment_mixin.crud.update_wsi_transform",
        lambda db, wsi_id, **kwargs: saved_transform.update({"wsi_id": wsi_id, **kwargs}),
    )

    saved_alignment: dict[str, object] = {}
    monkeypatch.setattr(
        project_manager,
        "update_wsi_alignment",
        lambda **kwargs: saved_alignment.update(kwargs),
    )

    reloads: list[int] = []
    monkeypatch.setattr(panel, "load_project_details", lambda project_id: reloads.append(project_id))

    panel.alignment_panel.use_manual_align_chk.setChecked(True)
    panel.alignment_panel.align_btn.click()

    assert saved_transform["wsi_id"] == mov.id
    assert saved_transform["pos_x"] == 100.0
    assert saved_transform["pos_y"] == 200.0
    assert saved_transform["turn_degree"] == 15.0
    assert saved_alignment["wsi_id"] == mov.id
    assert saved_alignment["ref_wsi_id"] == ref.id
    assert saved_alignment["alignment_type"] == "Manual"
    assert saved_alignment["dice_coefficient"] == 0.75
    assert reloads == [project.id]
    assert infos == [("Success", "Manual alignment saved.\nDice coefficient: 0.7500")]


def test_detail_panel_reset_button_resets_selected_slide_and_clears_stats(
    qtbot,
    project_manager,
    detail_project,
    db_session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project
    stat = ProcessingStat(project_id=project.id)
    db_session.add(stat)
    db_session.flush()
    pair_stat = ProcessingStatWSI(
        processing_stat_id=stat.id,
        ref_wsi_id=ref.id,
        aligned_wsi_id=mov.id,
        alignment_type="Manual",
    )
    db_session.add(pair_stat)
    db_session.commit()

    class DummyViewer:
        def __init__(self) -> None:
            self.transforms: list[tuple[int, tuple[float, ...]]] = []
            self.positions: list[tuple[int, float, float]] = []
            self._turn_degrees = {mov.id: 22.0}

        def set_slide_transform(self, wsi_id: int, *matrix: float) -> None:
            self.transforms.append((wsi_id, matrix))

        def set_slide_position(self, wsi_id: int, x: float, y: float) -> None:
            self.positions.append((wsi_id, x, y))

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    panel.current_project_id = project.id
    panel._viewer = DummyViewer()

    monkeypatch.setattr(panel.wsi_list_panel, "get_visible_wsi_ids_and_paths", lambda: [])
    monkeypatch.setattr(panel.wsi_list_panel, "get_selected_wsi_ids", lambda: [mov.id])
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Yes),
    )

    unlocked: list[tuple[int, bool]] = []
    monkeypatch.setattr(project_manager, "toggle_wsi_lock", lambda wsi_id, is_locked: unlocked.append((wsi_id, is_locked)))

    reset_transform: dict[str, object] = {}
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panels.alignment_mixin.crud.update_wsi_transform",
        lambda db, wsi_id, **kwargs: reset_transform.update({"wsi_id": wsi_id, **kwargs}),
    )

    reloads: list[int] = []
    monkeypatch.setattr(panel, "load_project_details", lambda project_id: reloads.append(project_id))

    panel.alignment_panel.use_manual_align_chk.setChecked(True)
    panel.alignment_panel.reset_btn.click()

    assert unlocked == [(mov.id, False)]
    assert panel._viewer.transforms == [(mov.id, (1, 0, 0, 0, 1, 0))]
    assert panel._viewer.positions == [(mov.id, 0, 0)]
    assert panel._viewer._turn_degrees[mov.id] == 0.0
    assert reset_transform["wsi_id"] == mov.id
    assert reset_transform["pos_x"] == 0.0
    assert reset_transform["pos_y"] == 0.0
    assert reloads == [project.id]
    remaining = db_session.query(ProcessingStatWSI).filter_by(aligned_wsi_id=mov.id).count()
    assert remaining == 0


def test_wsi_context_menu_lock_action_toggles_lock_and_emits_signal(
    qtbot,
    project_manager,
    detail_project,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project
    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    _load_panel_with_project(panel, project_manager, project, ref, mov, monkeypatch)

    toggles: list[tuple[int, bool]] = []
    panel.wsi_list_panel.lock_toggled.connect(lambda wsi_id, state: toggles.append((wsi_id, state)))
    monkeypatch.setattr(
        panel.wsi_list_panel.wsi_table,
        "itemAt",
        lambda pos: panel.wsi_list_panel.wsi_table.item(0, 1),
    )

    monkeypatch.setattr(
        QMenu,
        "exec",
        lambda self, pos: next(action for action in self.actions() if action.text() == "Lock"),
    )

    panel.wsi_list_panel.show_wsi_context_menu(QPoint(5, 5))

    assert project_manager.get_wsi_file_by_id(ref.id).is_locked is True
    assert toggles == [(ref.id, True)]


def test_wsi_context_menu_save_and_reset_actions_emit_expected_signals(
    qtbot,
    project_manager,
    detail_project,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project
    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    _load_panel_with_project(panel, project_manager, project, ref, mov, monkeypatch)

    save_calls: list[int] = []
    reset_calls: list[int] = []
    panel.wsi_list_panel.save_position_requested.connect(lambda wsi_id: save_calls.append(wsi_id))
    panel.wsi_list_panel.reset_position_requested.connect(lambda wsi_id: reset_calls.append(wsi_id))
    monkeypatch.setattr(
        panel.wsi_list_panel.wsi_table,
        "itemAt",
        lambda pos: panel.wsi_list_panel.wsi_table.item(0, 1),
    )

    monkeypatch.setattr(
        QMenu,
        "exec",
        lambda self, pos: next(action for action in self.actions() if action.text() == "Save Position"),
    )
    panel.wsi_list_panel.show_wsi_context_menu(QPoint(5, 5))

    monkeypatch.setattr(
        QMenu,
        "exec",
        lambda self, pos: next(action for action in self.actions() if action.text() == "Reset Position"),
    )
    panel.wsi_list_panel.show_wsi_context_menu(QPoint(5, 5))

    assert save_calls == [ref.id]
    assert reset_calls == [ref.id]


def test_missing_wsi_row_stays_visible_and_is_marked(
    qtbot,
    project_manager,
    detail_project,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project
    missing_path = Path(mov.path)
    missing_path.unlink()

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    _load_panel_with_project(panel, project_manager, project, ref, mov, monkeypatch)

    item = panel.wsi_list_panel.wsi_table.item(1, 1)
    assert item is not None
    assert Path(mov.path).name in item.text()
    assert "missing" in item.text().lower()
    assert mov.id in panel.wsi_list_panel.get_missing_wsi_ids()


def test_missing_wsi_is_ignored_by_viewer_payload(
    qtbot,
    project_manager,
    detail_project,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project
    Path(mov.path).unlink()

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    _load_panel_with_project(panel, project_manager, project, ref, mov, monkeypatch)

    payloads: list[list[dict]] = []
    panel.wsi_selection_changed.connect(payloads.append)

    _row_checkbox(panel, 0).setChecked(True)
    _row_checkbox(panel, 1).setChecked(True)
    panel._on_wsi_selection_changed()

    assert payloads
    assert [entry["id"] for entry in payloads[-1]] == [ref.id]


def test_wsi_context_menu_relink_action_emits_missing_ids(
    qtbot,
    project_manager,
    detail_project,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project
    Path(mov.path).unlink()

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    _load_panel_with_project(panel, project_manager, project, ref, mov, monkeypatch)

    requested: list[list[int]] = []
    panel.wsi_list_panel.relink_wsi_requested.connect(requested.append)
    monkeypatch.setattr(
        panel.wsi_list_panel.wsi_table,
        "itemAt",
        lambda pos: panel.wsi_list_panel.wsi_table.item(1, 1),
    )
    monkeypatch.setattr(
        QMenu,
        "exec",
        lambda self, pos: next(
            action for action in self.actions() if action.text() == "Relink Missing WSI Files..."
        ),
    )

    panel.wsi_list_panel.show_wsi_context_menu(QPoint(5, 5))

    assert requested == [[mov.id]]


def test_relink_requested_updates_path_and_preserves_existing_data(
    qtbot,
    project_manager,
    detail_project,
    db_session,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project
    Path(mov.path).unlink()
    mov.pos_x = 12.5
    mov.is_locked = True
    feature = Feature(
        wsi_id=mov.id,
        object_type="annotation",
        class_name="Tumor",
        classification_color=[255, 0, 0],
        geometry_json=json.dumps({"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [0, 1], [0, 0]]]}),
    )
    db_session.add(feature)
    warp_row = WsiTpsWarpField(moving_wsi_id=mov.id, ref_wsi_id=ref.id, n_landmarks=3, regularization=0.0)
    warp_row.set_warp_data(
        {
            "src_pts": [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]],
            "dst_pts": [[1.0, 1.0], [11.0, 1.0], [1.0, 11.0]],
            "regularization": 0.0,
            "residual_rms": 0.0,
        }
    )
    db_session.add(warp_row)
    db_session.commit()

    replacement = tmp_path / "replacement.svs"
    replacement.write_text("replacement", encoding="utf-8")

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    _load_panel_with_project(panel, project_manager, project, ref, mov, monkeypatch)

    infos: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        staticmethod(lambda *args, **kwargs: infos.append(args[2]) or QMessageBox.StandardButton.Ok),
    )

    class FakeDialog:
        def __init__(self, _pm, wsi_files, _parent) -> None:
            self._mapping = {wsi_files[0].id: str(replacement)}

        def exec(self) -> int:
            return QDialog.DialogCode.Accepted

        def selected_mapping(self) -> dict[int, str]:
            return self._mapping

    monkeypatch.setattr("wsi_align_and_analyse.gui.detail_panel.WsiRelinkDialog", FakeDialog)

    panel._on_relink_wsi_requested([mov.id])

    updated = project_manager.get_wsi_file_by_id(mov.id)
    assert updated is not None
    assert updated.id == mov.id
    assert updated.path == str(replacement.resolve())
    assert updated.pos_x == 12.5
    assert updated.is_locked is True
    assert db_session.query(Feature).filter_by(wsi_id=mov.id).count() == 1
    assert db_session.query(WsiTpsWarpField).filter_by(moving_wsi_id=mov.id, ref_wsi_id=ref.id).count() == 1
    assert infos == ["Updated 1 WSI file path."]


def test_existing_wsi_can_change_location_via_context_menu(
    qtbot,
    project_manager,
    detail_project,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    _load_panel_with_project(panel, project_manager, project, ref, mov, monkeypatch)
    panel.wsi_list_panel.wsi_table.selectRow(0)

    requested: list[list[int]] = []
    panel.wsi_list_panel.relink_wsi_requested.connect(requested.append)
    monkeypatch.setattr(
        panel.wsi_list_panel.wsi_table,
        "itemAt",
        lambda pos: panel.wsi_list_panel.wsi_table.item(0, 1),
    )
    monkeypatch.setattr(
        QMenu,
        "exec",
        lambda self, pos: next(
            action for action in self.actions() if action.text() == "Change WSI File Location..."
        ),
    )

    panel.wsi_list_panel.show_wsi_context_menu(QPoint(5, 5))

    assert requested == [[ref.id]]


def test_detail_panel_on_save_position_persists_viewer_transform(
    qtbot,
    project_manager,
    detail_project,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project

    class DummyPos:
        def x(self) -> float:
            return 30.0

        def y(self) -> float:
            return 40.0

    class DummySlide:
        def pos(self):
            return DummyPos()

    class DummyViewer:
        def __init__(self) -> None:
            self._slides = {mov.id: DummySlide()}

        def get_slide_transform(self, wsi_id: int):
            return (1.0, 0.1, 2.0, 0.2, 1.0, 3.0)

        def get_turn_degree(self, wsi_id: int) -> float:
            return 12.5

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    panel.current_project_id = project.id
    panel._viewer = DummyViewer()

    saved: dict[str, object] = {}
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panel.crud.update_wsi_transform",
        lambda db, wsi_id, **kwargs: saved.update({"wsi_id": wsi_id, **kwargs}),
    )

    infos: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        staticmethod(lambda *args, **kwargs: infos.append((args[1], args[2])) or QMessageBox.StandardButton.Ok),
    )

    panel._on_save_position(mov.id)

    assert saved == {
        "wsi_id": mov.id,
        "pos_x": 30.0,
        "pos_y": 40.0,
        "turn_degree": 12.5,
        "m00": 1.0,
        "m01": 0.1,
        "m02": 2.0,
        "m10": 0.2,
        "m11": 1.0,
        "m12": 3.0,
    }
    assert infos == [("Saved", "Position and transform saved to database.")]


def test_detail_panel_on_reset_position_warns_for_locked_slide(
    qtbot,
    project_manager,
    detail_project,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project
    mov.is_locked = True
    project_manager.db.commit()

    class DummyViewer:
        def __init__(self) -> None:
            self.calls: list[tuple[str, int]] = []
            self._turn_degrees = {mov.id: 15.0}

        def set_slide_transform(self, wsi_id: int, *matrix: float) -> None:
            self.calls.append(("transform", wsi_id))

        def set_slide_position(self, wsi_id: int, x: float, y: float) -> None:
            self.calls.append(("position", wsi_id))

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    panel.current_project_id = project.id
    panel._viewer = DummyViewer()

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda *args, **kwargs: warnings.append((args[1], args[2])) or QMessageBox.StandardButton.Ok),
    )

    reset_calls: list[int] = []
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panel.crud.update_wsi_transform",
        lambda db, wsi_id, **kwargs: reset_calls.append(wsi_id),
    )

    panel._on_reset_position(mov.id)

    assert warnings == [(
        "Slide locked",
        "The slide is locked, please unlock slide, and after you can reset position.",
    )]
    assert panel._viewer.calls == []
    assert reset_calls == []


def test_detail_panel_on_reset_position_resets_viewer_and_db(
    qtbot,
    project_manager,
    detail_project,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, ref, mov = detail_project

    class DummyViewer:
        def __init__(self) -> None:
            self.transforms: list[tuple[int, tuple[float, ...]]] = []
            self.positions: list[tuple[int, float, float]] = []
            self._turn_degrees = {mov.id: 9.0}

        def set_slide_transform(self, wsi_id: int, *matrix: float) -> None:
            self.transforms.append((wsi_id, matrix))

        def set_slide_position(self, wsi_id: int, x: float, y: float) -> None:
            self.positions.append((wsi_id, x, y))

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    panel.current_project_id = project.id
    panel._viewer = DummyViewer()

    saved: dict[str, object] = {}
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panel.crud.update_wsi_transform",
        lambda db, wsi_id, **kwargs: saved.update({"wsi_id": wsi_id, **kwargs}),
    )

    reloads: list[int] = []
    monkeypatch.setattr(panel, "load_project_details", lambda project_id: reloads.append(project_id))

    panel._on_reset_position(mov.id)

    assert panel._viewer.transforms == [(mov.id, (1, 0, 0, 0, 1, 0))]
    assert panel._viewer.positions == [(mov.id, 0, 0)]
    assert panel._viewer._turn_degrees[mov.id] == 0.0
    assert saved == {
        "wsi_id": mov.id,
        "pos_x": 0.0,
        "pos_y": 0.0,
        "turn_degree": 0.0,
        "m00": 1.0,
        "m01": 0.0,
        "m02": 0.0,
        "m10": 0.0,
        "m11": 1.0,
        "m12": 0.0,
    }
    assert reloads == [project.id]
