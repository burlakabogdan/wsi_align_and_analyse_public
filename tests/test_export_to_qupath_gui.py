from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QDialog, QMessageBox

from wsi_align_and_analyse.gui.detail_panel import DetailPanel


@pytest.mark.gui
def test_export_menu_action_triggers_detail_panel_export(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from wsi_align_and_analyse.db.database_manager import DatabaseManager
    from wsi_align_and_analyse.gui.dragdrop_window import MainWindow

    calls: list[str] = []
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panel.DetailPanel.on_export_clicked",
        lambda self: calls.append("clicked"),
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dragdrop_window.DatabaseManager",
        lambda _data_dir: DatabaseManager(tmp_path / "data"),
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dragdrop_window.MainWindow._run_auto_migration_if_needed",
        lambda self: None,
    )

    win = MainWindow()
    qtbot.addWidget(win)

    win.export_action.setEnabled(True)
    win.export_action.trigger()

    assert calls == ["clicked"]

    win.close()


class _DummyProgressWidget:
    def __init__(self) -> None:
        self.attached: list[object] = []
        self.reset_calls = 0

    def attach(self, progress) -> None:
        self.attached.append(progress)

    def reset(self) -> None:
        self.reset_calls += 1


@pytest.mark.gui
def test_export_to_qupath_gui_success_flow(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
    tmp_path: Path,
) -> None:
    class FakeExportClassSelectionDialog:
        def __init__(self, classes, wsi_name, class_counts, parent=None) -> None:
            self.classes = classes
            self.wsi_name = wsi_name
            self.class_counts = class_counts

        def exec(self) -> int:
            return QDialog.DialogCode.Accepted

        def selected_classes(self) -> set[str]:
            return {"Tumor"}

    captured_kwargs: list[dict[str, object]] = []

    class FakeExportWorker(QObject):
        finished = pyqtSignal(object)
        error = pyqtSignal(str)

        def __init__(self, wsi_id, project_root, **kwargs) -> None:
            super().__init__()
            captured_kwargs.append({"wsi_id": wsi_id, "project_root": project_root, **kwargs})

        def run(self) -> None:
            self.finished.emit(Path(tmp_path / "slide_exported.geojson"))

    shown: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        staticmethod(lambda *args, **kwargs: shown.append(args[2]) or QMessageBox.StandardButton.Ok),
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dialogs.export_class_selection_dialog.ExportClassSelectionDialog",
        FakeExportClassSelectionDialog,
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panels.export_mixin.ExportWorker",
        FakeExportWorker,
    )

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)

    progress_widget = _DummyProgressWidget()
    monkeypatch.setattr(panel, "window", lambda: SimpleNamespace(progress_widget=progress_widget))
    monkeypatch.setattr(panel.wsi_list_panel, "get_selected_wsi_ids", lambda: [7])
    monkeypatch.setattr(project_manager, "get_project_root", lambda: tmp_path)
    monkeypatch.setattr(project_manager, "get_wsi_file_by_id", lambda wsi_id: SimpleNamespace(path="slide.svs"))
    monkeypatch.setattr(project_manager, "get_wsi_classes", lambda wsi_id: [{"name": "Tumor", "color": (255, 0, 0)}])
    monkeypatch.setattr(project_manager, "count_features_by_class", lambda wsi_id, class_name: 3)

    panel.on_export_clicked()

    qtbot.waitUntil(lambda: bool(shown), timeout=3000)

    assert progress_widget.attached
    assert progress_widget.reset_calls == 1
    assert captured_kwargs[0]["wsi_id"] == 7
    assert captured_kwargs[0]["project_root"] == tmp_path
    assert captured_kwargs[0]["allowed_classes"] == {"Tumor"}
    assert captured_kwargs[0]["loss_mode"] == "strict"
    assert shown == [f"Successfully exported GeoJSON to:\n{tmp_path / 'slide_exported.geojson'}"]

    panel.close()


@pytest.mark.gui
def test_export_to_qupath_gui_error_flow(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
    tmp_path: Path,
) -> None:
    class FakeExportClassSelectionDialog:
        def __init__(self, classes, wsi_name, class_counts, parent=None) -> None:
            self.classes = classes

        def exec(self) -> int:
            return QDialog.DialogCode.Accepted

        def selected_classes(self) -> set[str]:
            return {"Tumor"}

    class FakeExportWorker(QObject):
        finished = pyqtSignal(object)
        error = pyqtSignal(str)

        def __init__(self, wsi_id, project_root, **kwargs) -> None:
            super().__init__()

        def run(self) -> None:
            self.error.emit("Boom")
            self.finished.emit(None)

    errors: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda *args, **kwargs: errors.append(args[2]) or QMessageBox.StandardButton.Ok),
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dialogs.export_class_selection_dialog.ExportClassSelectionDialog",
        FakeExportClassSelectionDialog,
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panels.export_mixin.ExportWorker",
        FakeExportWorker,
    )

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)

    progress_widget = _DummyProgressWidget()
    monkeypatch.setattr(panel, "window", lambda: SimpleNamespace(progress_widget=progress_widget))
    monkeypatch.setattr(panel.wsi_list_panel, "get_selected_wsi_ids", lambda: [7])
    monkeypatch.setattr(project_manager, "get_project_root", lambda: tmp_path)
    monkeypatch.setattr(project_manager, "get_wsi_file_by_id", lambda wsi_id: SimpleNamespace(path="slide.svs"))
    monkeypatch.setattr(project_manager, "get_wsi_classes", lambda wsi_id: [{"name": "Tumor", "color": (255, 0, 0)}])
    monkeypatch.setattr(project_manager, "count_features_by_class", lambda wsi_id, class_name: 3)

    panel.on_export_clicked()

    qtbot.waitUntil(lambda: len(errors) == 2, timeout=3000)

    assert progress_widget.attached
    assert progress_widget.reset_calls == 2
    assert errors == ["Boom", "Export failed."]

    panel.close()
