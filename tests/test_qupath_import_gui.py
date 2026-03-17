from __future__ import annotations

import json
from pathlib import Path

import pytest
from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QFileDialog, QMessageBox


def _write_qupath_project(project_dir: Path, slide_path: Path) -> Path:
    project_path = project_dir / "project.qpproj"
    project_path.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "imageName": slide_path.name,
                        "imageUri": slide_path.as_uri(),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return project_path


@pytest.mark.gui
def test_import_qupath_menu_action_opens_dialog_and_starts_project_import(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from wsi_align_and_analyse.db.database_manager import DatabaseManager
    from wsi_align_and_analyse.gui.dragdrop_window import MainWindow

    data_dir = tmp_path / "data"
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dragdrop_window.DatabaseManager",
        lambda _data_dir: DatabaseManager(data_dir),
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dragdrop_window.MainWindow._run_auto_migration_if_needed",
        lambda self: None,
    )

    slide_path = tmp_path / "slide_01.svs"
    slide_path.write_text("dummy slide", encoding="utf-8")
    project_dir = tmp_path / "qupath"
    project_dir.mkdir()
    project_path = _write_qupath_project(project_dir, slide_path)

    chosen_paths: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: chosen_paths.append(args) or (str(project_path), "QuPath project files (*.qpproj)")),
    )

    captured: list[tuple[Path, set[str] | None, bool]] = []

    win = MainWindow()
    qtbot.addWidget(win)
    monkeypatch.setattr(
        win,
        "_import_qupath_project",
        lambda path, allowed_classes, import_features=True: captured.append((path, allowed_classes, import_features)),
    )

    win.import_qupath_action.trigger()

    assert chosen_paths
    assert captured == [(project_path, None, False)]

    win.close()


@pytest.mark.gui
def test_import_qupath_project_processes_worker_finished_signal(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from wsi_align_and_analyse.db.database_manager import DatabaseManager
    from wsi_align_and_analyse.gui.dragdrop_window import MainWindow

    class FakeProjectImportWorker(QObject):
        finished = pyqtSignal(object)
        error = pyqtSignal(str)

        def __init__(self, **kwargs) -> None:
            super().__init__()
            self.kwargs = kwargs

        def run(self) -> None:
            self.finished.emit("Imported From GUI")

    data_dir = tmp_path / "data"
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dragdrop_window.DatabaseManager",
        lambda _data_dir: DatabaseManager(data_dir),
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dragdrop_window.MainWindow._run_auto_migration_if_needed",
        lambda self: None,
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dragdrop_window.ProjectImportWorker",
        FakeProjectImportWorker,
    )

    slide_path = tmp_path / "slide_01.svs"
    slide_path.write_text("dummy slide", encoding="utf-8")
    project_dir = tmp_path / "qupath"
    project_dir.mkdir()
    project_path = _write_qupath_project(project_dir, slide_path)

    win = MainWindow()
    qtbot.addWidget(win)

    load_calls: list[str] = []
    monkeypatch.setattr(win.project_panel, "load_projects", lambda: load_calls.append("load"))

    expired: list[str] = []
    monkeypatch.setattr(win.db_manager.global_session, "expire_all", lambda: expired.append("expire"))

    win._import_qupath_project(project_path, allowed_classes=None, import_features=False)

    qtbot.waitUntil(lambda: win._proj_worker is None and win._proj_thread is None, timeout=3000)

    assert expired == ["expire"]
    assert load_calls == ["load"]
    assert win.status_bar.currentMessage() == "Successfully imported project 'Imported From GUI'"
    assert win._active_import_thread is None

    win.close()


@pytest.mark.gui
def test_import_qupath_project_processes_worker_error_signal(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from wsi_align_and_analyse.db.database_manager import DatabaseManager
    from wsi_align_and_analyse.gui.dragdrop_window import MainWindow

    class FakeProjectImportWorker(QObject):
        finished = pyqtSignal(object)
        error = pyqtSignal(str)

        def __init__(self, **kwargs) -> None:
            super().__init__()
            self.kwargs = kwargs

        def run(self) -> None:
            self.error.emit("Boom")
            self.finished.emit(None)

    data_dir = tmp_path / "data"
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dragdrop_window.DatabaseManager",
        lambda _data_dir: DatabaseManager(data_dir),
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dragdrop_window.MainWindow._run_auto_migration_if_needed",
        lambda self: None,
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dragdrop_window.ProjectImportWorker",
        FakeProjectImportWorker,
    )

    shown: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda *args, **kwargs: shown.append(args[2]) or QMessageBox.StandardButton.Ok),
    )

    slide_path = tmp_path / "slide_01.svs"
    slide_path.write_text("dummy slide", encoding="utf-8")
    project_dir = tmp_path / "qupath"
    project_dir.mkdir()
    project_path = _write_qupath_project(project_dir, slide_path)

    win = MainWindow()
    qtbot.addWidget(win)

    load_calls: list[str] = []
    monkeypatch.setattr(win.project_panel, "load_projects", lambda: load_calls.append("load"))

    expired: list[str] = []
    monkeypatch.setattr(win.db_manager.global_session, "expire_all", lambda: expired.append("expire"))

    win._import_qupath_project(project_path, allowed_classes=None, import_features=False)

    qtbot.waitUntil(lambda: win._active_import_thread is None, timeout=3000)
    qtbot.waitUntil(lambda: bool(shown), timeout=3000)

    assert shown == ["Boom"]
    assert expired == []
    assert load_calls == []
    assert win.status_bar.currentMessage() == "QuPath project import failed"

    win.close()
