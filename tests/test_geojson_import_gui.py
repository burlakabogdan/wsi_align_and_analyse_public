from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QObject, QThread, pyqtSignal
from PyQt6.QtWidgets import QDialog, QFileDialog, QMessageBox

from wsi_align_and_analyse.gui.detail_panel import DetailPanel


class _DummyProgressWidget:
    def __init__(self) -> None:
        self.attached: list[object] = []
        self.reset_calls = 0

    def attach(self, progress) -> None:
        self.attached.append(progress)

    def reset(self) -> None:
        self.reset_calls += 1


def _write_geojson(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [],
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.gui
def test_import_geojson_gui_starts_worker_with_selected_file_and_classes(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
    tmp_path: Path,
) -> None:
    class FakeClassFilterDialog:
        def __init__(self, service, parent=None) -> None:
            self.service = service

        def exec(self) -> int:
            return QDialog.DialogCode.Accepted

        def selected_classes(self) -> set[str]:
            return {"Tumor"}

    worker_kwargs: list[dict[str, object]] = []

    class FakeProjectImportWorker(QObject):
        finished = pyqtSignal(object)
        error = pyqtSignal(str)

        def __init__(self, **kwargs) -> None:
            super().__init__()
            worker_kwargs.append(kwargs)

        def run(self) -> None:
            return None

    start_calls: list[str] = []
    monkeypatch.setattr(QThread, "start", lambda self: start_calls.append("start"))

    geojson_path = tmp_path / "cells.geojson"
    _write_geojson(geojson_path)

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: (str(geojson_path), "GeoJSON files (*.geojson *.json)")),
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panels.import_mixin.ClassFilterDialog",
        FakeClassFilterDialog,
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panels.import_mixin.ProjectImportWorker",
        FakeProjectImportWorker,
    )

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)

    progress_widget = _DummyProgressWidget()
    monkeypatch.setattr(panel, "window", lambda: SimpleNamespace(progress_widget=progress_widget))
    monkeypatch.setattr(project_manager, "has_features_for_wsi", lambda wsi_id: False)

    panel._import_geojson_for_wsi(7)

    assert start_calls == ["start"]
    assert progress_widget.attached
    assert worker_kwargs == [
        {
            "wsi_id": 7,
            "geojson_path": geojson_path,
            "project_db_path": project_manager.db_path,
            "progress": progress_widget.attached[0],
            "allowed_classes": {"Tumor"},
            "loss_mode": "soft",
        }
    ]

    panel.close()


@pytest.mark.gui
def test_import_geojson_gui_success_flow(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
    tmp_path: Path,
) -> None:
    class FakeClassFilterDialog:
        def __init__(self, service, parent=None) -> None:
            self.service = service

        def exec(self) -> int:
            return QDialog.DialogCode.Accepted

        def selected_classes(self) -> set[str]:
            return {"Tumor"}

    class FakeProjectImportWorker(QObject):
        finished = pyqtSignal(object)
        error = pyqtSignal(str)

        def __init__(self, **kwargs) -> None:
            super().__init__()

        def run(self) -> None:
            self.finished.emit(True)

    shown: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        staticmethod(lambda *args, **kwargs: shown.append(args[2]) or QMessageBox.StandardButton.Ok),
    )
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: (str(tmp_path / "cells.geojson"), "GeoJSON files (*.geojson *.json)")),
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panels.import_mixin.ClassFilterDialog",
        FakeClassFilterDialog,
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panels.import_mixin.ProjectImportWorker",
        FakeProjectImportWorker,
    )

    geojson_path = tmp_path / "cells.geojson"
    _write_geojson(geojson_path)

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)

    progress_widget = _DummyProgressWidget()
    monkeypatch.setattr(panel, "window", lambda: SimpleNamespace(progress_widget=progress_widget))
    monkeypatch.setattr(project_manager, "has_features_for_wsi", lambda wsi_id: False)

    invalidated: list[int] = []
    monkeypatch.setattr(
        project_manager,
        "feature_cache_manager",
        SimpleNamespace(invalidate_wsi=lambda wsi_id: invalidated.append(wsi_id)),
    )

    expired: list[str] = []
    monkeypatch.setattr(project_manager.db, "expire_all", lambda: expired.append("expire"))
    monkeypatch.setattr(panel.wsi_list_panel, "get_visible_wsi_ids_and_paths", lambda: [{"id": 7, "path": "slide.svs"}])

    reloads: list[tuple[int, str, str]] = []
    panel.reload_features.connect(lambda wsi_id, old, new: reloads.append((wsi_id, old, new)))

    load_calls: list[int] = []
    monkeypatch.setattr(panel, "load_project_details", lambda project_id: load_calls.append(project_id))
    panel.current_project_id = 11

    panel._import_geojson_for_wsi(7)

    qtbot.waitUntil(lambda: bool(shown), timeout=3000)

    assert progress_widget.attached
    assert progress_widget.reset_calls == 1
    assert invalidated == [7]
    assert expired == ["expire"]
    assert reloads == [(7, "", "")]
    assert load_calls == [11]
    assert shown == [f"Imported GeoJSON for WSI 7 from:\n{geojson_path}"]

    panel.close()


@pytest.mark.gui
def test_import_geojson_gui_error_flow(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
    tmp_path: Path,
) -> None:
    class FakeClassFilterDialog:
        def __init__(self, service, parent=None) -> None:
            self.service = service

        def exec(self) -> int:
            return QDialog.DialogCode.Accepted

        def selected_classes(self) -> set[str]:
            return {"Tumor"}

    class FakeProjectImportWorker(QObject):
        finished = pyqtSignal(object)
        error = pyqtSignal(str)

        def __init__(self, **kwargs) -> None:
            super().__init__()

        def run(self) -> None:
            self.error.emit("Boom")

    errors: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda *args, **kwargs: errors.append(args[2]) or QMessageBox.StandardButton.Ok),
    )
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: (str(tmp_path / "cells.geojson"), "GeoJSON files (*.geojson *.json)")),
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panels.import_mixin.ClassFilterDialog",
        FakeClassFilterDialog,
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panels.import_mixin.ProjectImportWorker",
        FakeProjectImportWorker,
    )

    geojson_path = tmp_path / "cells.geojson"
    _write_geojson(geojson_path)

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)

    progress_widget = _DummyProgressWidget()
    monkeypatch.setattr(panel, "window", lambda: SimpleNamespace(progress_widget=progress_widget))
    monkeypatch.setattr(project_manager, "has_features_for_wsi", lambda wsi_id: False)

    panel._import_geojson_for_wsi(7)

    qtbot.waitUntil(lambda: bool(errors), timeout=3000)

    assert progress_widget.attached
    assert progress_widget.reset_calls == 1
    assert errors == ["Boom"]

    panel.close()
