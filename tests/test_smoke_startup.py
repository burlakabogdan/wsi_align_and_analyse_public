"""Smoke tests: verify that the application starts without errors.

These tests use the offscreen Qt platform so no display is required.
They are marked with the ``gui`` marker defined in pytest.ini.

Run with:
    pytest tests/test_smoke_startup.py -v -m gui
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest
from PyQt6.QtWidgets import QMessageBox

# ---------------------------------------------------------------------------
# Force offscreen Qt platform *before* PyQt6 creates a QApplication.
# Must be set before any Qt import.
# ---------------------------------------------------------------------------
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# ---------------------------------------------------------------------------
# Ensure src/ is importable (mirrors conftest.py)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

# ---------------------------------------------------------------------------
# Stub optional heavy dependencies that may be absent in CI
# ---------------------------------------------------------------------------
for _mod in ("slideio", "slideio.core", "slideio.core.libs"):
    if _mod not in sys.modules:
        _stub = types.ModuleType(_mod)
        _stub.__dict__["__all__"] = []
        sys.modules[_mod] = _stub


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture(scope="module")
def qt_app():
    """Shared QApplication for this module (offscreen)."""
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app
    # Do NOT call app.quit() here — conftest handles global teardown.


@pytest.fixture(scope="module")
def tmp_data_dir(tmp_path_factory):
    """Temporary data directory for DatabaseManager."""
    return tmp_path_factory.mktemp("data")


@pytest.fixture(scope="module")
def db_manager(tmp_data_dir):
    """Real DatabaseManager backed by a temp directory."""
    from wsi_align_and_analyse.db.database_manager import DatabaseManager

    return DatabaseManager(tmp_data_dir)


@pytest.fixture(scope="module")
def project_manager_real(db_manager):
    """ProjectManager backed by the temp DatabaseManager."""
    from wsi_align_and_analyse.logic.project_manager import ProjectManager

    return ProjectManager(db_manager)


@pytest.fixture(scope="module", autouse=True)
def isolated_app_settings(tmp_path_factory, module_qsettings_state_guard):
    """Keep smoke tests away from the user's persistent QSettings store."""
    from PyQt6.QtCore import QSettings
    from wsi_align_and_analyse.logic.config_loader import clear_config_cache

    settings_root = tmp_path_factory.mktemp("smoke_settings")
    module_qsettings_state_guard(settings_root)
    for organization, application in (
        ("WSIAlignAndAnalyse", "AppSettings"),
        ("AppSettings", "WSIAlignAndAnalyse"),
    ):
        settings = QSettings(organization, application)
        settings.clear()
        settings.sync()

    clear_config_cache()
    yield settings_root
    clear_config_cache()


@pytest.fixture
def isolated_main_window(monkeypatch, tmp_data_dir):
    """Force MainWindow smoke tests to use temp DB storage only."""
    from wsi_align_and_analyse.db.database_manager import DatabaseManager

    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dragdrop_window.DatabaseManager",
        lambda data_dir: DatabaseManager(tmp_data_dir),
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dragdrop_window.MainWindow._run_auto_migration_if_needed",
        lambda self: None,
    )


# ===========================================================================
# Import-level smoke tests (no QApplication needed)
# ===========================================================================

@pytest.mark.gui
def test_import_main_window():
    """MainWindow can be imported without raising."""
    from wsi_align_and_analyse.gui.dragdrop_window import MainWindow  # noqa: F401


@pytest.mark.gui
def test_import_detail_panel():
    """DetailPanel and all four mixins can be imported."""
    from wsi_align_and_analyse.gui.detail_panel import DetailPanel
    from wsi_align_and_analyse.gui.detail_panels.class_mixin import ClassMixin
    from wsi_align_and_analyse.gui.detail_panels.alignment_mixin import AlignmentMixin
    from wsi_align_and_analyse.gui.detail_panels.import_mixin import ImportMixin
    from wsi_align_and_analyse.gui.detail_panels.export_mixin import ExportMixin

    assert issubclass(DetailPanel, ClassMixin)
    assert issubclass(DetailPanel, AlignmentMixin)
    assert issubclass(DetailPanel, ImportMixin)
    assert issubclass(DetailPanel, ExportMixin)


@pytest.mark.gui
def test_import_project_panel():
    from wsi_align_and_analyse.gui.project_panel import ProjectPanel  # noqa: F401


@pytest.mark.gui
def test_import_slide_viewer():
    from wsi_align_and_analyse.viewer.slide_viewer import SlideViewer  # noqa: F401


@pytest.mark.gui
def test_import_logic_layer():
    """Core logic classes import cleanly."""
    from wsi_align_and_analyse.logic.project_manager import ProjectManager  # noqa: F401
    from wsi_align_and_analyse.logic.wsi_repository import WsiRepository  # noqa: F401
    from wsi_align_and_analyse.logic.feature_repository import FeatureRepository  # noqa: F401
    from wsi_align_and_analyse.logic.import_export_service import ImportExportService  # noqa: F401


# ===========================================================================
# Widget construction smoke tests (QApplication required)
# ===========================================================================

@pytest.mark.gui
def test_detail_panel_constructs(qt_app, project_manager_real):
    """DetailPanel can be instantiated without errors."""
    from wsi_align_and_analyse.gui.detail_panel import DetailPanel

    panel = DetailPanel(project_manager_real)
    assert panel is not None
    # Key sub-panels must be present
    assert hasattr(panel, "wsi_list_panel")
    assert hasattr(panel, "alignment_panel")
    assert hasattr(panel, "layer_controls_panel")
    panel.close()


@pytest.mark.gui
def test_project_panel_constructs(qt_app, project_manager_real):
    """ProjectPanel can be instantiated without errors."""
    from wsi_align_and_analyse.gui.project_panel import ProjectPanel

    panel = ProjectPanel(project_manager_real)
    assert panel is not None
    panel.close()


@pytest.mark.gui
def test_main_window_constructs(qt_app, isolated_main_window, tmp_data_dir):
    """MainWindow can be constructed and shown in offscreen mode."""
    from wsi_align_and_analyse.gui.dragdrop_window import MainWindow

    win = MainWindow()
    win.show()

    assert win.isVisible()
    assert win.project_manager is not None
    assert win.db_manager is not None
    assert win.db_manager.data_dir == tmp_data_dir.resolve()

    # Verify the main UI components are wired up
    assert hasattr(win, "detail_panel")
    assert hasattr(win, "project_panel")
    assert hasattr(win, "viewer")

    win.close()


@pytest.mark.gui
def test_main_window_create_project(qt_app, isolated_main_window, tmp_data_dir):
    """A project can be created via ProjectManager without errors."""
    from wsi_align_and_analyse.gui.dragdrop_window import MainWindow

    win = MainWindow()

    # Create a project programmatically
    project = win.project_manager.create_project("Smoke Test Project")
    assert project is not None
    assert project.name == "Smoke Test Project"
    assert win.db_manager.data_dir == tmp_data_dir.resolve()

    win.close()


@pytest.mark.gui
def test_main_window_has_landmark_set_stats_action(qt_app, isolated_main_window):
    from wsi_align_and_analyse.gui.dragdrop_window import MainWindow

    win = MainWindow()
    assert hasattr(win, "landmark_set_stats_action")
    assert win.landmark_set_stats_action.text() == "Landmark Set Statistics"
    win.close()


@pytest.mark.gui
def test_main_window_has_project_import_export_actions(qt_app, isolated_main_window):
    from wsi_align_and_analyse.gui.dragdrop_window import MainWindow

    win = MainWindow()
    assert hasattr(win, "import_project_action")
    assert hasattr(win, "export_project_action")
    assert win.import_project_action.text() == "Import &Project..."
    assert win.export_project_action.text() == "Export Pro&ject..."
    win.close()


@pytest.mark.gui
def test_project_panel_import_shows_conflict_warning_and_creates_copy(
    qt_app, project_manager_real, tmp_path, monkeypatch
):
    from wsi_align_and_analyse.gui.project_panel import ProjectPanel

    original = project_manager_real.create_project("Portable GUI Project")
    assert original is not None
    export_path = tmp_path / "portable_gui_project.wsiaproj.zip"
    assert project_manager_real.export_project(1, export_path)

    panel = ProjectPanel(project_manager_real)
    warnings: list[str] = []
    infos: list[str] = []

    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.project_panel.QFileDialog.getOpenFileName",
        lambda *args, **kwargs: (str(export_path), "Project export (*.wsiaproj.zip)"),
    )

    def _warning(_parent, title, text, *args, **kwargs):
        warnings.append(f"{title}: {text}")
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr("wsi_align_and_analyse.gui.project_panel.QMessageBox.warning", _warning)
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.project_panel.QMessageBox.information",
        lambda _parent, title, text, *args, **kwargs: infos.append(f"{title}: {text}"),
    )

    imported_ids: list[int] = []
    panel.project_imported.connect(imported_ids.append)

    panel.import_project()

    all_projects = project_manager_real.get_all_projects()
    assert len(all_projects) == 2
    assert warnings and "new ID" in warnings[0]
    assert infos and "WSI files are not included" in infos[0]
    assert len(imported_ids) == 1
    panel.close()


@pytest.mark.gui
def test_main_window_prompts_relink_for_imported_project_with_missing_wsi(
    qt_app, isolated_main_window, monkeypatch
):
    from wsi_align_and_analyse.gui.dragdrop_window import MainWindow
    from wsi_align_and_analyse.db.models import WsiFile

    win = MainWindow()
    project = win.project_manager.create_project("Needs Relink")
    assert project is not None

    win.db_manager.open_project_by_id(1)
    win.project_manager.load_project(1)
    missing_wsi = WsiFile(path=str(Path("Z:/missing/slide.svs")), project_id=project.id)
    win.project_manager.db.add(missing_wsi)
    win.project_manager.db.commit()
    win.detail_panel.load_project_details(1)

    prompted: list[list[int]] = []
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dragdrop_window.QMessageBox.question",
        lambda *args, **kwargs: QMessageBox.StandardButton.Yes,
    )
    monkeypatch.setattr(win.detail_panel, "_on_relink_wsi_requested", lambda ids: prompted.append(ids))

    win._prompt_relink_missing_wsi(1)

    assert prompted == [[missing_wsi.id]]
    win.close()


@pytest.mark.gui
def test_project_panel_export_uses_progress_widget(qt_app, project_manager_real, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMainWindow
    from wsi_align_and_analyse.gui.project_panel import ProjectPanel

    project = project_manager_real.create_project("Export Progress Project")
    assert project is not None

    class FakeProgressWidget:
        def __init__(self):
            self.attached = []
            self.reset_calls = 0

        def attach(self, progress):
            self.attached.append(progress)

        def reset(self):
            self.reset_calls += 1

    class HostWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.progress_widget = FakeProgressWidget()

    host = HostWindow()
    panel = ProjectPanel(project_manager_real, parent=host)
    host.setCentralWidget(panel)
    panel.load_projects()
    assert panel.select_project_by_id(project.id)

    export_path = tmp_path / "export_progress.wsiaproj.zip"

    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.project_panel.QFileDialog.getSaveFileName",
        lambda *args, **kwargs: (str(export_path), "Project export (*.wsiaproj.zip)"),
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.project_panel.QMessageBox.information",
        lambda *args, **kwargs: None,
    )

    panel.export_project()

    assert len(host.progress_widget.attached) == 1
    assert host.progress_widget.attached[0].value == 100
    assert host.progress_widget.reset_calls == 1
    panel.close()
    host.close()


@pytest.mark.gui
def test_project_panel_import_uses_progress_widget(qt_app, project_manager_real, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMainWindow
    from wsi_align_and_analyse.gui.project_panel import ProjectPanel

    original = project_manager_real.create_project("Import Progress Project")
    assert original is not None
    export_path = tmp_path / "import_progress.wsiaproj.zip"
    assert project_manager_real.export_project(original.id, export_path)

    class FakeProgressWidget:
        def __init__(self):
            self.attached = []
            self.reset_calls = 0

        def attach(self, progress):
            self.attached.append(progress)

        def reset(self):
            self.reset_calls += 1

    class HostWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.progress_widget = FakeProgressWidget()

    host = HostWindow()
    panel = ProjectPanel(project_manager_real, parent=host)
    host.setCentralWidget(panel)

    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.project_panel.QFileDialog.getOpenFileName",
        lambda *args, **kwargs: (str(export_path), "Project export (*.wsiaproj.zip)"),
    )

    def _warning(_parent, _title, _text, *args, **kwargs):
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr("wsi_align_and_analyse.gui.project_panel.QMessageBox.warning", _warning)
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.project_panel.QMessageBox.information",
        lambda *args, **kwargs: None,
    )

    panel.import_project()

    assert len(host.progress_widget.attached) == 1
    assert host.progress_widget.attached[0].value == 100
    assert host.progress_widget.reset_calls == 1
    panel.close()
    host.close()

