"""Qt6 GUI: drag-and-drop WSI importer + basic deep-zoom viewer.

This is an initial prototype for subtask 2.4:
1. Accepts WSI files via drag-and-drop or *File ▸ Open* menu.
2. Uses :pyclass:`wsi_align_and_analyse.wsi.WSIImporter` to load slides lazily.
3. Displays a thumbnail in a QGraphicsView and supports wheel-zoom / panning.
4. Shows basic metadata (dimensions, pixel size) in a side label.

Requires optional dependency *PyQt6*.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
from PyQt6.QtCore import Qt, qInstallMessageHandler, QTimer, QPoint, QRect, QSize, QThread
from PyQt6.QtGui import QAction, QImage, QPixmap, QWheelEvent, QPainter, QCloseEvent, QKeySequence
from PyQt6.QtWidgets import (
    QApplication, QDockWidget, QFileDialog, QGraphicsPixmapItem, QGraphicsScene,
    QGraphicsView, QLabel, QMainWindow, QMessageBox, QProgressBar,
    QSplitter, QStatusBar, QVBoxLayout, QWidget, QHBoxLayout
)

from ..viewer.slide_viewer import SlideViewer
from wsi_align_and_analyse.wsi import WSIImporter, WSIMetadata
from wsi_align_and_analyse.wsi.importer import UnsupportedFormatError
from .import_worker import ImportWorker
from .project_import_worker import ProjectImportWorker
from .project_panel import ProjectPanel
from .detail_panel import DetailPanel
from .detail_panels.visual_qa_panel import VisualQaPanel
from ..viewer.view_mode import ViewMode
from ..logic import ProjectManager
from ..db.database_manager import DatabaseManager

import logging
from wsi_align_and_analyse.gui.spinner import WaitingSpinner
import os
from ..db.models import WsiFile
from .progress_bar import ProgressBarWidget
from ..logic.progress import ProgressReporter
from .dialogs.app_settings_dialog import AppSettingsDialog
from .dialogs.about_dialog import AboutDialog
from .dialogs.alignment_stats_dialog import AlignmentStatsDialog
from .dialogs.landmark_set_stats_dialog import LandmarkSetStatsDialog
from PyQt6.QtCore import QSettings
from datetime import datetime
import shutil
from wsi_align_and_analyse.__version__ import get_display_version
from wsi_align_and_analyse.app_settings import (
    APP_SETTINGS_APPLICATION,
    APP_SETTINGS_ORGANIZATION,
    read_feature_cache_dir,
)

THUMB_SIZE: Tuple[int, int] = (1024, 1024)  # fallback thumbnail size (px)


# setup_logging(force=True)
log = logging.getLogger(__name__)
class MainWindow(QMainWindow):
    """Main application window handling drag-and-drop and viewing."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:  # noqa: D401
        super().__init__(parent)
        self.settings = QSettings(APP_SETTINGS_ORGANIZATION, APP_SETTINGS_APPLICATION)
        dev_mode = self.settings.value("dev_mode", False, type=bool)
        title = f"WSI Align and Analyse v{get_display_version()}"
        if dev_mode:
            title += " (DEV MODE)"
        self.setWindowTitle(title)
        self.setAcceptDrops(True)
        self.resize(1200, 800)

        # --- Database Manager (multi-DB architecture) ---
        # Initialises global.db and runs legacy migration if wsi_align.db exists.
        self.db_manager = DatabaseManager(Path("data"))
        self._run_auto_migration_if_needed()

        self.project_manager = ProjectManager(self.db_manager)

        # --- Main Layout ---
        main_widget = QWidget()
        main_layout = QHBoxLayout(main_widget)
        self.setCentralWidget(main_widget)

        # --- Panels ---
        self.project_panel = ProjectPanel(self.project_manager)
        self.detail_panel = DetailPanel(self.project_manager)
        
        # Create progress widget first (needed for viewer)
        # (will be added to status bar later)
        self.progress_widget = ProgressBarWidget()
        
        # Create viewer with project_manager and progress_widget
        self.viewer = SlideViewer(
            project_manager=self.project_manager, 
            progress_widget=self.progress_widget
        )
        # Inject viewer so DetailPanel can access transforms for save/reset
        self.detail_panel.set_viewer(self.viewer)

        # --- Visual QA Dock ---
        self._vqa_panel = VisualQaPanel()
        self._vqa_dock = QDockWidget("Visual QA", self)
        self._vqa_dock.setObjectName("VisualQaDock")
        self._vqa_dock.setWidget(self._vqa_panel)
        self._vqa_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea |
            Qt.DockWidgetArea.RightDockWidgetArea |
            Qt.DockWidgetArea.BottomDockWidgetArea
        )
        self._vqa_dock.setFloating(True)
        self._vqa_dock.hide()
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._vqa_dock)

        # --- Splitter ---
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.project_panel)
        splitter.addWidget(self.detail_panel)

        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_splitter.addWidget(splitter)
        main_splitter.addWidget(self.viewer)

        # Set initial sizes to a 10/10/80 ratio
        total_width = self.size().width()
        splitter.setSizes([int(total_width * 0.1), int(total_width * 0.1)])
        main_splitter.setSizes([int(total_width * 0.2), int(total_width * 0.8)])

        main_layout.addWidget(main_splitter)

        # --- Menu, status bar, etc. ---
        self._create_actions()
        self._create_menus()
        self._create_status_bar()

        # --- Worker threads ---
        # Slide import (single WSI)
        self._import_thread: Optional[QThread] = None
        self._import_worker: Optional[ImportWorker] = None
        # QuPath project import (multi-slide + GeoJSON)
        self._proj_thread: Optional[QThread] = None
        self._proj_worker: Optional[ProjectImportWorker] = None

        # --- Spinner ---
        self.spinner = WaitingSpinner(self)

        # --- Connect signals ---
        self.setup_connections()

        # --- Load initial data ---
        self.project_panel.load_projects()

        # Keep strong reference to avoid premature GC
        self._active_import_thread = None

        # setup_logging(force=True)
        # from wsi_align_and_analyse.logging import _LOG_PATH
        # print("Logging to:", _LOG_PATH)

    def _on_vqa_mode_changed(self, mode: ViewMode) -> None:
        self.viewer.set_view_mode(mode)
        if mode in (ViewMode.OVERLAY, ViewMode.CHECKERBOARD,
                    ViewMode.JACOBIAN, ViewMode.DEFORM_GRID, ViewMode.FLASHLIGHT):
            self._vqa_dock.show()
            self._vqa_dock.raise_()

    def _on_flashlight_radius_changed(self, radius: int) -> None:
        """Forward flashlight radius to the viewer."""
        if hasattr(self.viewer, "set_vqa_flashlight_radius"):
            self.viewer.set_vqa_flashlight_radius(radius)

    def _on_deform_grid_deformed_changed(self, deformed: bool) -> None:
        """Switch deformation grid between regular and TPS-warped mode."""
        warp_field = self.viewer.get_active_vqa_warp_field()
        if deformed and warp_field is None:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.information(
                self,
                "No TPS Alignment",
                "Deformed grid requires a TPS warp field for the current reference/moving pair.\n"
                "Please apply a Smart Landmark alignment first.",
            )
            return
        if hasattr(self.viewer, "set_vqa_deform_grid_deformed"):
            self.viewer.set_vqa_deform_grid_deformed(deformed, warp_field)

    def _on_jacobian_requested(self) -> None:
        """Compute Jacobian map from the active TPS warp field and update the panel."""
        from wsi_align_and_analyse.logic.visual_qa import compute_tps_jacobian_stats
        from wsi_align_and_analyse.logic.warp_field import TPSWarpField
        from PyQt6.QtWidgets import QMessageBox
        warp_field = self.viewer.get_active_vqa_warp_field()
        if warp_field is None or not isinstance(warp_field, TPSWarpField):
            QMessageBox.information(
                self,
                "No TPS Alignment",
                "No TPS warp field is active for the current reference/moving pair.\n"
                "Please apply a Smart Landmark alignment first.",
            )
            return

        ref_width = None
        ref_height = None
        pair = self.viewer.get_visible_vqa_pair()
        if pair is not None:
            ref_md = self.viewer.get_slide_metadata(pair[0])
            if ref_md is not None:
                ref_width = int(getattr(ref_md, "width", 0)) or None
                ref_height = int(getattr(ref_md, "height", 0)) or None

        stats = compute_tps_jacobian_stats(
            warp_field,
            ref_width=ref_width,
            ref_height=ref_height,
        )
        if stats is None:
            return

        self._vqa_panel.update_jacobian_stats(stats)

        if stats["has_folds"]:
            QMessageBox.warning(
                self,
                "Topology Inversions Detected",
                f"{stats['n_fold']} fold pixels detected ({stats['pct_fold']:.2f}%).\n"
                "The TPS deformation field contains topology inversions — "
                "consider adding more landmarks or increasing regularization.",
            )

    def setup_connections(self):
        """Connect signals and slots across the application."""
        self.project_panel.project_selected.connect(self._on_project_selected)
        self.project_panel.project_imported.connect(self._on_project_imported)
        self.detail_panel.wsi_selection_changed.connect(self.viewer.set_slides)
        self.detail_panel.opacity_changed.connect(self.viewer.set_slide_opacity)
        # Gamma (brightness/contrast) control
        if hasattr(self.detail_panel, "gamma_changed"):
            self.detail_panel.gamma_changed.connect(self.viewer.set_slide_gamma)
        self.open_action.triggered.connect(self._open_dialog)
        self.import_qupath_action.triggered.connect(self._import_qupath_project_dialog)
        self.exit_action.triggered.connect(self.close)
        # Position handling: DetailPanel asks for a WSI position → forward to viewer;
        # viewer replies with position → persist via DetailPanel.
        self.detail_panel.request_wsi_position.connect(self._on_request_wsi_position)
        self.viewer.wsi_position_reported.connect(self.detail_panel.save_wsi_position)
        self.detail_panel.toggle_wsi_lock_in_viewer.connect(self.viewer.set_slide_lock_status)
        # Apply affine transforms coming from alignment
        self.detail_panel.update_wsi_transform.connect(self.viewer.set_slide_transform)
        # Manual alignment – rotate active slide
        self.detail_panel.rotate_slide.connect(self.viewer.rotate_slide)
        # Move slide after rigid alignment
        self.detail_panel.update_wsi_position.connect(self.viewer.set_slide_position)
        # Metadata: viewer emits when slide metadata ready → show in DetailPanel
        self.viewer.metadata_available.connect(self.detail_panel.update_metadata)
        # Bring slide to front when selected in the list
        self.detail_panel.wsi_brought_to_front.connect(self.viewer.bring_slide_to_front)
        # Update label when slide actually loads in viewer
        self.viewer.slide_actually_loaded.connect(self.detail_panel.on_slide_loaded_in_viewer)
        # Show/hide loading overlay when features are loading
        self.viewer.features_loading_started.connect(self.detail_panel.on_features_loading_started)
        self.viewer.features_loading_finished.connect(self.detail_panel.on_all_slides_loaded)
        # Highlight class when clicked in the Classes list
        self.detail_panel.highlight_class.connect(self.viewer.highlight_class)
        # Toggle class visibility
        self.detail_panel.set_class_visibility.connect(self.viewer.set_class_visibility)
        # Batch class visibility
        self.detail_panel.set_batch_class_visibility.connect(self.viewer.set_batch_class_visibility)
        # Reload features (e.g., after class rename)
        self.detail_panel.reload_features.connect(self.viewer.reload_features)
        # Connect menu actions
        self.export_action.triggered.connect(self.detail_panel.on_export_clicked)
        self.transfer_layers_action.triggered.connect(self.detail_panel.on_transfer_clicked)
        # Update export menu state when selection changes
        self.detail_panel.selection_changed.connect(self._update_export_menu_state)

        # Visual QA dock signals
        self._vqa_panel.mode_changed.connect(self._on_vqa_mode_changed)
        self._vqa_panel.opacity_ref_changed.connect(self.viewer.set_vqa_opacity_ref)
        self._vqa_panel.opacity_mov_changed.connect(self.viewer.set_vqa_opacity_mov)
        self._vqa_panel.cell_size_changed.connect(self.viewer.set_vqa_cell_size)
        self._vqa_panel.grid_offset_changed.connect(self.viewer.set_vqa_grid_offset)
        self._vqa_panel.flashlight_radius_changed.connect(self._on_flashlight_radius_changed)
        self._vqa_panel.deform_grid_deformed_changed.connect(self._on_deform_grid_deformed_changed)
        self._vqa_panel.deform_grid_spacing_changed.connect(self.viewer.set_vqa_deform_grid_spacing)
        self._vqa_panel.jacobian_requested.connect(self._on_jacobian_requested)

    # -------------------- drag-and-drop overrides --------------------
    def dragEnterEvent(self, event):  # type: ignore[override]
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):  # type: ignore[override]
        mime_data = event.mimeData()
        if mime_data.hasUrls():
            for url in mime_data.urls():
                self._open_slide(Path(url.toLocalFile()))
            event.acceptProposedAction()

    # -------------------- menu & actions -----------------------------
    def _create_actions(self) -> None:  # noqa: D401
        """Create basic File menu actions."""
        self.open_action = QAction("&Open WSI File(s)...", self)
        self.import_qupath_action = QAction("&Import QuPath Project...", self)
        self.import_project_action = QAction("Import &Project...", self)
        self.export_action = QAction("&Export to QuPath...", self)
        self.export_project_action = QAction("Export Pro&ject...", self)
        self.export_action.setEnabled(False)  # Disabled by default
        self.export_project_action.setEnabled(False)
        self.transfer_layers_action = QAction("&Transfer Layers...", self)
        self.exit_action = QAction("E&xit", self)
        self.exit_action.setShortcut(QKeySequence.StandardKey.Quit)

        self.app_settings_action = QAction("App settings", self)
        self.db_backup_action = QAction("Database backup", self)
        self.restore_db_action = QAction("Restore Database", self)
        self.app_settings_action.triggered.connect(self._open_app_settings)
        self.db_backup_action.triggered.connect(self._perform_db_backup)
        self.restore_db_action.triggered.connect(self._restore_db)
        
        self.compact_db_action = QAction("Compact Database", self)
        self.compact_db_action.triggered.connect(self._compact_db)
        
        self.clear_cache_action = QAction("Clear Cache", self)
        self.clear_cache_action.triggered.connect(self._clear_cache)
        
        # Help menu actions
        self.about_action = QAction("&About", self)
        self.about_action.triggered.connect(self._show_about_dialog)

        # Statistics menu actions
        self.alignment_stats_action = QAction("Alignment Statistics", self)
        self.alignment_stats_action.triggered.connect(self._show_alignment_stats)
        self.landmark_set_stats_action = QAction("Landmark Set Statistics", self)
        self.landmark_set_stats_action.triggered.connect(self._show_landmark_set_stats)

        self.import_project_action.triggered.connect(self.project_panel.import_project)
        self.export_project_action.triggered.connect(self.project_panel.export_project)

    def _show_alignment_stats(self):
        """Show the Alignment Statistics dialog."""
        session = self.db_manager.project_session
        if session is None:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.information(self, "No Project", "Please open a project first.")
            return
        dlg = AlignmentStatsDialog(session, self)
        dlg.exec()

    def _show_landmark_set_stats(self):
        """Show Smart Landmark set metrics dialog."""
        session = self.db_manager.project_session
        if session is None:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.information(self, "No Project", "Please open a project first.")
            return
        dlg = LandmarkSetStatsDialog(session, self)
        dlg.exec()

    def _open_app_settings(self):
        dlg = AppSettingsDialog(self)
        dlg.exec()

    def _perform_db_backup(self):
        """Back up all databases (global + all projects) with a MANIFEST.json.

        Replaces the legacy single-file backup. The backup directory defaults
        to the value stored in app settings ("db_backup_path").
        """
        reply = QMessageBox.question(
            self,
            "Backup Database",
            "Make a full backup of all databases (global + all projects)?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )

        if reply != QMessageBox.StandardButton.Yes:
            return

        settings = QSettings(APP_SETTINGS_ORGANIZATION, APP_SETTINGS_APPLICATION)
        backup_path = settings.value("db_backup_path", "") or os.getcwd()

        try:
            manifest_path = self.db_manager.backup_all(Path(backup_path))
            QMessageBox.information(
                self, "Success",
                f"Backup created.\nManifest file:\n{manifest_path}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to create backup:\n{e}")

    def _restore_db(self):
        """Restore all databases from a backup MANIFEST.json.

        Closes all connections, restores from manifest, then reinitialises
        the UI.  Falls back to a rollback copy if restore fails.
        """
        settings = QSettings(APP_SETTINGS_ORGANIZATION, APP_SETTINGS_APPLICATION)
        backup_path = settings.value("db_backup_path", os.getcwd())

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Backup Manifest to Restore",
            backup_path,
            "Manifest files (MANIFEST.json);;All files (*)"
        )

        if not path:
            return

        reply = QMessageBox.warning(
            self,
            "Confirm Restore",
            "WARNING: This will overwrite ALL current databases.\n"
            "A rollback copy will be kept automatically.\n\n"
            "The application will reload after restore.\n\n"
            "Are you sure you want to proceed?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )

        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            # Remember absolute data_dir before closing (db_manager will be replaced)
            _data_dir = self.db_manager.data_dir
            self.db_manager.close_all()
            self.db_manager.restore_from_backup(Path(path))

            # Clear feature disk cache — restored DB may have different feature data.
            # Cache dirs are named .cache/project_<guid>/ next to data_dir.
            _cache_root = _data_dir.parent / ".cache"
            if _cache_root.exists():
                import shutil as _shutil
                _shutil.rmtree(_cache_root, ignore_errors=True)
                log.info("Feature cache cleared after restore: %s", _cache_root)

            # Re-initialise DatabaseManager + ProjectManager against restored data/
            self.db_manager = DatabaseManager(_data_dir)
            self.project_manager = ProjectManager(self.db_manager)

            # Update ALL components that hold a project_manager reference
            self.project_panel.project_manager = self.project_manager
            if hasattr(self, "viewer"):
                # SlideViewer passes its own project_manager to FeatureLoaderWorker
                self.viewer.project_manager = self.project_manager
            if hasattr(self, "detail_panel"):
                self.detail_panel.project_manager = self.project_manager
                # wsi_list_panel holds its own project_manager reference
                if hasattr(self.detail_panel, "wsi_list_panel"):
                    self.detail_panel.wsi_list_panel.project_manager = self.project_manager

            # Refresh UI
            self.project_panel.load_projects()
            self.detail_panel.clear_details()

            QMessageBox.information(self, "Success", "Database restored successfully.")

        except Exception as e:
            QMessageBox.critical(
                self, "Restore Failed",
                f"Failed to restore database:\n{e}\n\nOriginal data is preserved in rollback copy."
            )
            # Best-effort recovery
            try:
                _data_dir = getattr(self.db_manager, "data_dir", None) or Path("data").resolve()
                self.db_manager = DatabaseManager(_data_dir)
                self.project_manager = ProjectManager(self.db_manager)
                self.project_panel.project_manager = self.project_manager
            except Exception:
                pass

    def _compact_db(self):
        """Compact the database to reclaim space."""
        reply = QMessageBox.question(
            self,
            "Compact Database",
            "This will compact the database to reclaim unused space.\n"
            "The application might freeze for a moment.\n\n"
            "Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply != QMessageBox.StandardButton.Yes:
            return

        # Show a wait cursor
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            import sqlite3
            # VACUUM global DB and open project DB to reclaim space.
            # SQLite VACUUM must run outside a transaction (no active connection).
            self.db_manager.close_all()
            for db_path in [
                str(self.db_manager.data_dir / "global.db"),
            ]:
                with sqlite3.connect(db_path) as _c:
                    _c.execute("VACUUM")
            # Re-initialise db_manager after dispose
            self.db_manager = DatabaseManager(Path("data"))
            self.project_manager = ProjectManager(self.db_manager)
            QMessageBox.information(self, "Success", "Database compacted successfully.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to compact database:\n{e}")
            try:
                self.db_manager = DatabaseManager(Path("data"))
                self.project_manager = ProjectManager(self.db_manager)
            except Exception:
                pass
        finally:
            QApplication.restoreOverrideCursor()
    
    def _clear_cache(self):
        """Clear the feature cache directory."""
        cache_path = read_feature_cache_dir(self.settings) / ".cache"
        
        if not cache_path.exists():
            QMessageBox.information(
                self,
                "Cache Empty",
                "Cache directory does not exist. Nothing to clear."
            )
            return
        
        # Calculate cache size for info
        try:
            cache_size = sum(f.stat().st_size for f in cache_path.rglob("*") if f.is_file())
            cache_size_mb = cache_size / (1024 * 1024)
        except Exception:
            cache_size_mb = 0
        
        reply = QMessageBox.question(
            self,
            "Clear Cache",
            f"This will delete all cached feature data.\n"
            f"Cache size: {cache_size_mb:.1f} MB\n"
            f"Location: {cache_path}\n\n"
            "Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply != QMessageBox.StandardButton.Yes:
            return
        
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            cache_manager = getattr(self.viewer, "feature_cache_manager", None)
            if cache_manager is not None:
                cache_manager.clear_all_cache()

            # Remove all contents of .cache directory
            shutil.rmtree(cache_path)
            cache_path.mkdir(parents=True, exist_ok=True)
            
            # Keep active cache manager consistent after external removal.
            if cache_manager is not None:
                cache_manager.cache_dir.mkdir(parents=True, exist_ok=True)
            
            QMessageBox.information(
                self,
                "Cache Cleared",
                f"Successfully cleared {cache_size_mb:.1f} MB of cached data."
            )
        except Exception as e:
            QMessageBox.critical(
                self,
                "Error",
                f"Failed to clear cache:\n{e}"
            )
        finally:
            QApplication.restoreOverrideCursor()
    
    def _show_about_dialog(self):
        """Show the About dialog."""
        dlg = AboutDialog(self)
        dlg.exec()

    def _create_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction(self.open_action)
        file_menu.addAction(self.import_qupath_action)
        file_menu.addAction(self.import_project_action)
        file_menu.addSeparator()
        file_menu.addAction(self.export_action)
        file_menu.addAction(self.export_project_action)
        file_menu.addSeparator()
        file_menu.addAction(self.exit_action)

        # View menu
        view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction(self._vqa_dock.toggleViewAction())
        self._vqa_dock.toggleViewAction().setText("Visual QA")

        # Layers menu
        layers_menu = self.menuBar().addMenu("&Layers")
        layers_menu.addAction(self.transfer_layers_action)

        # Statistics menu
        stats_menu = self.menuBar().addMenu("S&tatistics")
        stats_menu.addAction(self.alignment_stats_action)
        stats_menu.addAction(self.landmark_set_stats_action)

        # Settings menu
        settings_menu = self.menuBar().addMenu("&Settings")
        settings_menu.addAction(self.app_settings_action)
        settings_menu.addAction(self.db_backup_action)
        settings_menu.addAction(self.restore_db_action)
        settings_menu.addAction(self.compact_db_action)
        settings_menu.addSeparator()
        settings_menu.addAction(self.clear_cache_action)

        # Help menu
        help_menu = self.menuBar().addMenu("&Help")
        help_menu.addAction(self.about_action)

    def _create_status_bar(self) -> None:
        self.status_bar = QStatusBar()
        self.status_label = QLabel("Ready")
        self.status_bar.addPermanentWidget(self.status_label)
        # --- Progress widget ---
        # Already created above and passed to viewer
        self.status_bar.addPermanentWidget(self.progress_widget)
        self.setStatusBar(self.status_bar)

    # -------------------- slide handling -----------------------------
    def _open_slide(self, path: Path) -> None:
        """Trigger the import of a new WSI file."""
        if not path.is_file():
            return

        # self.spinner.start()  # spinner disabled
        self.status_bar.showMessage(f"Importing {path.name}...")

        # --- Setup Worker Thread ---
        # Always create a **new** thread instance. The previous QThread object
        # is deleted once the import is finished, so re-using it triggers
        # "wrapped C/C++ object of type QThread has been deleted".
        self._import_thread = QThread()
        self._import_worker = ImportWorker(path)
        self._import_worker.moveToThread(self._import_thread)

        # --- Connect signals ---
        self._import_thread.started.connect(self._import_worker.run)
        self._import_worker.finished.connect(self._on_import_finished)
        self._import_worker.error.connect(self._on_import_error)

        # --- Cleanup ---
        self._import_worker.finished.connect(self._import_thread.quit)
        self._import_worker.finished.connect(self._import_worker.deleteLater)
        self._import_thread.finished.connect(self._import_thread.deleteLater)

        self._import_thread.start()

    def _on_import_error(self, msg: str):
        # self.spinner.stop()  # spinner disabled
        self.status_bar.showMessage("Import failed")
        QMessageBox.critical(self, "Import Error", msg)

    def _on_import_finished(self):
        # self.spinner.stop()  # spinner disabled
        self.status_bar.showMessage("Import finished", 3000)  # message disappears after 3s
        self.project_panel.load_projects()  # Refresh project list

        # Reset thread/worker references so that a fresh pair will be
        # created the next time an import is triggered.
        self._import_worker = None
        self._import_thread = None

    def _on_request_wsi_position(self, wsi_id: int):
        """Handle the request for a WSI's current position from the viewer."""
        self.viewer.report_wsi_position(wsi_id)

    def _on_project_selected(self, project_id: int) -> None:
        """Open the project database then notify DetailPanel.

        Called when a project is selected in ProjectPanel. Ensures the correct
        project DB is open *before* DetailPanel starts querying it.

        Args:
            project_id: GlobalProject.id, or -1 when selection is cleared.
        """
        if project_id > 0:
            try:
                self.db_manager.open_project_by_id(project_id)
                # Populate pm.current_project with the local Project row so
                # that export / import logic can read qupath_project_link, etc.
                self.project_manager.load_project(project_id)

                # Update feature cache to use the project's GUID as directory key.
                # This must happen AFTER open_project_by_id so the GUID is available.
                guid = self.db_manager.current_project_guid
                if guid and self.project_manager.feature_cache_manager:
                    self.project_manager.feature_cache_manager.set_project_guid(guid)

            except Exception:
                log.error(
                    "Failed to open project id=%d", project_id, exc_info=True
                )

        self.detail_panel.load_project_details(project_id)

        # Refresh DB info panel with live counts (available only when project is open)
        guid = self.db_manager.current_project_guid if project_id > 0 else None
        self.project_panel.refresh_db_info(guid)
        self._update_export_menu_state()

    def _on_project_imported(self, project_id: int) -> None:
        """Select the imported project and offer relinking for missing WSIs."""
        self.project_panel.select_project_by_id(project_id)
        self._prompt_relink_missing_wsi(project_id)

    def _prompt_relink_missing_wsi(self, project_id: int) -> None:
        """Offer to relink missing WSI files for the selected imported project."""
        if project_id <= 0:
            return

        if self.detail_panel.current_project_id != project_id:
            try:
                self.db_manager.open_project_by_id(project_id)
                self.project_manager.load_project(project_id)
            except Exception:
                log.error("Failed to open imported project id=%d", project_id, exc_info=True)
                return
            self.detail_panel.load_project_details(project_id)

        missing_ids = self.detail_panel.wsi_list_panel.get_missing_wsi_ids()
        if not missing_ids:
            return

        reply = QMessageBox.question(
            self,
            "Relink Missing WSI Files",
            f"The imported project references {len(missing_ids)} missing WSI file"
            f"{'s' if len(missing_ids) != 1 else ''}.\n\n"
            "Do you want to relink them now?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.detail_panel._on_relink_wsi_requested(missing_ids)


    def _update_export_menu_state(self) -> None:
        """Update the export menu action state based on selection."""
        self.export_action.setEnabled(self.detail_panel.can_export())
        self.export_project_action.setEnabled(self.project_panel.project_list_view.currentIndex().isValid())

    def _open_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Open WSI slide(s)",
            "",
            "WSI files (*.svs *.ndpi *.vsi *.tif *.tiff);;All files (*)",
        )
        if paths:
            for path in paths:
                self._open_slide(Path(path))

    def _import_qupath_project_dialog(self) -> None:
        """Choose QuPath project file and import only WSI records."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import QuPath Project",
            "",
            "QuPath project files (*.qpproj);;All files (*)",
        )
        if not path:
            return

        self._import_qupath_project(
            Path(path),
            allowed_classes=None,
            import_features=False,
        )

    def _import_qupath_project(
        self,
        path: Path,
        allowed_classes: set[str] | None,
        *,
        import_features: bool = True,
    ) -> None:
        """Trigger the import of a QuPath project in a background thread."""

        # Setup progress reporting for the status bar widget
        progress = ProgressReporter(text=f"Importing {path.name}")
        self.progress_widget.attach(progress)
        progress.set_progress(0, f"Importing {path.name}…")

        # self.spinner.start()  # spinner disabled
        self.status_bar.showMessage(f"Importing QuPath project: {path.name}…")

        # --- Setup worker thread ---
        self._proj_thread = QThread()
        self._proj_worker = ProjectImportWorker(
            project_path=path,
            # Use the already-resolved absolute path from db_manager to avoid
            # CWD-relative path bugs when the worker thread runs.
            data_dir=self.db_manager.data_dir,
            progress=progress,
            allowed_classes=allowed_classes,
            import_features=import_features,
        )
        self._proj_worker.moveToThread(self._proj_thread)

        # Connect signals — order matters for correctness:
        # 1. Deliver result to the main-thread handler first (DirectConnection so it
        #    runs synchronously in the main thread when the signal crosses the thread
        #    boundary via the event loop).
        self._proj_thread.started.connect(self._proj_worker.run)
        self._proj_worker.finished.connect(
            self._on_project_import_finished, Qt.ConnectionType.QueuedConnection
        )
        self._proj_worker.error.connect(
            self._on_import_error, Qt.ConnectionType.QueuedConnection
        )

        # 2. After the result is processed → stop the thread.
        self._proj_worker.finished.connect(self._proj_thread.quit)

        # 3. Cleanup objects only after the thread has fully stopped.
        self._proj_thread.finished.connect(self._proj_worker.deleteLater)
        self._proj_thread.finished.connect(self._proj_thread.deleteLater)

        self._proj_thread.start()

        # Keep strong reference to avoid premature GC
        self._active_import_thread = self._proj_thread

    # ------------------------------------------------------------------
    def _on_project_import_finished(self, project_name: str | None) -> None:
        """Handle completion of background QuPath project import."""
        # self.spinner.stop()  # spinner disabled
        log.info("_on_project_import_finished: received project_name=%r", project_name)

        if project_name:
            self.status_bar.showMessage(
                f"Successfully imported project '{project_name}'", 5000
            )
            # The worker used a separate DatabaseManager connection to commit the
            # project. The main thread's global_session has a stale identity map
            # and won't see the new row without expire_all().
            self.db_manager.global_session.expire_all()
            self.project_panel.load_projects()
        else:
            self.status_bar.showMessage("QuPath project import failed", 5000)

        # Ensure progress bar shows 100 % and then idle
        self.progress_widget.reset()

        # --- ensure worker thread stops cleanly ---
        if self._active_import_thread:
            self._active_import_thread.quit()
            self._active_import_thread.wait()
            self._active_import_thread = None

        # Reset references so a fresh worker can be created next time
        self._proj_worker = None
        self._proj_thread = None

    def _on_import_error(self, msg: str) -> None:
        # self.spinner.stop()  # spinner disabled
        self.status_bar.showMessage("Import failed", 5000)
        QMessageBox.critical(self, "Import Error", msg)

        # Clean up thread to avoid Qt warning
        if self._active_import_thread:
            self._active_import_thread.quit()
            self._active_import_thread.wait()
            self._active_import_thread = None

    def _run_auto_migration_if_needed(self) -> None:
        """Run the legacy database migration on startup if wsi_align.db is present.

        Called once during __init__ after DatabaseManager is created.

        Safety rules:
        - Uses the same absolute paths as ``scripts/migrate_to_multidb.py``
          (``MIGRATED_FLAG``, ``MIGRATION_FLAG``) to avoid CWD mismatch.
        - Skips if ``.migration_in_progress`` flag exists — a previous attempt
          was interrupted; requires manual cleanup to avoid data corruption.
        - Closes DatabaseManager before calling migrate() so that global.db
          is not held open (WAL lock conflict with the migration's sqlite3 conn).
        - Reinitialises DatabaseManager from the migrated data/ after success.
        - Non-fatal: any error is logged and the app continues.
        """
        from scripts.migrate_to_multidb import DATA_DIR, MIGRATION_FLAG, MIGRATED_FLAG, LEGACY_DB

        if not LEGACY_DB.exists() or MIGRATED_FLAG.exists():
            return  # Nothing to migrate, or already done

        if MIGRATION_FLAG.exists():
            log.warning(
                "Previous auto-migration was interrupted (%s exists). "
                "Delete this flag manually and restart to retry.",
                MIGRATION_FLAG,
            )
            return  # Do NOT re-run — the script would wipe data/, but we already have global.db open

        try:
            from scripts.migrate_to_multidb import migrate

            log.info("Detected legacy database – running auto-migration …")

            # Release global.db lock BEFORE migration touches data/
            self.db_manager.close_all()

            migrate()

            # Re-open DatabaseManager against the freshly migrated data/
            self.db_manager = DatabaseManager(DATA_DIR)

            log.info("Auto-migration complete")
        except Exception as exc:
            log.error("Auto-migration failed: %s", exc, exc_info=True)
            # Reinitialise DatabaseManager regardless (it may have been closed)
            try:
                self.db_manager = DatabaseManager(DATA_DIR)
            except Exception:
                log.error("Could not reinitialise DatabaseManager after failed migration", exc_info=True)


    def closeEvent(self, event: QCloseEvent) -> None:
        """Clean up all resources on window close."""
        # Close multi-DB connections first
        try:
            self.db_manager.close_all()
        except Exception:
            log.warning("Error closing db_manager", exc_info=True)
        if self._import_thread:
            self._import_thread.quit()
            self._import_thread.wait()
        if self._proj_thread:
            self._proj_thread.quit()
            self._proj_thread.wait()
        super().closeEvent(event)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _numpy_to_qpixmap(arr: np.ndarray) -> QPixmap:  # noqa: D401
    """Convert RGB uint8 numpy array to QPixmap."""
    if arr.dtype != np.uint8:
        raise ValueError("Expected uint8 image array")
    h, w, _ = arr.shape
    img = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(img.copy())


def _fmt_metadata(meta: Optional[WSIMetadata]) -> str:  # noqa: D401
    if meta is None:
        return "No metadata available"
    return (
        f"Dimensions: {meta.width}×{meta.height}\n"
        f"Pixel size: {meta.pixel_size_x:.4f} × {meta.pixel_size_y:.4f} µm\n"
        f"Magnification levels: {meta.magnification_levels}\n"
        f"Format: {meta.format_type}"
    )


# ----------------------------------------------------------------------
# Entry-point convenience
# ----------------------------------------------------------------------

def run_app() -> None:  # noqa: D401
    """Entry point for launching the Qt application."""

    # Honour optional environment variable to control console log level
    import os

    # (Re)initialise logging so console/file handlers are active even when GUI
    # is launched from a fresh process.
    # debug_env = os.getenv("WSI_DEBUG", "1") in {"1", "true", "True"}
    # setup_logging(debug=debug_env, force=True)


    # NOTE: initialize_database() removed — it created the legacy wsi_align.db.
    # Schema initialisation is now handled by DatabaseManager.__init__ (data/global.db).
    # Legacy migration is handled by _run_auto_migration_if_needed().


    # route Qt messages to python logging
    def _qt_handler(mode, context, message):  # noqa: ANN001
        # qtlog = get_logger("Qt")
        log = logging.getLogger("Qt")
        log.warning(message.strip())

    qInstallMessageHandler(_qt_handler)

    # log uncaught exceptions
    import sys

    def _excepthook(exc_type, exc, tb):  # noqa: ANN001
        # print("Uncaught exception", exc_info=(exc_type, exc, tb))
        log.exception(f"Uncaught exception: {exc}", exc_info=(exc_type, exc, tb))
        # Print uncaught exception information to console for quick debugging
        # print("Uncaught exception:", exc)
        
        sys.__excepthook__(exc_type, exc, tb)

    sys.excepthook = _excepthook

    # import jpype
    # import paquo

    # def ensure_jvm():
    #     if not jpype.isJVMStarted():
    #         # Optional JVM flags – see section 3
    #         jpype.startJVM(classpath=paquo.classpath())

    from wsi_align_and_analyse.logic import db_cleanup as _dbc
    import atexit
    atexit.register(_dbc.reset_sqlite_journal_mode)

    app = QApplication(sys.argv)
    # Also connect Qt signal in case of orderly quit
    app.aboutToQuit.connect(_dbc.reset_sqlite_journal_mode)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


