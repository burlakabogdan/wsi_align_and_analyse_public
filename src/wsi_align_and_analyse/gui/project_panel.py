from __future__ import annotations


from typing import TYPE_CHECKING, Optional
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QStandardItem, QStandardItemModel
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QListView,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..logic.progress import ProgressReporter  # <-- runtime import for progress bar support
from .db_info_panel import DatabaseInfoPanel

# from wsi_align_and_analyse.logging import get_logger, setup_logging
import logging  

if TYPE_CHECKING:
    from ..logic.project_manager import ProjectManager
    from ..logic.progress import ProgressReporter


# setup_logging(debug=True, force=True)
log = logging.getLogger(__name__)

class ProjectPanel(QGroupBox):
    """A panel that displays a list of projects and allows basic CRUD operations."""

    project_selected = pyqtSignal(int)
    project_imported = pyqtSignal(int)

    def __init__(self, project_manager: ProjectManager, parent: Optional[QWidget] = None):
        super().__init__("Projects", parent)
        self.project_manager = project_manager

        self.project_list_view = QListView()
        self.project_model = QStandardItemModel()
        self.project_list_view.setModel(self.project_model)
        self.project_list_view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        self.add_button = QPushButton("Add")
        self.edit_button = QPushButton("Edit")
        self.delete_button = QPushButton("Delete")

        # DB Info panel – shown on demand as a dialog, not inline
        db_manager = getattr(project_manager, '_db_manager', None)
        self._db_manager = db_manager

        self.setup_layout()
        self.setup_connections()

        self.load_projects()

    def setup_layout(self):
        """Set up the layout for the project panel."""
        layout = QVBoxLayout(self)
        layout.addWidget(self.project_list_view)

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.add_button)
        button_layout.addWidget(self.edit_button)
        button_layout.addWidget(self.delete_button)
        layout.addLayout(button_layout)

    def setup_connections(self):
        """Set up signal-slot connections."""
        self.add_button.clicked.connect(self.add_project)
        self.edit_button.clicked.connect(self.edit_project)
        self.delete_button.clicked.connect(self.delete_project)
        self.project_list_view.selectionModel().selectionChanged.connect(self.on_selection_changed)
        # Right-click context menu
        self.project_list_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.project_list_view.customContextMenuRequested.connect(self._show_context_menu)

    def on_selection_changed(self, selected, deselected) -> None:
        """Emit a signal when the selected project changes."""
        if selected.indexes():
            project_id = selected.indexes()[0].data(Qt.ItemDataRole.UserRole)
            self.project_selected.emit(project_id)
        else:
            self.project_selected.emit(-1)

    def refresh_db_info(self, guid: Optional[str]) -> None:
        """No-op kept for API compatibility (info shown on demand as dialog)."""

    def load_projects(self) -> None:
        """Load projects from the project manager and populate the list view."""
        self.project_model.clear()
        projects = self.project_manager.get_all_projects()
        for project in projects:
            item = QStandardItem(project.name)
            item.setData(project.id, Qt.ItemDataRole.UserRole)
            self.project_model.appendRow(item)

    def add_project(self) -> None:
        """Add a new project."""
        text, ok = QInputDialog.getText(self, "Add Project", "Enter project name:")
        if text and ok:
            new_project = self.project_manager.create_project(text)
            if new_project:
                self.load_projects()
            else:
                QMessageBox.warning(self, "Error", f"A project with the name '{text}' may already exist or another error occurred.")

    def edit_project(self) -> None:
        """Edit the selected project's name."""
        selected_index = self.project_list_view.currentIndex()
        if not selected_index.isValid():
            QMessageBox.warning(self, "No Selection", "Please select a project to edit.")
            return

        project_id = selected_index.data(Qt.ItemDataRole.UserRole)
        current_name = selected_index.data(Qt.ItemDataRole.DisplayRole)

        text, ok = QInputDialog.getText(self, "Edit Project", "Enter new project name:", text=current_name)
        if text and ok and text != current_name:
            if self.project_manager.update_project_name(project_id, text):
                self.load_projects()
            else:
                QMessageBox.warning(self, "Error", f"Could not update project. A project with the name '{text}' may already exist.")

    def _show_context_menu(self, pos) -> None:
        """Show right-click context menu on the project list."""
        menu = QMenu(self)
        import_action = menu.addAction("Import project…")
        export_action = menu.addAction("Export project…")
        menu.addSeparator()
        info_action = menu.addAction("Show Database Info…")
        menu.addSeparator()
        restore_action = menu.addAction("Restore deleted project…")
        action = menu.exec(self.project_list_view.viewport().mapToGlobal(pos))
        if action is import_action:
            self.import_project()
        elif action is export_action:
            self.export_project()
        elif action is restore_action:
            self.restore_project()
        elif action is info_action:
            self._show_db_info_dialog()

    def select_project_by_id(self, project_id: int) -> bool:
        """Select a project row by its global registry id."""
        for row in range(self.project_model.rowCount()):
            index = self.project_model.index(row, 0)
            if index.data(Qt.ItemDataRole.UserRole) != project_id:
                continue
            self.project_list_view.setCurrentIndex(index)
            return True
        return False

    def export_project(self) -> None:
        """Export the selected project into a portable archive."""
        selected_index = self.project_list_view.currentIndex()
        if not selected_index.isValid():
            QMessageBox.warning(self, "No Selection", "Please select a project to export.")
            return

        project_id = selected_index.data(Qt.ItemDataRole.UserRole)
        project_name = selected_index.data(Qt.ItemDataRole.DisplayRole) or "project"
        safe_name = "".join(ch if ch not in '\\/:*?\"<>|' else "_" for ch in str(project_name)).strip() or "project"
        default_name = f"{safe_name}.wsiaproj.zip"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Project",
            str(Path.cwd() / default_name),
            "Project export (*.wsiaproj.zip);;ZIP files (*.zip);;All files (*)",
        )
        if not path:
            return

        export_path = Path(path)
        progress = self._attach_progress("Exporting project…")
        self._set_progress(progress, 5, "Preparing project export…")
        success = False
        try:
            self._set_progress(progress, 35, f"Exporting to {export_path.name}…")
            success = self.project_manager.export_project(project_id, export_path)
            if success:
                self._set_progress(progress, 100, "Project exported")
                progress.finish("Done")
            else:
                progress.finish("Failed")
        finally:
            self._reset_progress_widget()

        if success:
            QMessageBox.information(self, "Project exported", f"Project exported to:\n{export_path}")
        else:
            QMessageBox.warning(self, "Export failed", "Could not export the selected project.")

    def import_project(self) -> None:
        """Import a project archive as a new local project."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Project",
            "",
            "Project export (*.wsiaproj.zip *.zip);;All files (*)",
        )
        if not path:
            return

        archive_path = Path(path)
        progress = self._attach_progress("Importing project…")
        self._set_progress(progress, 5, "Validating project export…")
        metadata = self.project_manager.read_project_export_metadata(archive_path)
        if metadata is None:
            progress.finish("Failed")
            self._reset_progress_widget()
            QMessageBox.warning(self, "Import failed", "The selected file is not a valid project export.")
            return

        project_meta = metadata.get("project") or {}
        original_name = str(project_meta.get("name") or archive_path.stem)
        original_guid = project_meta.get("guid")
        self._set_progress(progress, 20, "Checking for project conflicts…")
        existing_projects = self.project_manager.get_all_projects()
        has_name_conflict = any(project.name == original_name for project in existing_projects)
        has_guid_conflict = any(getattr(project, "guid", None) == original_guid for project in existing_projects)
        if has_name_conflict or has_guid_conflict:
            reply = QMessageBox.warning(
                self,
                "Project conflict detected",
                "A project with the same name or original export ID already exists in this app copy.\n\n"
                "The import will create a new project with a new ID, so existing data will not be overwritten.\n\n"
                "Continue?",
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Ok,
            )
            if reply != QMessageBox.StandardButton.Ok:
                progress.finish("Canceled")
                self._reset_progress_widget()
                return

        self._set_progress(progress, 55, f"Importing {archive_path.name}…")
        imported_project = self.project_manager.import_project(archive_path)
        if imported_project is None:
            progress.finish("Failed")
            self._reset_progress_widget()
            QMessageBox.warning(self, "Import failed", "Could not import the selected project.")
            return

        self._set_progress(progress, 85, "Refreshing project list…")
        self.load_projects()
        self.select_project_by_id(imported_project.id)
        self._set_progress(progress, 100, "Project imported")
        progress.finish("Done")
        self._reset_progress_widget()
        QMessageBox.information(
            self,
            "Project imported",
            "Project imported successfully. WSI files are not included in the export; you may need to relink missing files.",
        )
        self.project_imported.emit(imported_project.id)

    def _attach_progress(self, text: str) -> ProgressReporter:
        """Attach a status-bar progress reporter when available."""
        progress = ProgressReporter(text=text)
        main_win = self.window()
        progress_widget = getattr(main_win, "progress_widget", None)
        if progress_widget is not None:
            progress_widget.attach(progress)
        return progress

    @staticmethod
    def _set_progress(progress: ProgressReporter, value: int, text: str) -> None:
        """Update progress and flush UI events for synchronous tasks."""
        progress.set_progress(value, text)
        QApplication.processEvents()

    def _reset_progress_widget(self) -> None:
        """Reset the main window progress widget if present."""
        main_win = self.window()
        progress_widget = getattr(main_win, "progress_widget", None)
        if progress_widget is not None:
            progress_widget.reset()
        QApplication.processEvents()

    def _show_db_info_dialog(self) -> None:
        """Open a modal dialog showing database info for the selected project."""
        from PyQt6.QtWidgets import QDialog, QVBoxLayout, QPushButton
        selected_index = self.project_list_view.currentIndex()
        if not selected_index.isValid():
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.information(self, "No Selection", "Please select a project first.")
            return

        project_id = selected_index.data(Qt.ItemDataRole.UserRole)
        # Look up GUID
        if self._db_manager is None:
            return
        from ..db.global_models import GlobalProject as _GP
        gp = self._db_manager.global_session.query(_GP).filter_by(id=project_id).first()
        if gp is None:
            return

        dlg = QDialog(self)
        dlg.setWindowTitle(f"Database Info — {gp.name}")
        dlg.setMinimumWidth(320)
        vbox = QVBoxLayout(dlg)

        panel = DatabaseInfoPanel(self._db_manager)
        panel.setFlat(True)
        panel.refresh(gp.guid)
        vbox.addWidget(panel)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dlg.accept)
        vbox.addWidget(close_btn)

        dlg.exec()

    def restore_project(self) -> None:
        """Restore a previously deleted project from a backup folder.

        Opens a directory chooser pointing at the ``backup/`` root so the user
        can pick the ``<name>_<timestamp>`` folder created during delete.
        """
        import os as _os
        from pathlib import Path as _Path

        # Default to the backup/ folder next to data/
        db_manager = getattr(self.project_manager, '_db_manager', None)
        if db_manager and hasattr(db_manager, 'data_dir'):
            default_dir = str(db_manager.data_dir.parent / 'backup')
        else:
            default_dir = _os.getcwd()

        backup_folder = QFileDialog.getExistingDirectory(
            self,
            "Select project backup folder to restore",
            default_dir,
        )
        if not backup_folder:
            return

        log.info("Restoring single project from: %s", backup_folder)
        success = self.project_manager.restore_single_project(_Path(backup_folder))
        if success:
            self.load_projects()
            QMessageBox.information(self, "Restored", "Project restored successfully.")
        else:
            QMessageBox.warning(self, "Error", "Could not restore project. Check logs for details.")

    def delete_project(self) -> None:
        """Delete the selected project, optionally creating a backup first.

        Shows a three-option dialog:
          * **Yes + Backup** – backs up the project directory then deletes it.
          * **Yes** – deletes without backup.
          * **No** – cancels the operation.
        """
        selected_index = self.project_list_view.currentIndex()
        if not selected_index.isValid():
            QMessageBox.warning(self, "No Selection", "Please select a project to delete.")
            return

        project_id = selected_index.data(Qt.ItemDataRole.UserRole)
        project_name = selected_index.data(Qt.ItemDataRole.DisplayRole)

        # --- Three-option confirmation dialog ---
        msg = QMessageBox(self)
        msg.setWindowTitle("Delete Project")
        msg.setText(f"Delete project <b>{project_name}</b>?")
        msg.setInformativeText(
            "All WSI files and features stored in this project will be permanently removed.\n"
            "You can create a backup copy before deleting."
        )
        msg.setIcon(QMessageBox.Icon.Warning)
        btn_backup = msg.addButton("Yes, backup && delete", QMessageBox.ButtonRole.AcceptRole)
        btn_delete = msg.addButton("Yes, delete", QMessageBox.ButtonRole.DestructiveRole)
        btn_cancel = msg.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        msg.setDefaultButton(btn_cancel)
        msg.exec()

        clicked = msg.clickedButton()
        if clicked is btn_cancel:
            return

        with_backup = clicked is btn_backup

        # --- show progress in status bar ---
        progress = ProgressReporter(text="Deleting project …")
        main_win = self.window()
        if hasattr(main_win, "progress_widget"):
            main_win.progress_widget.attach(progress)  # type: ignore[attr-defined]
        progress.set_progress(0, "Deleting project …")

        log.info("Deleting project '%s' (id=%s, backup=%s)", project_name, project_id, with_backup)
        success = self.project_manager.delete_project(project_id, backup=with_backup)

        if success:
            progress.finish("Done")
            self.load_projects()
            self.project_list_view.clearSelection()
            self.project_selected.emit(-1)
        else:
            progress.finish("Failed")
            QMessageBox.warning(self, "Error", "Could not delete the project.")
