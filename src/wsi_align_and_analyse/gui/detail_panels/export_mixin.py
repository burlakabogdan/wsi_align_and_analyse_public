from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, QThread
from PyQt6.QtWidgets import QDialog, QFileDialog, QMessageBox

from ...logic.progress import ProgressReporter
from ..export_worker import ExportWorker


class ExportMixin:
    """Mixin for DetailPanel: GeoJSON export."""

    def on_export_clicked(self) -> None:
        """Export annotations & positive cells of the selected slide to GeoJSON."""
        selected_ids = self.wsi_list_panel.get_selected_wsi_ids()

        if len(selected_ids) != 1:
            QMessageBox.warning(self, "Selection Error", "Please select exactly one WSI file to export.")
            return

        wsi_id = selected_ids[0]

        project_root: Path | None = self.project_manager.get_project_root()

        filename_override: str | None = None
        if project_root is None or not project_root.exists():
            wsi_row = self.project_manager.get_wsi_file_by_id(wsi_id)
            if not wsi_row:
                QMessageBox.warning(self, "Export Error", "Failed to locate WSI entry.")
                return

            suggested_name = f"{Path(wsi_row.path).stem}_exported.geojson"
            save_path_str, _ = QFileDialog.getSaveFileName(
                self,
                "Save GeoJSON Export",
                str(Path.home() / suggested_name),
                "GeoJSON files (*.geojson *.json);;All files (*)",
            )
            if not save_path_str:
                return
            sel_path = Path(save_path_str)
            project_root = sel_path.parent
            if sel_path.name != suggested_name:
                filename_override = sel_path.name

        classes = self.project_manager.get_wsi_classes(wsi_id)

        if not classes:
            QMessageBox.warning(self, "No Classes Found", "No classes found for this WSI. Nothing to export.")
            return

        wsi_row = self.project_manager.get_wsi_file_by_id(wsi_id)
        wsi_name = Path(wsi_row.path).stem if wsi_row else "Unknown"

        class_counts = {
            cls["name"]: self.project_manager.count_features_by_class(wsi_id, cls["name"])
            for cls in classes
        }

        from ..dialogs.export_class_selection_dialog import ExportClassSelectionDialog
        class_dialog = ExportClassSelectionDialog(
            classes, wsi_name=wsi_name, class_counts=class_counts, parent=self
        )
        if class_dialog.exec() != QDialog.DialogCode.Accepted:
            return

        selected_classes = class_dialog.selected_classes()
        if not selected_classes:
            QMessageBox.warning(self, "No Classes Selected", "No classes selected for export.")
            return
        all_class_names = {cls["name"] for cls in classes}
        effective_loss_mode = "strict" if selected_classes == all_class_names else "soft"

        progress = ProgressReporter(text="Exporting GeoJSON…")
        main_win = self.window()
        if hasattr(main_win, "progress_widget"):
            main_win.progress_widget.attach(progress)

        self._export_thread = QThread()
        self._export_worker = ExportWorker(
            wsi_id,
            project_root,
            project_db_path=self.project_manager.db_path,
            filename=filename_override,
            progress=progress,
            allowed_classes=selected_classes,
            loss_mode=effective_loss_mode,
        )
        self._export_worker.moveToThread(self._export_thread)

        self._export_thread.started.connect(self._export_worker.run)
        self._export_worker.finished.connect(self._on_export_finished, Qt.ConnectionType.QueuedConnection)
        self._export_worker.error.connect(self._on_export_error, Qt.ConnectionType.QueuedConnection)
        self._export_worker.finished.connect(self._export_thread.quit)
        self._export_worker.finished.connect(self._export_worker.deleteLater)
        self._export_thread.finished.connect(self._export_thread.deleteLater)

        self._export_thread.start()

    def _on_export_finished(self, out_path: Path | None) -> None:
        main_win = self.window()
        if hasattr(main_win, "progress_widget"):
            main_win.progress_widget.reset()

        if out_path:
            QMessageBox.information(
                self, "Export Successful", f"Successfully exported GeoJSON to:\n{out_path}"
            )
        else:
            QMessageBox.critical(self, "Export Error", "Export failed.")

    def _on_export_error(self, msg: str) -> None:
        main_win = self.window()
        if hasattr(main_win, "progress_widget"):
            main_win.progress_widget.reset()
        QMessageBox.critical(self, "Export Error", msg)
