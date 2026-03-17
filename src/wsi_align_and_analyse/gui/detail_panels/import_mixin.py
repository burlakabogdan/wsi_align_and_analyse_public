from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt, QThread
from PyQt6.QtWidgets import QDialog, QFileDialog, QMessageBox

from wsi_align_and_analyse.logic.class_filter_service import ClassFilterService
from ..dialogs.class_filter_dialog import ClassFilterDialog
from ...logic.progress import ProgressReporter
from ..project_import_worker import ProjectImportWorker


class ImportMixin:
    """Mixin for DetailPanel: per-WSI GeoJSON import."""

    def _import_geojson_for_wsi(self, wsi_id: int) -> None:
        file_path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Select GeoJSON file",
            "",
            "GeoJSON files (*.geojson *.json);;All files (*)",
        )
        if not file_path_str:
            return

        geojson_path = Path(file_path_str)

        cf_service = ClassFilterService(self.project_manager.db)
        dlg = ClassFilterDialog(cf_service, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        selected_classes = dlg.selected_classes()
        allowed_classes = selected_classes or None

        if self.project_manager.has_features_for_wsi(wsi_id):
            reply = QMessageBox.question(
                self,
                "Replace existing data?",
                "This slide already contains features/measurements.\n"
                "Delete them before importing new data?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        main_win = self.window()
        progress_widget = getattr(main_win, "progress_widget", None)
        progress = ProgressReporter(text=f"Importing annotations for WSI {wsi_id}")
        if progress_widget is not None:
            progress_widget.attach(progress)
            progress.set_progress(0, "Scanning GeoJSON …")

        self._geo_thread = QThread()
        self._geo_worker = ProjectImportWorker(
            wsi_id=wsi_id,
            geojson_path=geojson_path,
            project_db_path=self.project_manager.db_path,
            progress=progress,
            allowed_classes=allowed_classes,
            loss_mode="soft" if allowed_classes else "strict",
        )
        self._geo_worker.moveToThread(self._geo_thread)

        def _on_finished(success: bool):
            if progress_widget:
                progress_widget.reset()
            self._geo_thread.quit()
            self._geo_thread.wait()
            if success:
                cache_manager = getattr(self.project_manager, "feature_cache_manager", None)
                if cache_manager is not None:
                    cache_manager.invalidate_wsi(wsi_id)

                try:
                    self.project_manager.db.expire_all()
                except Exception:
                    pass

                visible_ids = {
                    info["id"] for info in self.wsi_list_panel.get_visible_wsi_ids_and_paths()
                }
                if wsi_id in visible_ids:
                    self.reload_features.emit(wsi_id, "", "")

                QMessageBox.information(
                    self,
                    "Import successful",
                    f"Imported GeoJSON for WSI {wsi_id} from:\n{geojson_path}",
                )
                if self.current_project_id:
                    self.load_project_details(self.current_project_id)
            else:
                QMessageBox.warning(self, "Import failed", "GeoJSON import failed. Check logs for details.")

        def _on_error(msg: str):
            if progress_widget:
                progress_widget.reset()
            self._geo_thread.quit()
            self._geo_thread.wait()
            QMessageBox.critical(self, "Import Error", msg)

        self._geo_thread.started.connect(self._geo_worker.run)
        self._geo_worker.finished.connect(_on_finished, Qt.ConnectionType.QueuedConnection)
        self._geo_worker.error.connect(_on_error, Qt.ConnectionType.QueuedConnection)
        self._geo_worker.finished.connect(self._geo_worker.deleteLater)
        self._geo_thread.finished.connect(self._geo_thread.deleteLater)

        self._geo_thread.start()
