from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox, QProgressDialog
from PyQt6.QtCore import Qt

from ..dialogs.edit_class_dialog import EditClassDialog
from ...logic.progress import ProgressReporter

if TYPE_CHECKING:
    pass


class ClassMixin:
    """Mixin for DetailPanel: class list management (edit, remove, visibility)."""

    # ------------------------------------------------------------------
    # Internals expected from DetailPanel (type hints only)
    # ------------------------------------------------------------------
    project_manager: object
    layer_controls_panel: object
    _layer_settings: dict

    # signals (resolved at runtime via DetailPanel)
    highlight_class: object
    reload_features: object

    # helpers provided by DetailPanel
    def wsi_list_panel(self): ...  # noqa: D102  (attribute, not method)
    def _update_classes_list(self, wsi_id): ...

    # ------------------------------------------------------------------

    def _get_current_wsi_id_for_classes(self) -> int | None:
        """Get the WSI ID currently used for displaying classes list.

        Only returns a WSI ID if it is both selected (row highlighted) AND
        has its checkbox checked (visible).
        """
        visible_infos = self.wsi_list_panel.get_visible_wsi_ids_and_paths()
        visible_ids = {info["id"] for info in visible_infos}

        if not visible_ids:
            return None

        current_wsi_id = None
        if hasattr(self.wsi_list_panel, "get_current_wsi_id"):
            current_wsi_id = self.wsi_list_panel.get_current_wsi_id()
        if current_wsi_id in visible_ids:
            return current_wsi_id

        selected_ids = self.wsi_list_panel.get_selected_wsi_ids()
        for wsi_id in selected_ids:
            if wsi_id in visible_ids:
                return wsi_id

        return visible_infos[0]["id"]

    def _update_classes_list(self, wsi_id: int | None) -> None:
        """Populate the classes list for the given WSI."""
        if wsi_id is None:
            self.layer_controls_panel.update_classes([])
            self.layer_controls_panel.clear_class_objects_count()
            self.layer_controls_panel.set_classes_list_enabled(True)
            return

        classes = self.project_manager.get_wsi_classes(wsi_id)

        settings = self._layer_settings.get(wsi_id, {})
        class_vis = settings.get("class_visibility", {})

        for cls in classes:
            cls["visible"] = class_vis.get(cls["name"], False)

        self.layer_controls_panel.update_classes(classes)
        self.layer_controls_panel.clear_class_objects_count()

    def _on_class_clicked(self, class_name: str | None) -> None:
        self.highlight_class.emit(class_name)

    def _on_class_count_requested(self, class_name: str) -> None:
        wsi_id = self._get_current_wsi_id_for_classes()
        if not wsi_id:
            self.layer_controls_panel.clear_class_objects_count()
            return

        count = self.project_manager.count_features_by_class(wsi_id, class_name)
        self.layer_controls_panel.set_class_objects_count(count)

    def _on_remove_class_requested(self, class_name: str) -> None:
        wsi_id = self._get_current_wsi_id_for_classes()
        if wsi_id:
            self._remove_class_and_objects(wsi_id, class_name)

    def _on_edit_class_requested(self, class_name: str) -> None:
        wsi_id = self._get_current_wsi_id_for_classes()
        if not wsi_id:
            return

        classes = self.project_manager.get_wsi_classes(wsi_id)
        current_class = next((c for c in classes if c["name"] == class_name), None)

        if not current_class:
            QMessageBox.warning(self, "Class Not Found", f"Class '{class_name}' not found for this WSI.")
            return

        dialog = EditClassDialog(
            class_name=current_class["name"],
            color=current_class["color"],
            parent=self,
        )

        if dialog.exec() == QDialog.DialogCode.Accepted:
            new_name = dialog.get_class_name()
            new_color = dialog.get_color()

            if new_name != class_name:
                existing_classes = [c["name"] for c in classes]
                if new_name in existing_classes:
                    QMessageBox.warning(
                        self,
                        "Duplicate Class Name",
                        f"Class '{new_name}' already exists. Please choose a different name.",
                    )
                    return

            try:
                progress = QProgressDialog(
                    f"Updating class '{class_name}'...", None, 0, 3, self
                )
                progress.setWindowTitle("Updating Class")
                progress.setWindowModality(Qt.WindowModality.WindowModal)
                progress.setMinimumDuration(0)
                progress.setValue(0)
                QApplication.processEvents()

                updated_count = self.project_manager.update_class_for_wsi(
                    wsi_id, class_name, new_name, new_color
                )
                progress.setValue(1)
                progress.setLabelText("Updating class list...")
                QApplication.processEvents()

                settings = self._layer_settings.setdefault(wsi_id, {})
                class_vis = settings.setdefault("class_visibility", {})
                old_visibility = class_vis.pop(class_name, False)
                class_vis[new_name] = old_visibility

                self._update_classes_list(wsi_id)
                progress.setValue(2)
                progress.setLabelText("Updating viewer...")
                QApplication.processEvents()

                self.layer_controls_panel.show_loading_overlay("Reloading features...")
                self.reload_features.emit(wsi_id, class_name, new_name)
                progress.setValue(3)
                progress.close()

                QMessageBox.information(
                    self,
                    "Class Updated",
                    f"Updated {updated_count} feature(s) from '{class_name}' to '{new_name}'.",
                )
            except Exception as e:
                self.logger.error(f"Failed to update class: {e}", exc_info=True)
                QMessageBox.critical(self, "Error", f"Failed to update class: {str(e)}")

    def _on_class_visibility_changed(self, class_name: str, visible: bool) -> None:
        selected_ids = self.wsi_list_panel.get_selected_wsi_ids()
        if not selected_ids:
            return
        for wsi_id in selected_ids:
            settings = self._layer_settings.setdefault(wsi_id, {})
            class_vis = settings.setdefault("class_visibility", {})
            class_vis[class_name] = visible
            self.set_class_visibility.emit(wsi_id, class_name, visible)

    def _on_all_classes_visibility_changed(self, visible: bool) -> None:
        from wsi_align_and_analyse.utils.profiler_decorator import profile_section

        with profile_section("get_selected_wsi_ids"):
            selected_ids = self.wsi_list_panel.get_selected_wsi_ids()
            visible_wsi = [w for w in selected_ids if w in self._layer_settings]

        if not visible_wsi:
            return

        for wsi_id in visible_wsi:
            with profile_section(f"process_wsi_{wsi_id}"):
                settings = self._layer_settings.setdefault(wsi_id, {})
                class_vis = settings.setdefault("class_visibility", {})

                classes = self.project_manager.get_wsi_classes(wsi_id)

                classes_to_update = []
                for cls in classes:
                    class_name = cls["name"]
                    class_vis[class_name] = visible
                    classes_to_update.append(class_name)

                if classes_to_update:
                    with profile_section("emit_signal"):
                        self.set_batch_class_visibility.emit(wsi_id, classes_to_update, visible)

    def _remove_class_and_objects(self, wsi_id: int, class_name: str) -> None:
        count = self.project_manager.count_features_by_class(wsi_id, class_name)

        if count == 0:
            QMessageBox.information(self, "No Objects", f"No objects found with class '{class_name}'.")
            return

        reply = QMessageBox.question(
            self,
            "Confirm Deletion",
            f"Remove class '{class_name}' and all {count} object(s)?\n\nThis action cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if reply == QMessageBox.StandardButton.Yes:
            self._start_remove_class_worker(wsi_id, class_name, count)

    def _start_remove_class_worker(self, wsi_id: int, class_name: str, count: int) -> None:
        self.logger.info(
            "Remove class requested | wsi_id=%s class_name=%r count=%s",
            wsi_id,
            class_name,
            count,
        )
        self.layer_controls_panel.show_loading_overlay("Removing class and objects...")

        progress = ProgressReporter(text=f"Removing class '{class_name}'")
        main_win = self.window()
        if hasattr(main_win, "progress_widget"):
            main_win.progress_widget.attach(progress)  # type: ignore[attr-defined]

        worker_cls = getattr(self, "_remove_class_worker_cls", None)
        if worker_cls is None:
            from ..remove_class_worker import RemoveClassWorker as worker_cls
        self._remove_class_worker = worker_cls(
            self.project_manager,
            wsi_id,
            class_name,
            progress,
            expected_count=count,
        )
        self._remove_class_worker.finished.connect(self._on_remove_class_finished)
        self._remove_class_worker.error.connect(self._on_remove_class_error)
        self._remove_class_worker.start()

    def _on_remove_class_finished(self, wsi_id: int, class_name: str, deleted_count: int) -> None:
        settings = self._layer_settings.get(wsi_id, {})
        settings.get("class_visibility", {}).pop(class_name, None)
        self._update_classes_list(wsi_id)
        self.highlight_class.emit(None)
        QMessageBox.information(
            self, "Deletion Successful", f"Removed {deleted_count} object(s) with class '{class_name}'."
        )
        self.layer_controls_panel.show_loading_overlay("Reloading features...")
        self.reload_features.emit(wsi_id, class_name, "")
        self._remove_class_worker = None

    def _on_remove_class_error(self, error_message: str) -> None:
        self.logger.error("Failed to remove class: %s", error_message)
        main_win = self.window()
        if hasattr(main_win, "progress_widget"):
            main_win.progress_widget.reset()  # type: ignore[attr-defined]
        self.layer_controls_panel.hide_loading_overlay()
        QMessageBox.critical(self, "Error", f"Failed to remove class: {error_message}")
        self._remove_class_worker = None
