from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import func

from PyQt6.QtCore import Qt, pyqtSignal, QPoint, QThread, QTimer
from PyQt6.QtGui import QIcon, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QGridLayout,
    QListWidget,
    QListWidgetItem,
)
from PyQt6.QtGui import QColor, QBrush



from wsi_align_and_analyse.logic.two_step_align import run_two_step_alignment, calculate_dice_for_transform
from wsi_align_and_analyse.logic.project_manager import ProjectManager
from wsi_align_and_analyse.db.models import WsiFile
from wsi_align_and_analyse.db.session import SessionLocal
from wsi_align_and_analyse.db import crud
# from wsi_align_and_analyse.logging import get_logger
import logging
from wsi_align_and_analyse.wsi.metadata import WSIMetadata
from .dialogs.layer_selection_dialog import LayerSelectionDialog
import json
import msgpack  # for packed feature rows
from .dialogs.alignment_dialog import AlignmentDialog
from .dialogs.class_filter_dialog import ClassFilterDialog
from .dialogs.edit_class_dialog import EditClassDialog
from .dialogs.export_class_selection_dialog import ExportClassSelectionDialog
from .dialogs.wsi_relink_dialog import WsiRelinkDialog
from wsi_align_and_analyse.logic.class_filter_service import ClassFilterService
# --- progress import worker ---
from ..logic.progress import ProgressReporter
from .project_import_worker import ProjectImportWorker
from .remove_wsi_worker import RemoveWsiWorker
from .remove_class_worker import RemoveClassWorker

from .detail_panels.wsi_list_panel import WsiListPanel
from .detail_panels.alignment_panel import AlignmentPanel
from .detail_panels.layer_controls_panel import LayerControlsPanel
from .detail_panels.class_mixin import ClassMixin
from .detail_panels.alignment_mixin import AlignmentMixin
from .detail_panels.import_mixin import ImportMixin
from .detail_panels.export_mixin import ExportMixin
if TYPE_CHECKING:
    pass

log = logging.getLogger(__name__)

class DetailPanel(ClassMixin, AlignmentMixin, ImportMixin, ExportMixin, QWidget):
    """Panel for displaying project details and managing WSI files."""

    wsi_selection_changed = pyqtSignal(list)
    opacity_changed = pyqtSignal(int, float)  # wsi_id, opacity_value
    gamma_changed = pyqtSignal(int, float)  # wsi_id, gamma_value
    visibility_changed = pyqtSignal(str, bool)  # path, visible
    # Signals to interact with the viewer
    request_wsi_position = pyqtSignal(int)  # Ask viewer for a WSI's position
    update_wsi_position = pyqtSignal(int, float, float)  # Tell viewer to move a WSI
    toggle_wsi_lock_in_viewer = pyqtSignal(int, bool)  # Tell viewer to lock/unlock a WSI
    # Notify viewer to update a slide's affine transform
    update_wsi_transform = pyqtSignal(int, float, float, float, float, float, float)
    rotate_slide = pyqtSignal(int, float)  # wsi_id, delta_deg
    wsi_brought_to_front = pyqtSignal(int, str)  # wsi_id, name
    highlight_class = pyqtSignal(str)  # class_name (or None)
    set_class_visibility = pyqtSignal(int, str, bool)  # wsi_id, class_name, visible
    set_batch_class_visibility = pyqtSignal(int, list, bool)  # wsi_id, class_names, visible
    reload_features = pyqtSignal(int, str, str)  # wsi_id, old_class_name, new_class_name - force reload features
    selection_changed = pyqtSignal()  # Forwarded from WsiListPanel
    _GAMMA_STEP = 0.05

    def __init__(self, project_manager: ProjectManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.project_manager = project_manager
        self.logger = log
        self.current_project_id: Optional[int] = None
        self._viewer = None  # will be injected by MainWindow
        # Store per-WSI layer settings: {wsi_id: {"show_features": bool}}
        self._layer_settings: dict[int, dict[str, object]] = {}
        
        # Timer for delayed gamma save (500ms debounce)
        self._gamma_save_timer = QTimer()
        self._gamma_save_timer.setSingleShot(True)
        self._gamma_save_timer.timeout.connect(self._save_gamma_to_db)
        self._pending_gamma_saves: dict[int, float] = {}  # {wsi_id: gamma_value}
        self._remove_class_worker = None
        self._active_relink_dialogs: list[QDialog] = []

        # --- Project Info ---
        self.project_name_label = QLabel("No project selected")
        font = self.project_name_label.font()
        font.setPointSize(14)
        font.setBold(True)
        self.project_name_label.setFont(font)

        # --- Sub-panels ---
        self.wsi_list_panel = WsiListPanel(project_manager)
        self.alignment_panel = AlignmentPanel()
        self.layer_controls_panel = LayerControlsPanel()

        # Connect signals
        self._connect_signals()

        # --- Layout ---
        main_layout = QVBoxLayout()
        main_layout.addWidget(self.project_name_label)
        main_layout.addWidget(self.wsi_list_panel)
        main_layout.addWidget(self.alignment_panel)
        main_layout.addWidget(self.layer_controls_panel)
        main_layout.addStretch(1)

        self.setLayout(main_layout)
        self.clear_details()  # Set initial state

    def _connect_signals(self):
        # WsiListPanel signals
        self.wsi_list_panel.selection_changed.connect(self._on_table_selection_changed)
        self.wsi_list_panel.selection_changed.connect(self.selection_changed.emit)
        self.wsi_list_panel.wsi_visibility_changed.connect(self._on_visibility_changed)
        self.wsi_list_panel.lock_toggled.connect(self._on_lock_toggled)
        self.wsi_list_panel.save_position_requested.connect(self._on_save_position)
        self.wsi_list_panel.reset_position_requested.connect(self._on_reset_position)
        self.wsi_list_panel.remove_wsi_requested.connect(self._on_remove_wsi_requested)
        self.wsi_list_panel.restore_gamma_requested.connect(self._restore_gamma)
        self.wsi_list_panel.import_geojson_requested.connect(self._import_geojson_for_wsi)
        self.wsi_list_panel.add_wsi_requested.connect(self.add_wsi_file)
        self.wsi_list_panel.remove_tps_requested.connect(self._on_remove_tps_alignment)
        self.wsi_list_panel.relink_wsi_requested.connect(self._on_relink_wsi_requested)
        self.wsi_list_panel.move_wsi_up_requested.connect(self._on_move_wsi_up_requested)
        self.wsi_list_panel.move_wsi_down_requested.connect(self._on_move_wsi_down_requested)

        # AlignmentPanel signals
        self.alignment_panel.move_slide.connect(self._move_active_slide)
        self.alignment_panel.rotate_slide.connect(self._rotate_active_slide)
        self.alignment_panel.auto_alignment_requested.connect(self._on_auto_alignment_clicked)
        self.alignment_panel.align_manual_requested.connect(self._on_manual_align_clicked)
        self.alignment_panel.reset_manual_requested.connect(self._on_manual_reset_clicked)

        # LayerControlsPanel signals
        self.layer_controls_panel.opacity_changed.connect(self._on_opacity_changed)
        self.layer_controls_panel.gamma_changed.connect(self._on_gamma_changed)
        self.layer_controls_panel.show_features_toggled.connect(lambda v: self._update_layer_setting("show_features", v))
        self.layer_controls_panel.highlight_class_requested.connect(self._on_class_clicked)
        self.layer_controls_panel.class_clicked.connect(self._on_class_count_requested)
        self.layer_controls_panel.edit_class_requested.connect(self._on_edit_class_requested)
        self.layer_controls_panel.remove_class_requested.connect(self._on_remove_class_requested)
        self.layer_controls_panel.class_visibility_changed.connect(self._on_class_visibility_changed)
        self.layer_controls_panel.all_classes_visibility_changed.connect(self._on_all_classes_visibility_changed)


    def _on_lock_toggled(self, wsi_id: int, is_locked: bool):
        self.toggle_wsi_lock_in_viewer.emit(wsi_id, is_locked)

    def _on_remove_wsi_requested(self, wsi_ids: list[int]):
        self._remove_wsi_files(wsi_ids)

    def _on_move_wsi_up_requested(self, wsi_id: int) -> None:
        self._move_wsi_file(wsi_id, direction=-1)

    def _on_move_wsi_down_requested(self, wsi_id: int) -> None:
        self._move_wsi_file(wsi_id, direction=1)

    def _move_wsi_file(self, wsi_id: int, *, direction: int) -> None:
        if self.current_project_id is None:
            return

        if direction < 0:
            moved = self.project_manager.move_wsi_file_up(wsi_id)
        else:
            moved = self.project_manager.move_wsi_file_down(wsi_id)

        if not moved:
            return

        self.load_project_details(self.current_project_id)
        self.wsi_list_panel.set_current_wsi_id(wsi_id)

    def _on_remove_tps_alignment(self, moving_wsi_id: int, ref_wsi_id: int) -> None:
        """Delete a saved pairwise TPS warp field from DB and viewer."""
        ref_name = self.project_manager.get_wsi_display_name(ref_wsi_id) or f"WSI {ref_wsi_id}"
        reply = QMessageBox.question(
            self,
            "Remove TPS Alignment",
            f"Remove the saved TPS landmark alignment for reference '{ref_name}'?\n\n"
            "The landmark points will be kept; only the warp field record will be deleted.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        from wsi_align_and_analyse.db import models as _m
        deleted = (
            self.project_manager.db.query(_m.WsiTpsWarpField)
            .filter_by(moving_wsi_id=moving_wsi_id, ref_wsi_id=ref_wsi_id)
            .delete(synchronize_session=False)
        )
        self.project_manager.db.commit()

        main_window = self.window()
        if hasattr(main_window, "viewer"):
            main_window.viewer.remove_tps_warp_field(ref_wsi_id, moving_wsi_id)

        self.logger.info(
            "Removed TPS warp field for ref_wsi_id=%d moving_wsi_id=%d (deleted=%d)",
            ref_wsi_id,
            moving_wsi_id,
            deleted,
        )
        if self.current_project_id:
            self.load_project_details(self.current_project_id)

    def _on_opacity_changed(self, value: int) -> None:
        """Handle opacity slider changes."""
        # Use wsi_list_panel to get selected items
        selected_ids = self.wsi_list_panel.get_selected_wsi_ids()
        if not selected_ids:
            return

        opacity = value / 100.0
        for wsi_id in selected_ids:
            self.opacity_changed.emit(wsi_id, opacity)

    def _on_visibility_changed(self) -> None:
        """Handle changes from the visibility checkbox. Triggers a viewer update."""
        # Disable classes list while loading
        self.layer_controls_panel.set_classes_list_enabled(False)
        
        # Show wait cursor to indicate loading
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self._on_wsi_selection_changed()
        finally:
            # Always restore cursor, even if error occurs
            QApplication.restoreOverrideCursor()

    def _on_wsi_selection_changed(self) -> None:
        """Gather all *checked* WSI files and emit a signal to the viewer."""
        visible_wsi_data = []
        
        visible_infos = self.wsi_list_panel.get_visible_wsi_ids_and_paths()
        
        for info in visible_infos:
                if not info.get("exists", True):
                    continue
                wsi_file = info["wsi_file"]
                wsi_id = wsi_file.id
                
                # OPTIMIZATION: Don't pack features here - it blocks UI for 20+ seconds
                # Viewer doesn't need them immediately anyway, just needs to know
                # the WSI info. Features will be loaded later if needed.
                # Old bottleneck: features_packed = [f.to_msgpack() for f in wsi_file.features]
                    
                # Get per-WSI settings (default: visible)
                sett = self._layer_settings.get(wsi_id, {"show_features": True})
                
                visible_wsi_data.append(
                    {
                        "id": wsi_file.id,
                        "path": wsi_file.path,
                        "is_locked": wsi_file.is_locked,
                        "features_packed": None,  # Deferred - viewer doesn't need immediately
                        "show_features": sett["show_features"],
                        "gamma": self._quantize_gamma(sett.get("gamma", 1.0)),
                        "coords_mode": "aligned",
                        "pos_x": wsi_file.pos_x,
                        "pos_y": wsi_file.pos_y,
                        # Include transform matrix for proper alignment restoration
                        "m00": wsi_file.m00,
                        "m01": wsi_file.m01,
                        "m02": wsi_file.m02,
                        "m10": wsi_file.m10,
                        "m11": wsi_file.m11,
                        "m12": wsi_file.m12,
                        "m11": wsi_file.m11,
                        "m12": wsi_file.m12,
                        "class_visibility": sett.get("class_visibility", {}),
                        "transfer_source_wsi_ids": self.project_manager.get_transfer_source_wsi_ids(wsi_id),
                        "has_transferred_features": self.project_manager.has_transferred_features_for_wsi(wsi_id),
                    }
                )
        self.wsi_selection_changed.emit(visible_wsi_data)

        # Update classes list based on checked (visible) WSIs
        wsi_id_for_classes = self._get_current_wsi_id_for_classes()
        self._update_classes_list(wsi_id_for_classes)
        
        # Hide label when no files are visible
        if not visible_wsi_data and self._viewer:
            self._viewer.hide_slide_label()

    def on_slide_loaded_in_viewer(self, wsi_id: int, filename: str) -> None:
        """Handle when a slide finishes loading in the viewer.
        
        Show label if this slide is currently selected (row clicked) AND checkbox is enabled.
        """
        # Check if this slide is selected (row is highlighted)
        selected_ids = self.wsi_list_panel.get_selected_wsi_ids()
        if wsi_id not in selected_ids:
            return  # Not selected, don't show label
            
        # Check if checkbox is enabled (file is visible)
        visible_wsi_ids = {
            info["id"]
            for info in self.wsi_list_panel.get_visible_wsi_ids_and_paths()
            if info.get("exists", True)
        }
        if wsi_id not in visible_wsi_ids:
            return  # Checkbox disabled, don't show label
            
        # Both conditions met - show label
        self.wsi_brought_to_front.emit(wsi_id, filename)

    def on_all_slides_loaded(self) -> None:
        """Handle when all slides have finished loading in the viewer.
        
        Re-enables the classes list so user can interact with it.
        """
        self.layer_controls_panel.hide_loading_overlay()
    
    def on_features_loading_started(self, wsi_id: int) -> None:
        """Handle when feature loading starts for a WSI.
        
        Shows loading overlay over classes list.
        """
        self.layer_controls_panel.show_loading_overlay("Loading features...")
    
    def can_export(self) -> bool:
        """Check if export is possible (exactly one WSI selected)."""
        selected_ids = self.wsi_list_panel.get_selected_wsi_ids()
        return len(selected_ids) == 1

    def add_wsi_file(self) -> None:
        """Open a dialog to add a new WSI file to the current project."""
        if self.current_project_id is not None:
            file_paths, _ = QFileDialog.getOpenFileNames(self, "Select WSI Files")
            if file_paths:
                self.project_manager.add_wsi_files_to_project(self.current_project_id, file_paths)
                self.load_project_details(self.current_project_id)
        else:
            QMessageBox.warning(self, "No Project", "Please select or create a project first.")

    def _on_relink_wsi_requested(self, wsi_ids: list[int]) -> None:
        """Open a bulk relink dialog for the requested WSI files."""
        target_wsi_files: list[WsiFile] = []
        for wsi_id in wsi_ids:
            wsi_file = self.project_manager.get_wsi_file_by_id(wsi_id)
            if wsi_file is None:
                continue
            target_wsi_files.append(wsi_file)

        if not target_wsi_files:
            QMessageBox.information(self, "No WSI files", "No WSI files are available for relinking.")
            return

        dialog = WsiRelinkDialog(self.project_manager, target_wsi_files, self)
        if hasattr(dialog, "finished") and hasattr(dialog, "open"):
            self._active_relink_dialogs.append(dialog)
            dialog.finished.connect(
                lambda result, dlg=dialog: self._finish_relink_dialog(dlg, result)
            )
            dialog.open()
            return

        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        self._apply_relink_mapping(dialog.selected_mapping())

    def _finish_relink_dialog(self, dialog: QDialog, result: int) -> None:
        try:
            if result == int(QDialog.DialogCode.Accepted):
                mapping_getter = getattr(dialog, "selected_mapping", None)
                mapping = mapping_getter() if callable(mapping_getter) else {}
                self._apply_relink_mapping(mapping)
        finally:
            if dialog in self._active_relink_dialogs:
                self._active_relink_dialogs.remove(dialog)
            dialog.deleteLater()

    def _apply_relink_mapping(self, path_mapping: dict[int, str]) -> None:
        updated_count, errors = self.project_manager.bulk_relink_wsi_files(path_mapping)
        if errors:
            QMessageBox.warning(self, "Relink failed", "\n".join(errors))
            return

        if self.current_project_id:
            self.load_project_details(self.current_project_id)

        QMessageBox.information(
            self,
            "Relink completed",
            f"Updated {updated_count} WSI file path{'s' if updated_count != 1 else ''}.",
        )

    def remove_wsi_file(self, wsi_id: int) -> None:
        """Remove the selected WSI file."""
        self.project_manager.remove_wsi_file(wsi_id)
        if self.current_project_id:
            self.load_project_details(self.current_project_id)

    def save_wsi_position(self, wsi_id: int, pos_x: float, pos_y: float) -> None:
        """Save the position of a WSI file, called from viewer signal."""
        self.project_manager.save_wsi_position(wsi_id, pos_x, pos_y)
        # Update the table if you want to show coordinates
        # self.load_project_details(self.current_project_id)

    def load_project_details(self, project_id: int) -> None:
        """Load and display details for the given project ID."""
        preserve_ui_state = project_id == self.current_project_id
        checked_ids = []
        selected_ids = []
        if preserve_ui_state:
            checked_ids = [info["id"] for info in self.wsi_list_panel.get_visible_wsi_ids_and_paths()]
            selected_ids = self.wsi_list_panel.get_selected_wsi_ids()

        self.current_project_id = project_id
        project = self.project_manager.get_project_by_id(project_id)
        if project:
            self.project_name_label.setText(project.name)
            wsi_files = self.project_manager.get_wsi_files_by_project(project_id)
            
            # Load gamma values from DB into layer settings
            for wsi_file in wsi_files:
                if wsi_file.id not in self._layer_settings:
                    self._layer_settings[wsi_file.id] = {}
                self._layer_settings[wsi_file.id].setdefault("show_features", True)
                self._layer_settings[wsi_file.id]["gamma"] = self._quantize_gamma(wsi_file.gamma)
            
            # Collect moving_wsi_ids that have a saved TPS warp field.
            # current_project_id comes from the global registry, but TPS rows live in the local project DB.
            from wsi_align_and_analyse.db import models as _m
            local_project_id = self.project_manager.get_local_project_id()
            tps_aligned_ids: dict[int, int] = {}
            if local_project_id is not None:
                tps_aligned_ids = {
                    moving_id: int(ref_count)
                    for moving_id, ref_count in self.project_manager.db.query(
                        _m.WsiTpsWarpField.moving_wsi_id,
                        func.count(_m.WsiTpsWarpField.ref_wsi_id),
                    ).join(
                        _m.WsiFile, _m.WsiTpsWarpField.moving_wsi_id == _m.WsiFile.id
                    ).filter(_m.WsiFile.project_id == local_project_id).group_by(
                        _m.WsiTpsWarpField.moving_wsi_id
                    ).all()
                }
            self.wsi_list_panel.update_file_list(
                wsi_files,
                tps_aligned_ids=tps_aligned_ids,
                checked_ids=checked_ids,
                selected_ids=selected_ids,
            )
            
            self._update_layer_controls_state()
            # Ensure viewer is updated with initial (empty) selection
            self._on_wsi_selection_changed()
            # Restore any saved TPS warp fields from DB into viewer
            if hasattr(self, "restore_tps_warp_fields"):
                self.restore_tps_warp_fields()
        else:
            self.clear_details()

    def on_transfer_clicked(self) -> None:
        """Open the layer transfer dialog."""
        print("[DetailPanel] on_transfer_clicked triggered")

        # Collect all WSI IDs present in the table
        if self.current_project_id:
             wsi_files = self.project_manager.get_wsi_files_by_project(self.current_project_id)
             wsi_ids = [w.id for w in wsi_files]
        else:
            wsi_ids = []
            
        print(f"[DetailPanel] Discovered WSI IDs: {wsi_ids}")

        if len(wsi_ids) < 2:
            QMessageBox.warning(self, "Not enough slides", "At least two WSI files are required for layer transfer.")
            return

        # Show dialog where the user will pick donor, target and layers
        dialog = LayerSelectionDialog(self.project_manager, wsi_ids, parent=self)
        print("[DetailPanel] LayerSelectionDialog instantiated, executing…")
        if dialog.exec() == QDialog.DialogCode.Accepted:
            _donor_id, target_id, *_ = dialog.transfer_params()
            print("[DetailPanel] Transfer dialog accepted – reloading project details")
            if self.current_project_id:
                self.load_project_details(self.current_project_id)
                if target_id is not None and hasattr(self.wsi_list_panel, "set_current_wsi_id"):
                    self.wsi_list_panel.set_current_wsi_id(int(target_id))
        else:
            print("[DetailPanel] Transfer dialog canceled")
        print("[DetailPanel] LayerSelectionDialog closed with code", dialog.result())

    def update_metadata(self, wsi_id: int, metadata: WSIMetadata) -> None:
        """Slot: called by viewer when metadata for *wsi_id* becomes available."""
        pass

    def clear_details(self) -> None:
        """Clear all project-related UI elements and notify viewer to reset."""
        # Reset label texts
        self.project_name_label.setText("No project selected")

        # Clear WSI table
        self.wsi_list_panel.update_file_list([])

        # Disable layer controls panel
        self.layer_controls_panel.set_enabled(False)

        # Reset internal state
        self.current_project_id = None

        # Inform connected widgets (e.g. SlideViewer) that there are no slides
        self.wsi_selection_changed.emit([])

    def _remove_wsi_files(self, wsi_ids: list[int]) -> None:
        """Removes all currently selected slides after user confirmation."""
        if not wsi_ids:
            return  # nothing to do

        # Ask for confirmation once for all selected slides
        msg = f"Remove {len(wsi_ids)} WSI file{'s' if len(wsi_ids) > 1 else ''}? This cannot be undone."
        reply = QMessageBox.question(
            self,
            "Confirm Removal",
            msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if reply != QMessageBox.StandardButton.Yes:
            return

        # --- Asynchronous bulk removal ---------------------------------
        progress = ProgressReporter(text="Removing WSI files …")
        main_win = self.window()
        if hasattr(main_win, "progress_widget"):
            main_win.progress_widget.attach(progress)  # type: ignore[attr-defined]

        self._remove_worker = RemoveWsiWorker(self.project_manager, wsi_ids, progress)
        self._remove_worker.finished.connect(self._on_bulk_remove_done)
        self._remove_worker.start()

    def _on_bulk_remove_done(self, deleted_count: int) -> None:
        """Slot invoked when background removal thread finishes."""

        if self.current_project_id:
            self.load_project_details(self.current_project_id)

        QMessageBox.information(
            self,
            "Removal Completed",
            f"Successfully removed {deleted_count} WSI file{'s' if deleted_count != 1 else ''}.",
        )

        # Clean up worker reference to allow GC
        self._remove_worker = None  # type: ignore[attr-defined]

    def _on_table_selection_changed(self):
        """Update controls to reflect first selected WSI's settings."""
        selected_ids = self.wsi_list_panel.get_selected_wsi_ids()
        
        # Update layer controls enabled state
        self.layer_controls_panel.set_enabled(bool(selected_ids))
        
        if not selected_ids:
            self._update_classes_list(None)
            return

        current_wsi_id = None
        if hasattr(self.wsi_list_panel, "get_current_wsi_id"):
            current_wsi_id = self.wsi_list_panel.get_current_wsi_id()
        wsi_id = current_wsi_id if current_wsi_id in selected_ids else selected_ids[0]
        sett = self._layer_settings.get(wsi_id, {"show_features": True, "gamma": 1.0})
        
        # Update UI
        self.layer_controls_panel.set_show_features(sett["show_features"])
        self.layer_controls_panel.set_opacity(int(sett.get("opacity", 1.0) * 100))
        
        gamma_value = sett.get("gamma", 1.0)
        self.layer_controls_panel.set_gamma(int(gamma_value * 100))

        # Emit signal to bring the selected slide to front ONLY if it's actually loaded in viewer
        # (i.e., its checkbox is enabled/visible)
        visible_wsi_ids = {
            info["id"]
            for info in self.wsi_list_panel.get_visible_wsi_ids_and_paths()
            if info.get("exists", True)
        }
        
        if wsi_id in visible_wsi_ids:
            # File is loaded in viewer, update the label
            wsi_file = self.project_manager.get_wsi_file_by_id(wsi_id)
            if wsi_file:
                self.wsi_brought_to_front.emit(wsi_id, os.path.basename(wsi_file.path))

        # Keep classes list in sync with clicked/current visible row.
        self._update_classes_list(self._get_current_wsi_id_for_classes())

    def _update_layer_controls_state(self) -> None:
        """Update the state of the layer controls based on the current selection."""
        # This is now handled in _on_table_selection_changed mostly, but we can keep it for explicit calls
        selected_ids = self.wsi_list_panel.get_selected_wsi_ids()
        self.layer_controls_panel.set_enabled(bool(selected_ids))

    def _update_layer_setting(self, key: str, value: object) -> None:
        """Update per-WSI layer setting for currently selected slides and refresh viewer."""
        selected_ids = self.wsi_list_panel.get_selected_wsi_ids()
        if not selected_ids:
            return

        for wsi_id in selected_ids:
            settings = self._layer_settings.setdefault(wsi_id, {"show_features": True})
            settings[key] = value

        # Re-emit selection change so that the viewer updates immediately
        self._on_wsi_selection_changed()

    def _get_active_wsi_id(self) -> int | None:
        """Return the last checked WSI id (active slide) or None."""
        # This was used for movement/rotation.
        # Original logic: last checked, or fallback to selected.
        
        # Try checked first
        visible_infos = self.wsi_list_panel.get_visible_wsi_ids_and_paths()
        if visible_infos:
            existing_visible_infos = [info for info in visible_infos if info.get("exists", True)]
            if existing_visible_infos:
                return existing_visible_infos[-1]["id"]
        
        # Fallback to selected
        selected_ids = self.wsi_list_panel.get_selected_wsi_ids()
        if selected_ids:
            for wsi_id in selected_ids:
                wsi_file = self.project_manager.get_wsi_file_by_id(wsi_id)
                if wsi_file is not None and Path(wsi_file.path).is_file():
                    return wsi_id
             
        return None

    def _rotate_active_slide(self, delta_deg: float):
        """Rotate active slide by delta_deg degrees and request viewer update."""
        wsi_id = self._get_active_wsi_id()
        if wsi_id is None:
            return
        # Emit signal to viewer to rotate; viewer will compute new transform and emit back updated params
        self.rotate_slide.emit(wsi_id, delta_deg)

    def _move_active_slide(self, dx: float, dy: float):
        """Move active slide by (dx, dy) pixels in viewer coordinates."""
        wsi_id = self._get_active_wsi_id()
        if wsi_id is None or self._viewer is None:
            return

        slide_item = self._viewer._slides.get(wsi_id)  # type: ignore[attr-defined]
        if slide_item is None:
            return

        current_pos = slide_item.pos()
        new_x = current_pos.x() + dx
        new_y = current_pos.y() + dy

        # Emit absolute new position to viewer
        self.update_wsi_position.emit(wsi_id, new_x, new_y)

        # Fallback: call viewer directly in case signal-slot connection missing
        if self._viewer is not None:
            self._viewer.set_slide_position(wsi_id, new_x, new_y)

    def set_viewer(self, viewer):
        """Inject `SlideViewer` reference for direct state queries."""
        self._viewer = viewer

    def _on_save_position(self, wsi_id: int):
        """Persist current affine transform + position to DB."""
        if self._viewer is None:
            self.logger.warning("Viewer reference not set – cannot save position.")
            return
        t = self._viewer.get_slide_transform(wsi_id)
        if t is None:
            self.logger.warning("No transform for WSI %s", wsi_id)
            return
        m00, m01, m02, m10, m11, m12 = t
        turn_deg = self._viewer.get_turn_degree(wsi_id) or 0.0
        # Also fetch current position
        pos = self._viewer._slides[wsi_id].pos() if wsi_id in self._viewer._slides else None  # type: ignore
        pos_x = pos.x() if pos else 0.0
        pos_y = pos.y() if pos else 0.0
        crud.update_wsi_transform(
            self.project_manager.db,
            wsi_id,
            pos_x=pos_x,
            pos_y=pos_y,
            turn_degree=turn_deg,
            m00=m00,
            m01=m01,
            m02=m02,
            m10=m10,
            m11=m11,
            m12=m12,
        )
        QMessageBox.information(self, "Saved", "Position and transform saved to database.")

    def _on_reset_position(self, wsi_id: int):
        # Check if slide is locked
        wsi_file = (
            self.project_manager.db.query(WsiFile).filter_by(id=wsi_id).first()
            if self.project_manager else None
        )
        if wsi_file and wsi_file.is_locked:
            QMessageBox.warning(
                self,
                "Slide locked",
                "The slide is locked, please unlock slide, and after you can reset position.",
            )
            return

        if self._viewer:
            self._viewer.set_slide_transform(wsi_id, 1, 0, 0, 0, 1, 0)
            self._viewer.set_slide_position(wsi_id, 0, 0)
            self._viewer._turn_degrees[wsi_id] = 0.0  # type: ignore
        # Reset in DB (pos, matrix, rotation)
        crud.update_wsi_transform(
            self.project_manager.db,
            wsi_id,
            pos_x=0.0,
            pos_y=0.0,
            turn_degree=0.0,
            m00=1.0,
            m01=0.0,
            m02=0.0,
            m10=0.0,
            m11=1.0,
            m12=0.0,
        )
        # refresh table/UI
        if self.current_project_id:
            self.load_project_details(self.current_project_id)

    def _on_gamma_changed(self, value: int) -> None:
        """Handle gamma slider changes."""
        selected_ids = self.wsi_list_panel.get_selected_wsi_ids()
        if not selected_ids:
            return

        gamma = self._quantize_gamma(value / 100.0)  # 100 -> 1.0
        
        # Emit to viewer immediately for visual feedback
        for wsi_id in selected_ids:
            self.gamma_changed.emit(wsi_id, gamma)
            settings = self._layer_settings.setdefault(wsi_id, {"show_features": True})
            settings["gamma"] = gamma
            # Store for delayed save
            self._pending_gamma_saves[wsi_id] = gamma
        
        # Restart timer for delayed save (500ms debounce)
        self._gamma_save_timer.start(500)

    @classmethod
    def _quantize_gamma(cls, gamma: float) -> float:
        """Snap gamma to configured step to reduce redraw churn."""
        snapped = round(round(gamma / cls._GAMMA_STEP) * cls._GAMMA_STEP, 2)
        return max(0.1, min(3.0, snapped))

    def _save_gamma_to_db(self) -> None:
        """Save pending gamma values to database (called by timer)."""
        if not self._pending_gamma_saves:
            return
        
        for wsi_id, gamma in self._pending_gamma_saves.items():
            crud.update_wsi_gamma(self.project_manager.db, wsi_id, gamma)
            # Update layer settings
            if wsi_id in self._layer_settings:
                self._layer_settings[wsi_id]["gamma"] = gamma
        
        self.logger.debug(f"Saved gamma values for {len(self._pending_gamma_saves)} WSI files")
        self._pending_gamma_saves.clear()
    
    def _restore_gamma(self, wsi_id: int) -> None:
        """Restore gamma to default value (1.0) for the specified WSI."""
        # Update in database
        crud.update_wsi_gamma(self.project_manager.db, wsi_id, 1.0)
        
        # Update layer settings
        if wsi_id in self._layer_settings:
            self._layer_settings[wsi_id]["gamma"] = 1.0
        
        # Update UI if this WSI is selected
        selected_ids = self.wsi_list_panel.get_selected_wsi_ids()
        if wsi_id in selected_ids:
            self.layer_controls_panel.set_gamma(100)
            # Emit to viewer
            self.gamma_changed.emit(wsi_id, 1.0)
        
        self.logger.info(f"Restored gamma to 1.0 for WSI {wsi_id}")







