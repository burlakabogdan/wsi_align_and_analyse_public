from __future__ import annotations
from typing import TYPE_CHECKING, Optional, List, Iterable
import os
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal, QPoint, QSignalBlocker
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTableWidget, QTableWidgetItem,
    QPushButton, QCheckBox, QAbstractItemView, QMenu, QApplication, QMessageBox,
    QInputDialog
)
from PyQt6.QtGui import QColor, QIcon



if TYPE_CHECKING:
    from wsi_align_and_analyse.logic.project_manager import ProjectManager
    from wsi_align_and_analyse.db.models import WsiFile

class WsiListPanel(QWidget):
    """Panel for displaying and managing the list of WSI files."""
    
    selection_changed = pyqtSignal()
    wsi_visibility_changed = pyqtSignal()  # When checkboxes change
    
    # Actions requested by context menu or buttons
    lock_toggled = pyqtSignal(int, bool)  # wsi_id, new_state
    save_position_requested = pyqtSignal(int)
    reset_position_requested = pyqtSignal(int)
    remove_wsi_requested = pyqtSignal(list)  # list of wsi_ids
    restore_gamma_requested = pyqtSignal(int)
    import_geojson_requested = pyqtSignal(int)
    add_wsi_requested = pyqtSignal()
    remove_tps_requested = pyqtSignal(int, int)  # moving_wsi_id, ref_wsi_id
    relink_wsi_requested = pyqtSignal(list)  # list of wsi_ids
    move_wsi_up_requested = pyqtSignal(int)
    move_wsi_down_requested = pyqtSignal(int)

    def __init__(self, project_manager: ProjectManager, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.project_manager = project_manager
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # --- WSI File List ---
        self.wsi_table = QTableWidget()
        self.wsi_table.setColumnCount(2)
        self.wsi_table.setHorizontalHeaderLabels(["", "WSI File"])
        self.wsi_table.horizontalHeader().setStretchLastSection(True)
        self.wsi_table.verticalHeader().setVisible(False)
        self.wsi_table.setColumnWidth(0, 20)  # For checkbox
        self.wsi_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.wsi_table.customContextMenuRequested.connect(self.show_wsi_context_menu)
        self.wsi_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.wsi_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.wsi_table.itemSelectionChanged.connect(self.selection_changed.emit)
        self.wsi_table.currentCellChanged.connect(lambda *_: self.selection_changed.emit())
        
        layout.addWidget(self.wsi_table)

        # --- Buttons ---
        buttons_layout = QHBoxLayout()
        self.add_wsi_button = QPushButton("Add WSI")
        self.remove_wsi_button = QPushButton("Remove WSI")
        self.move_up_button = QPushButton("Move Up")
        self.move_down_button = QPushButton("Move Down")
        
        self.add_wsi_button.clicked.connect(self.add_wsi_requested.emit)
        self.remove_wsi_button.clicked.connect(self._on_remove_wsi_clicked)
        self.move_up_button.clicked.connect(self._on_move_up_clicked)
        self.move_down_button.clicked.connect(self._on_move_down_clicked)
        
        buttons_layout.addWidget(self.add_wsi_button)
        buttons_layout.addWidget(self.remove_wsi_button)
        buttons_layout.addWidget(self.move_up_button)
        buttons_layout.addWidget(self.move_down_button)
        
        layout.addLayout(buttons_layout)

    def update_file_list(
        self,
        wsi_files: List[WsiFile],
        tps_aligned_ids: dict[int, int] | None = None,
        *,
        checked_ids: Iterable[int] | None = None,
        selected_ids: Iterable[int] | None = None,
    ):
        """Populate the table with WSI files.

        Parameters
        ----------
        wsi_files:
            List of WSI ORM objects to display.
        tps_aligned_ids:
            Optional mapping ``moving_wsi_id -> reference_count`` for slides that
            have saved TPS pair rows.
        checked_ids:
            Optional iterable of WSI ids whose visibility checkbox should stay checked.
        selected_ids:
            Optional iterable of WSI ids whose rows should stay selected.
        """
        if tps_aligned_ids is None:
            tps_aligned_ids = {}
        checked_ids = set(checked_ids or [])
        selected_ids = set(selected_ids or [])
        self.wsi_table.setRowCount(0)
        for i, wsi_file in enumerate(wsi_files):
            self.wsi_table.insertRow(i)

            # Visibility Checkbox (Column 0)
            checkbox = QCheckBox()
            checkbox.setChecked(wsi_file.id in checked_ids)
            checkbox.stateChanged.connect(lambda state: self.wsi_visibility_changed.emit())

            cell_widget = QWidget()
            layout = QHBoxLayout(cell_widget)
            layout.addWidget(checkbox)
            layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.setContentsMargins(0, 0, 0, 0)
            cell_widget.setLayout(layout)
            self.wsi_table.setCellWidget(i, 0, cell_widget)

            # Filename Item (Column 1)
            file_exists = self._wsi_path_exists(wsi_file.path)
            item = QTableWidgetItem(os.path.basename(wsi_file.path))
            item.setData(Qt.ItemDataRole.UserRole, wsi_file.id)
            item.setData(Qt.ItemDataRole.UserRole + 1, file_exists)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            ref_count = int(tps_aligned_ids.get(wsi_file.id, 0))
            tooltip_parts: list[str] = [wsi_file.path]
            imported_meta = getattr(wsi_file, "imported_metadata", None)
            if imported_meta is not None:
                if imported_meta.pixel_size_x and imported_meta.pixel_size_y:
                    tooltip_parts.append(
                        "Imported pixel size: "
                        f"{float(imported_meta.pixel_size_x):.4f} x "
                        f"{float(imported_meta.pixel_size_y):.4f} um/px"
                    )
                if imported_meta.objective_magnification:
                    tooltip_parts.append(
                        "Imported magnification: "
                        f"{float(imported_meta.objective_magnification):.0f}x"
                    )
                if imported_meta.source_type:
                    tooltip_parts.append(f"Metadata source: {imported_meta.source_type}")
            if ref_count > 0:
                tooltip_parts.append(
                    f"TPS landmark alignment saved for {ref_count} reference slide(s)"
                )
                item.setForeground(QColor(0, 140, 0))
            if not file_exists:
                item.setText(f"{item.text()} [missing]")
                item.setForeground(QColor(180, 60, 60))
                tooltip_parts.append("WSI file is missing from the filesystem")
            item.setToolTip("\n".join(tooltip_parts))
            self.wsi_table.setItem(i, 1, item)
            if wsi_file.id in selected_ids:
                item.setSelected(True)
            self._update_lock_icon(i, wsi_file.is_locked)

        self.wsi_table.resizeColumnsToContents()

    def _update_lock_icon(self, row: int, is_locked: bool) -> None:
        """Update the lock icon for a given row."""
        item = self.wsi_table.item(row, 1)
        if item:
            if is_locked:
                lock_icon = QApplication.style().standardIcon(QApplication.style().StandardPixmap.SP_MessageBoxWarning)
                item.setIcon(lock_icon)
            else:
                item.setIcon(QIcon())

    def show_wsi_context_menu(self, pos: QPoint) -> None:
        """Show a context menu on right-click."""
        item = self.wsi_table.itemAt(pos)
        if not item:
            return

        wsi_id = self.wsi_table.item(item.row(), 1).data(Qt.ItemDataRole.UserRole)
        wsi_file = self.project_manager.get_wsi_file_by_id(wsi_id)
        if not wsi_file:
            return

        # Check if this WSI has a saved TPS warp field
        from wsi_align_and_analyse.db import models as _m
        pairs = self.project_manager.list_tps_pairs_for_moving(wsi_id)
        has_tps = bool(pairs)

        menu = QMenu()
        lock_action = menu.addAction("Lock" if not wsi_file.is_locked else "Unlock")
        save_pos_action = menu.addAction("Save Position")
        reset_pos_action = menu.addAction("Reset Position")
        move_up_action = menu.addAction("Move Up")
        move_down_action = menu.addAction("Move Down")
        remove_action = menu.addAction("Remove WSI")
        restore_gamma_action = menu.addAction("Restore Gamma")
        import_geojson_action = menu.addAction("Import GeoJSON...")
        remove_tps_action = None
        relink_action = menu.addAction("Change WSI File Location...")
        relink_missing_action = None
        missing_wsi_ids = self.get_missing_wsi_ids()
        row_missing = not self._wsi_path_exists(wsi_file.path)
        if missing_wsi_ids:
            menu.addSeparator()
            if row_missing:
                relink_missing_action = menu.addAction("Relink Missing WSI Files...")
            else:
                relink_missing_action = menu.addAction("Manage Missing WSI Files...")
        if has_tps:
            menu.addSeparator()
            remove_tps_action = menu.addAction("Remove TPS Alignment")

        action = menu.exec(self.wsi_table.mapToGlobal(pos))

        if action == lock_action:
            new_lock_state = not wsi_file.is_locked
            # We emit signal, let parent handle DB update if needed, or do it here?
            # Original code did: self.project_manager.toggle_wsi_lock(wsi_id, new_lock_state)
            # It's better if this panel handles simple DB updates or delegates?
            # Let's delegate to keep this view-only mostly, but it has project_manager...
            # Actually, if we have project_manager, we can do it here.
            self.project_manager.toggle_wsi_lock(wsi_id, new_lock_state)
            self._update_lock_icon(item.row(), new_lock_state)
            self.lock_toggled.emit(wsi_id, new_lock_state)

        elif action == save_pos_action:
            self.save_position_requested.emit(wsi_id)

        elif action == reset_pos_action:
            self.reset_position_requested.emit(wsi_id)

        elif action == move_up_action:
            self.move_wsi_up_requested.emit(wsi_id)

        elif action == move_down_action:
            self.move_wsi_down_requested.emit(wsi_id)

        elif action == remove_action:
            self.remove_wsi_requested.emit([wsi_id])
        
        elif action == restore_gamma_action:
            self.restore_gamma_requested.emit(wsi_id)

        elif action == import_geojson_action:
            self.import_geojson_requested.emit(wsi_id)

        elif action == relink_action:
            selected_ids = self.get_selected_wsi_ids()
            target_ids = selected_ids if wsi_id in selected_ids else [wsi_id]
            self.relink_wsi_requested.emit(target_ids)

        elif relink_missing_action and action == relink_missing_action:
            self.relink_wsi_requested.emit(missing_wsi_ids)

        elif remove_tps_action and action == remove_tps_action:
            if len(pairs) == 1:
                self.remove_tps_requested.emit(wsi_id, pairs[0][0])
                return
            labels = [f"{name} (id={ref_id})" for ref_id, name in pairs]
            chosen, ok = QInputDialog.getItem(
                self,
                "Remove TPS Alignment",
                "Reference slide:",
                labels,
                0,
                False,
            )
            if not ok or not chosen:
                return
            chosen_idx = labels.index(chosen)
            self.remove_tps_requested.emit(wsi_id, pairs[chosen_idx][0])

    def _on_remove_wsi_clicked(self):
        selected_items = self.wsi_table.selectedItems()
        if not selected_items:
            QMessageBox.information(self, "No Selection", "Please select one or more slides to remove.")
            return

        rows = {item.row() for item in selected_items}
        wsi_ids: list[int] = []
        for row in rows:
            item = self.wsi_table.item(row, 1)
            if item:
                wsi_id = item.data(Qt.ItemDataRole.UserRole)
                if wsi_id is not None:
                    wsi_ids.append(wsi_id)
        
        if wsi_ids:
            self.remove_wsi_requested.emit(wsi_ids)

    def _on_move_up_clicked(self) -> None:
        wsi_id = self._get_action_target_wsi_id()
        if wsi_id is None:
            QMessageBox.information(self, "No Selection", "Please select a WSI file to move.")
            return
        self.move_wsi_up_requested.emit(wsi_id)

    def _on_move_down_clicked(self) -> None:
        wsi_id = self._get_action_target_wsi_id()
        if wsi_id is None:
            QMessageBox.information(self, "No Selection", "Please select a WSI file to move.")
            return
        self.move_wsi_down_requested.emit(wsi_id)

    def _get_action_target_wsi_id(self) -> int | None:
        current_id = self.get_current_wsi_id()
        if current_id is not None:
            return current_id
        selected_ids = self.get_selected_wsi_ids()
        if not selected_ids:
            return None
        return int(selected_ids[0])

    def get_selected_wsi_ids(self) -> List[int]:
        selected_items = self.wsi_table.selectedItems()
        rows = {item.row() for item in selected_items}
        wsi_ids = []
        for row in sorted(rows):
            item = self.wsi_table.item(row, 1)
            if item:
                wsi_id = item.data(Qt.ItemDataRole.UserRole)
                if wsi_id:
                    wsi_ids.append(wsi_id)
        return wsi_ids

    def get_current_wsi_id(self) -> int | None:
        """Return WSI id from the table current row, if any."""
        row = self.wsi_table.currentRow()
        if row < 0:
            return None
        item = self.wsi_table.item(row, 1)
        if item is None:
            return None
        wsi_id = item.data(Qt.ItemDataRole.UserRole)
        if not wsi_id:
            return None
        return int(wsi_id)

    def set_current_wsi_id(self, wsi_id: int) -> bool:
        """Set current table row by WSI id, keeping existing multi-selection."""
        for row in range(self.wsi_table.rowCount()):
            item = self.wsi_table.item(row, 1)
            if item is None:
                continue
            row_wsi_id = item.data(Qt.ItemDataRole.UserRole)
            if row_wsi_id is None:
                continue
            if int(row_wsi_id) != int(wsi_id):
                continue
            self.wsi_table.setCurrentCell(row, 1)
            self.selection_changed.emit()
            return True
        return False

    def apply_ui_state(
        self,
        *,
        checked_ids: Iterable[int] | None = None,
        selected_ids: Iterable[int] | None = None,
    ) -> None:
        """Apply checkbox and row-selection state by WSI id."""
        checked_lookup = set(checked_ids or [])
        selected_lookup = set(selected_ids or [])

        self.wsi_table.blockSignals(True)
        try:
            self.wsi_table.clearSelection()
            for row in range(self.wsi_table.rowCount()):
                item = self.wsi_table.item(row, 1)
                if item is None:
                    continue
                wsi_id = item.data(Qt.ItemDataRole.UserRole)
                if not wsi_id:
                    continue

                cell_widget = self.wsi_table.cellWidget(row, 0)
                checkbox = cell_widget.findChild(QCheckBox) if cell_widget is not None else None
                if checkbox is not None:
                    blocker = QSignalBlocker(checkbox)
                    checkbox.setChecked(wsi_id in checked_lookup)
                    del blocker

                item.setSelected(wsi_id in selected_lookup)
        finally:
            self.wsi_table.blockSignals(False)

        self.selection_changed.emit()
        self.wsi_visibility_changed.emit()

    def get_visible_wsi_ids_and_paths(self) -> List[dict]:
        """Return list of dicts with info about checked WSIs."""
        visible_wsi_data = []
        for row in range(self.wsi_table.rowCount()):
            cell_widget = self.wsi_table.cellWidget(row, 0)
            if cell_widget is None:
                continue
            checkbox = cell_widget.findChild(QCheckBox)
            if checkbox and checkbox.isChecked():
                item = self.wsi_table.item(row, 1)
                if item:
                    wsi_id = item.data(Qt.ItemDataRole.UserRole)
                    if wsi_id:
                        wsi_file = self.project_manager.get_wsi_file_by_id(wsi_id)
                        if wsi_file:
                            path_exists = self._wsi_path_exists(wsi_file.path)
                            visible_wsi_data.append({
                                "id": wsi_file.id,
                                "path": wsi_file.path,
                                "exists": path_exists,
                                "is_locked": wsi_file.is_locked,
                                "pos_x": wsi_file.pos_x,
                                "pos_y": wsi_file.pos_y,
                                "wsi_file": wsi_file # Pass object for convenience
                            })
        return visible_wsi_data

    def get_missing_wsi_ids(self) -> List[int]:
        """Return all WSI ids whose stored paths are missing."""
        missing_ids: list[int] = []
        for row in range(self.wsi_table.rowCount()):
            item = self.wsi_table.item(row, 1)
            if item is None:
                continue
            wsi_id = item.data(Qt.ItemDataRole.UserRole)
            exists = item.data(Qt.ItemDataRole.UserRole + 1)
            if wsi_id and exists is False:
                missing_ids.append(int(wsi_id))
        return missing_ids

    @staticmethod
    def _wsi_path_exists(path: str) -> bool:
        try:
            return Path(path).is_file()
        except OSError:
            return False




