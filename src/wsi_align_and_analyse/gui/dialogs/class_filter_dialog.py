from __future__ import annotations

from typing import List, Sequence, Set, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QLineEdit,
    QLabel,
    QComboBox,
    QMessageBox,
    QDialogButtonBox,
    QWidget,
)

import logging

log = logging.getLogger(__name__)

# NOTE: GUI layer must not import business modules directly; we receive a service instance.


class ClassFilterDialog(QDialog):
    """Dialog allowing user to pick QuPath classes to import and save/load presets.

    Parameters
    ----------
    cf_service : ClassFilterService
        An instance bound to current DB session.
    parent : QWidget | None
        Parent widget.
    """

    def __init__(self, cf_service, parent: Optional[QWidget] = None):  # type: ignore[valid-type]
        super().__init__(parent)
        self.setWindowTitle("Select classes to import")
        self.resize(350, 450)

        self._svc = cf_service  # runtime type: logic.class_filter_service.ClassFilterService
        self._selected_classes: Set[str] = set()

        self._preset_combo = QComboBox()
        self._load_presets()
        self._preset_combo.currentIndexChanged.connect(self._on_preset_changed)

        self._list = QListWidget()
        self._list.itemChanged.connect(self._on_item_changed)

        # buttons
        btn_add = QPushButton("Add")
        btn_add.clicked.connect(self._add_class)

        btn_new = QPushButton("Save as…")
        btn_new.clicked.connect(self._save_preset_as)

        btn_delete = QPushButton("Delete…")
        btn_delete.clicked.connect(self._delete_preset)

        # dialog buttons
        dlg_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        dlg_buttons.accepted.connect(self.accept)
        dlg_buttons.rejected.connect(self.reject)

        # layout
        lo = QVBoxLayout(self)
        top_box = QHBoxLayout()
        top_box.addWidget(QLabel("Preset:"))
        top_box.addWidget(self._preset_combo, 1)
        top_box.addWidget(btn_add)
        top_box.addWidget(btn_new)
        top_box.addWidget(btn_delete)
        lo.addLayout(top_box)
        lo.addWidget(self._list, 1)
        lo.addWidget(dlg_buttons)

        # context menu
        self._list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._list.customContextMenuRequested.connect(self._show_context_menu)

        # populate list for selected preset (or default)
        self._populate_list(self._current_preset_classes())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def selected_classes(self) -> Set[str]:
        """Return classes chosen by user (lower-case-stripped)."""
        return {s.lower().strip() for s in self._selected_classes}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _load_presets(self) -> None:
        self._presets = self._svc.list_filters()
        self._preset_combo.clear()
        for cf in self._presets:
            self._preset_combo.addItem(cf.name, cf.id)

        # Always add a non-persistent default row.
        self._preset_combo.addItem("<Default>", None)
        self._preset_combo.setCurrentIndex(self._preset_combo.count() - 1)

    def _current_preset_classes(self) -> List[str]:
        data = self._preset_combo.currentData()
        if data is None:
            from ...logic.class_filter_service import DEFAULT_CLASSES

            return DEFAULT_CLASSES
        cf_id = int(data)
        cf = self._svc.get_filter(cf_id)
        return cf.get_classes() if cf else []

    def _populate_list(self, classes: Sequence[str]) -> None:
        self._list.blockSignals(True)
        self._list.clear()
        self._selected_classes = set(classes)
        for cls in sorted(set(classes)):
            it = QListWidgetItem(cls)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked)
            self._list.addItem(it)
        self._list.blockSignals(False)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------
    def _on_preset_changed(self, _row: int) -> None:
        self._populate_list(self._current_preset_classes())

    def _on_item_changed(self, item: QListWidgetItem) -> None:  # type: ignore[type-var]
        cls_name = item.text()
        if item.checkState() == Qt.CheckState.Checked:
            self._selected_classes.add(cls_name)
        else:
            self._selected_classes.discard(cls_name)

    def _save_preset_as(self) -> None:
        classes = list(self._selected_classes)
        if not classes:
            QMessageBox.warning(self, "Empty selection", "Select at least one class before saving.")
            return

        name, ok = self._prompt_text("Preset name", "Enter name for the preset:")
        if ok and name:
            self._svc.create(name, classes)
            self._load_presets()
            idx = self._preset_combo.findText(name)
            if idx >= 0:
                self._preset_combo.setCurrentIndex(idx)

    def _delete_preset(self) -> None:
        data = self._preset_combo.currentData()
        if data is None:
            return  # default row
        if QMessageBox.question(self, "Delete preset", "Delete selected preset?", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
            self._svc.delete(int(data))
            self._load_presets()

    def _add_class(self) -> None:
        name, ok = self._prompt_text("Add Class", "Enter class name:")
        if ok and name:
            # Check if already exists
            existing_items = self._list.findItems(name, Qt.MatchFlag.MatchExactly)
            if existing_items:
                return

            # Add to list
            it = QListWidgetItem(name)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked)
            self._list.addItem(it)
            self._selected_classes.add(name)
            
            self._update_db_if_needed()

    def _show_context_menu(self, pos) -> None:
        item = self._list.itemAt(pos)
        if not item:
            return
        
        from PyQt6.QtWidgets import QMenu
        menu = QMenu()
        remove_action = menu.addAction("Remove class")
        action = menu.exec(self._list.mapToGlobal(pos))
        
        if action == remove_action:
            self._remove_class(item)

    def _remove_class(self, item: QListWidgetItem) -> None:
        row = self._list.row(item)
        name = item.text()
        self._list.takeItem(row)
        self._selected_classes.discard(name)
        self._update_db_if_needed()

    def _update_db_if_needed(self) -> None:
        """Update the current preset in the database if one is selected."""
        data = self._preset_combo.currentData()
        if data is None:
            return  # Default row, don't auto-save
        
        all_classes = []
        for i in range(self._list.count()):
            all_classes.append(self._list.item(i).text())
            
        self._svc.update(int(data), classes=all_classes)

    # small util
    def _prompt_text(self, title: str, label: str) -> tuple[str, bool]:
        from PyQt6.QtWidgets import QInputDialog

        text, ok = QInputDialog.getText(self, title, label)
        return text.strip(), ok
