from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QLabel,
    QMessageBox,
    QDialogButtonBox,
    QWidget,
)

import logging

log = logging.getLogger(__name__)


class ExportClassSelectionDialog(QDialog):
    """Dialog allowing user to select which classes to export to GeoJSON.
    
    Parameters
    ----------
    classes : list[dict]
        List of class dicts with 'name' and 'color' keys.
    wsi_name : str
        Name of the WSI file being exported.
    parent : QWidget | None
        Parent widget.
    """

    def __init__(self, classes: list[dict], wsi_name: str = "", class_counts: dict[str, int] | None = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle(f"Select Classes to Export - {wsi_name}" if wsi_name else "Select Classes to Export")
        self.resize(400, 500)

        self._classes = classes
        self._class_counts = class_counts or {}
        self._selected_classes: set[str] = set()

        # Create list widget
        self._list = QListWidget()
        self._list.itemChanged.connect(self._on_item_changed)

        # Create buttons
        btn_select_all = QPushButton("Select All")
        btn_select_all.clicked.connect(self._select_all)

        btn_deselect_all = QPushButton("Deselect All")
        btn_deselect_all.clicked.connect(self._deselect_all)

        # Dialog buttons
        dlg_buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        dlg_buttons.accepted.connect(self._on_accept)
        dlg_buttons.rejected.connect(self.reject)

        # Layout
        lo = QVBoxLayout(self)
        
        # Info label with WSI name
        if wsi_name:
            info_text = f"Select which classes to export from <b>{wsi_name}</b>:"
        else:
            info_text = "Select which classes to include in the GeoJSON export:"
        info_label = QLabel(info_text)
        lo.addWidget(info_label)
        
        # List widget
        lo.addWidget(self._list, 1)
        
        # Selection buttons
        btn_box = QHBoxLayout()
        btn_box.addWidget(btn_select_all)
        btn_box.addWidget(btn_deselect_all)
        btn_box.addStretch()
        lo.addLayout(btn_box)
        
        # Dialog buttons
        lo.addWidget(dlg_buttons)

        # Populate list with all classes checked by default
        self._populate_list()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def selected_classes(self) -> set[str]:
        """Return class names selected by user."""
        return self._selected_classes.copy()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _populate_list(self) -> None:
        """Populate the list with classes from the WSI."""
        self._list.blockSignals(True)
        self._list.clear()
        
        # Sort classes by name for better UX
        sorted_classes = sorted(self._classes, key=lambda x: x["name"])
        
        for cls in sorted_classes:
            name = cls["name"]
            color = cls.get("color", [128, 128, 128])
            count = self._class_counts.get(name, 0)
            
            # Create list item with count
            display_text = f"{name} ({count} objects)" if count > 0 else name
            item = QListWidgetItem(display_text)
            item.setData(Qt.ItemDataRole.UserRole, name)  # Store actual class name
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)  # All checked by default
            
            # Set color indicator (as background or text color)
            from PyQt6.QtGui import QColor, QBrush
            if color and len(color) >= 3:
                # Create a small color indicator by setting text color
                item.setForeground(QBrush(QColor(color[0], color[1], color[2])))
            
            self._list.addItem(item)
            self._selected_classes.add(name)
        
        self._list.blockSignals(False)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------
    def _on_item_changed(self, item: QListWidgetItem) -> None:
        """Handle checkbox state changes."""
        cls_name = item.data(Qt.ItemDataRole.UserRole)  # Get stored class name
        if item.checkState() == Qt.CheckState.Checked:
            self._selected_classes.add(cls_name)
        else:
            self._selected_classes.discard(cls_name)

    def _select_all(self) -> None:
        """Select all classes."""
        self._list.blockSignals(True)
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item:
                item.setCheckState(Qt.CheckState.Checked)
                cls_name = item.data(Qt.ItemDataRole.UserRole)
                self._selected_classes.add(cls_name)
        self._list.blockSignals(False)

    def _deselect_all(self) -> None:
        """Deselect all classes."""
        self._list.blockSignals(True)
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item:
                item.setCheckState(Qt.CheckState.Unchecked)
                cls_name = item.data(Qt.ItemDataRole.UserRole)
                self._selected_classes.discard(cls_name)
        self._list.blockSignals(False)

    def _on_accept(self) -> None:
        """Validate selection before accepting."""
        if not self._selected_classes:
            QMessageBox.warning(
                self,
                "No Classes Selected",
                "Please select at least one class to export.",
            )
            return
        
        self.accept()
