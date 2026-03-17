from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QMenu,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)


class FeatureInfoDialog(QDialog):
    """Read-only dialog that displays feature metadata and measurements."""

    def __init__(self, info: dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Feature info")
        self.resize(720, 560)

        layout = QVBoxLayout(self)

        self._table = QTableWidget(self)
        self._table.setColumnCount(2)
        self._table.setHorizontalHeaderLabels(["Field", "Value"])
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self._table.verticalHeader().setVisible(False)
        self._table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._show_context_menu)
        layout.addWidget(self._table)

        buttons = QDialogButtonBox(parent=self)
        self._copy_selected_button = buttons.addButton("Copy selected", QDialogButtonBox.ButtonRole.ActionRole)
        self._copy_all_button = buttons.addButton("Copy all", QDialogButtonBox.ButtonRole.ActionRole)
        close_button = buttons.addButton(QDialogButtonBox.StandardButton.Close)
        self._copy_selected_button.clicked.connect(self._copy_selected_rows_to_clipboard)
        self._copy_all_button.clicked.connect(self._copy_all_rows_to_clipboard)
        close_button.clicked.connect(self.reject)
        layout.addWidget(buttons)

        self._copy_shortcut = QShortcut(QKeySequence.StandardKey.Copy, self._table)
        self._copy_shortcut.activated.connect(self._copy_selected_rows_to_clipboard)

        self._populate(info)
        if self._table.rowCount() > 0:
            self._table.selectRow(0)

    @staticmethod
    def _fmt(value: Any) -> str:
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    def _add_row(self, field: str, value: Any) -> None:
        row = self._table.rowCount()
        self._table.insertRow(row)
        field_item = QTableWidgetItem(field)
        field_item.setFlags(field_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        value_item = QTableWidgetItem(self._fmt(value))
        value_item.setFlags(value_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        self._table.setItem(row, 0, field_item)
        self._table.setItem(row, 1, value_item)

    def _row_text(self, row: int) -> str:
        field_item = self._table.item(row, 0)
        value_item = self._table.item(row, 1)
        field = field_item.text() if field_item is not None else ""
        value = value_item.text() if value_item is not None else ""
        return f"{field}\t{value}"

    def _copy_to_clipboard(self, text: str) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)

    def _selected_row_index(self) -> int:
        row = self._table.currentRow()
        if row >= 0:
            return row
        selected = self._table.selectedRanges()
        if selected:
            return selected[0].topRow()
        return -1

    def _selected_row_indices(self) -> list[int]:
        selection_model = self._table.selectionModel()
        if selection_model is not None:
            rows = sorted({idx.row() for idx in selection_model.selectedRows()})
            if rows:
                return rows

        row = self._selected_row_index()
        return [row] if row >= 0 else []

    def _copy_selected_row_to_clipboard(self) -> str | None:
        rows = self._selected_row_indices()
        if not rows:
            return None
        text = self._row_text(rows[0])
        self._copy_to_clipboard(text)
        return text

    def _copy_selected_rows_to_clipboard(self) -> str | None:
        rows = self._selected_row_indices()
        if not rows:
            return None
        text = "\n".join(self._row_text(row) for row in rows)
        self._copy_to_clipboard(text)
        return text

    def _copy_all_rows_to_clipboard(self) -> str:
        lines = [self._row_text(row) for row in range(self._table.rowCount())]
        text = "\n".join(lines)
        self._copy_to_clipboard(text)
        return text

    def _show_context_menu(self, pos) -> None:
        menu = QMenu(self._table)
        copy_selected_action = menu.addAction("Copy selected")
        copy_all_action = menu.addAction("Copy all")

        chosen = menu.exec(self._table.viewport().mapToGlobal(pos))
        if chosen == copy_selected_action:
            self._copy_selected_rows_to_clipboard()
        elif chosen == copy_all_action:
            self._copy_all_rows_to_clipboard()

    def _populate(self, info: dict[str, Any]) -> None:
        rows = [
            ("Image", info.get("image")),
            ("Name", info.get("name")),
            ("Parent", info.get("parent")),
            ("ROI", info.get("roi")),
            ("Centroid X", info.get("centroid_x")),
            ("Centroid Y", info.get("centroid_y")),
            ("Centroid X µm", info.get("centroid_x_um")),
            ("Centroid Y µm", info.get("centroid_y_um")),
            ("Exported class name", info.get("exported_class_name")),
            ("Transferred from wsi(filename)", info.get("transferred_from_wsi_filename")),
            ("class_name", info.get("class_name")),
            ("Guid qupath", info.get("guid_qupath")),
        ]

        shown_fields = set()
        for field, value in rows:
            self._add_row(field, value)
            shown_fields.add(field.strip().lower())

        measurements = info.get("measurements") or []
        for measurement in measurements:
            name = measurement.get("name", "")
            value = measurement.get("value")
            label = (name or "measurement").strip()
            if label.lower() in shown_fields:
                continue
            self._add_row(label, value)

        self._table.resizeColumnsToContents()
