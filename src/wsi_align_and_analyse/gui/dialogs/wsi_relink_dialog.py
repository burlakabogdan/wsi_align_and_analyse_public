from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt, QSettings
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ...app_settings import APP_SETTINGS_APPLICATION, APP_SETTINGS_ORGANIZATION


class WsiRelinkDialog(QDialog):
    """Bulk dialog for updating WSI file locations."""

    _SETTINGS_KEY = "relink/search_folders"

    def __init__(self, project_manager, wsi_files: list, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Change WSI File Locations")
        self.resize(980, 560)

        self._pm = project_manager
        self._wsi_files = list(wsi_files)
        self._matches: dict[int, str] = {}
        self._statuses: dict[int, str] = {}
        self._settings = QSettings(APP_SETTINGS_ORGANIZATION, APP_SETTINGS_APPLICATION)

        self._table = QTableWidget(len(self._wsi_files), 5, self)
        self._table.setHorizontalHeaderLabels(
            ["WSI in project", "Stored path", "Suggested match", "Status", "Browse"]
        )
        self._table.horizontalHeader().setStretchLastSection(False)
        self._table.horizontalHeader().setStretchLastSection(False)
        self._table.setColumnWidth(0, 180)
        self._table.setColumnWidth(1, 300)
        self._table.setColumnWidth(2, 300)
        self._table.setColumnWidth(3, 120)
        self._table.setColumnWidth(4, 80)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)

        self._summary_label = QLabel(self)
        self._project_root_label = QLabel(self)
        self._folders_list = QListWidget(self)
        self._folders_list.setMaximumHeight(110)

        self._auto_match_button = QPushButton("Auto-match", self)
        self._add_folder_button = QPushButton("Add search folder...", self)
        self._remove_folder_button = QPushButton("Remove selected folder", self)

        self._auto_match_button.clicked.connect(self._auto_match)
        self._add_folder_button.clicked.connect(self._add_search_folder)
        self._remove_folder_button.clicked.connect(self._remove_selected_folder)

        button_box = QDialogButtonBox(self)
        self._apply_button = button_box.addButton("Apply matches", QDialogButtonBox.ButtonRole.AcceptRole)
        button_box.addButton(QDialogButtonBox.StandardButton.Cancel)
        button_box.accepted.connect(self._accept_matches)
        button_box.rejected.connect(self.reject)

        roots_layout = QHBoxLayout()
        roots_layout.addWidget(self._auto_match_button)
        roots_layout.addWidget(self._add_folder_button)
        roots_layout.addWidget(self._remove_folder_button)
        roots_layout.addStretch(1)

        layout = QVBoxLayout(self)
        layout.addWidget(self._summary_label)
        layout.addWidget(self._project_root_label)
        layout.addLayout(roots_layout)
        layout.addWidget(self._folders_list)
        layout.addWidget(self._table)
        layout.addWidget(button_box)

        self._load_search_folders()
        self._populate_table()
        self._refresh_project_root_label()
        self._refresh_summary()

    def selected_mapping(self) -> dict[int, str]:
        """Return accepted WSI path mapping."""
        return {
            wsi_id: path
            for wsi_id, path in self._matches.items()
            if self._statuses.get(wsi_id) == "matched"
        }

    def _create_browse_button(self, row: int) -> QPushButton:
        button = QPushButton("Browse...", self)
        button.clicked.connect(lambda _checked=False, current_row=row: self._browse_for_row(current_row))
        return button

    def _populate_table(self) -> None:
        for row, wsi_file in enumerate(self._wsi_files):
            name_item = QTableWidgetItem(Path(wsi_file.path).name)
            name_item.setData(Qt.ItemDataRole.UserRole, int(wsi_file.id))
            path_item = QTableWidgetItem(wsi_file.path)
            match_item = QTableWidgetItem("")
            initial_status = "missing" if not Path(wsi_file.path).is_file() else "current path available"
            status_item = QTableWidgetItem(initial_status)
            status_item.setData(Qt.ItemDataRole.UserRole, initial_status)

            self._table.setItem(row, 0, name_item)
            self._table.setItem(row, 1, path_item)
            self._table.setItem(row, 2, match_item)
            self._table.setItem(row, 3, status_item)
            self._table.setCellWidget(row, 4, self._create_browse_button(row))

    def _refresh_project_root_label(self) -> None:
        project_root = self._pm.get_project_root()
        if project_root is None:
            self._project_root_label.setText("Project root: not available")
        else:
            self._project_root_label.setText(f"Project root: {project_root}")

    def _refresh_summary(self) -> None:
        matched = sum(1 for _wsi_id, status in self._statuses.items() if status == "matched")
        unresolved = len(self._wsi_files) - matched
        missing = sum(1 for wsi_file in self._wsi_files if not Path(wsi_file.path).is_file())
        self._summary_label.setText(
            f"Files: {len(self._wsi_files)}   Missing: {missing}   Matched: {matched}   Unresolved: {unresolved}"
        )
        self._apply_button.setEnabled(matched > 0)

    def _load_search_folders(self) -> None:
        raw_value = self._settings.value(self._SETTINGS_KEY, "[]")
        try:
            stored = json.loads(str(raw_value)) if raw_value else []
        except json.JSONDecodeError:
            stored = []

        folders: list[str] = []
        project_root = self._pm.get_project_root()
        if project_root is not None and project_root.exists():
            folders.append(str(project_root))

        for folder in stored:
            folder_str = str(folder)
            if folder_str not in folders and Path(folder_str).exists():
                folders.append(folder_str)

        self._folders_list.clear()
        for folder in folders:
            self._folders_list.addItem(folder)

    def _persist_search_folders(self) -> None:
        folders = [self._folders_list.item(index).text() for index in range(self._folders_list.count())]
        self._settings.setValue(self._SETTINGS_KEY, json.dumps(folders))

    def _search_roots(self) -> list[Path]:
        roots: list[Path] = []
        seen: set[str] = set()
        for index in range(self._folders_list.count()):
            root = Path(self._folders_list.item(index).text())
            normalized = str(root)
            if normalized in seen or not root.exists():
                continue
            seen.add(normalized)
            roots.append(root)
        return roots

    def _set_match_for_row(self, row: int, path: str | None, status: str, tooltip: str = "") -> None:
        wsi_id = int(self._table.item(row, 0).data(Qt.ItemDataRole.UserRole))
        match_item = self._table.item(row, 2)
        status_item = self._table.item(row, 3)
        if match_item is None or status_item is None:
            return

        if path:
            normalized = str(Path(path).expanduser().resolve())
            self._matches[wsi_id] = normalized
            match_item.setText(normalized)
        else:
            self._matches.pop(wsi_id, None)
            match_item.setText("")

        self._statuses[wsi_id] = status
        status_item.setText(status)
        status_item.setToolTip(tooltip)
        match_item.setToolTip(tooltip or match_item.text())
        self._update_duplicate_match_statuses()
        self._refresh_summary()

    def _update_duplicate_match_statuses(self) -> None:
        counts: dict[str, int] = {}
        for path in self._matches.values():
            counts[path] = counts.get(path, 0) + 1

        for row in range(self._table.rowCount()):
            wsi_id = int(self._table.item(row, 0).data(Qt.ItemDataRole.UserRole))
            status_item = self._table.item(row, 3)
            match_item = self._table.item(row, 2)
            if status_item is None or match_item is None:
                continue
            matched_path = self._matches.get(wsi_id)
            if not matched_path:
                continue
            if counts.get(matched_path, 0) > 1:
                self._statuses[wsi_id] = "duplicate path"
                status_item.setText("duplicate path")
                status_item.setToolTip("The same replacement file is assigned to multiple WSI rows.")
            elif self._statuses.get(wsi_id) == "duplicate path":
                self._statuses[wsi_id] = "matched"
                status_item.setText("matched")
                status_item.setToolTip(match_item.text())

    def _auto_match(self) -> None:
        roots = self._search_roots()
        if not roots:
            QMessageBox.information(self, "No search folders", "Add at least one search folder first.")
            return

        candidate_map: dict[str, list[str]] = {}
        for root in roots:
            for candidate in root.rglob("*"):
                if not candidate.is_file():
                    continue
                candidate_map.setdefault(candidate.name.lower(), []).append(str(candidate.resolve()))

        for row, wsi_file in enumerate(self._wsi_files):
            candidates = candidate_map.get(Path(wsi_file.path).name.lower(), [])
            if len(candidates) == 1:
                self._set_match_for_row(row, candidates[0], "matched")
            elif len(candidates) > 1:
                self._set_match_for_row(
                    row,
                    None,
                    "multiple matches",
                    "Multiple files with the same name were found. Choose one manually.",
                )
            else:
                self._set_match_for_row(row, None, "not found")

    def _add_search_folder(self) -> None:
        start_dir = self._folders_list.item(0).text() if self._folders_list.count() else ""
        folder = QFileDialog.getExistingDirectory(self, "Select search folder", start_dir)
        if not folder:
            return
        existing = {self._folders_list.item(index).text() for index in range(self._folders_list.count())}
        if folder not in existing:
            self._folders_list.addItem(folder)
            self._persist_search_folders()

    def _remove_selected_folder(self) -> None:
        row = self._folders_list.currentRow()
        if row < 0:
            return
        item = self._folders_list.takeItem(row)
        del item
        self._persist_search_folders()

    def _browse_for_row(self, row: int) -> None:
        stored_path_item = self._table.item(row, 1)
        if stored_path_item is None:
            return
        stored_path = Path(stored_path_item.text())
        start_dir = str(stored_path.parent) if stored_path.parent.exists() else ""
        new_path, _ = QFileDialog.getOpenFileName(self, "Choose WSI file", start_dir)
        if not new_path:
            return
        self._set_match_for_row(row, new_path, "matched")

    def _accept_matches(self) -> None:
        if not self.selected_mapping():
            QMessageBox.information(self, "No matches", "Select at least one replacement file first.")
            return
        self._persist_search_folders()
        self.accept()
