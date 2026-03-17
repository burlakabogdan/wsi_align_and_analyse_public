"""DatabaseInfoPanel – a collapsible info widget shown below the project list.

Displays statistics for the currently selected project:
- DB file size
- WSI count / Feature count / Measurement count
- Created / last opened dates

It is refreshed by calling ``refresh(guid)`` whenever the selected project
changes.  Counts are shown only when the project is open (project_session
active); otherwise the cell shows "–".
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QLabel,
    QSizePolicy,
    QWidget,
)

if TYPE_CHECKING:
    from ..db.database_manager import DatabaseManager

log = logging.getLogger(__name__)


class DatabaseInfoPanel(QGroupBox):
    """Compact read-only panel showing statistics for the selected project.

    Args:
        db_manager: Application-wide DatabaseManager used for ``get_project_stats``.
        parent: Optional Qt parent widget.

    Usage::

        panel = DatabaseInfoPanel(db_manager)
        # call whenever project selection changes:
        panel.refresh(project_guid)
    """

    def __init__(self, db_manager: "DatabaseManager", parent: Optional[QWidget] = None) -> None:
        super().__init__("Database Info", parent)
        self._db_manager = db_manager
        self._setup_ui()
        self.clear()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the form layout with labels for each stat field."""
        form = QFormLayout(self)
        form.setContentsMargins(6, 4, 6, 6)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        def _label() -> QLabel:
            lbl = QLabel("–")
            lbl.setWordWrap(False)
            lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            return lbl

        self._name_lbl = _label()
        self._guid_lbl = _label()
        self._size_lbl = _label()
        self._wsi_lbl = _label()
        self._feature_lbl = _label()
        self._measure_lbl = _label()
        self._created_lbl = _label()
        self._opened_lbl = _label()

        form.addRow("Name:", self._name_lbl)
        form.addRow("GUID:", self._guid_lbl)
        form.addRow("DB size:", self._size_lbl)
        form.addRow("Slides:", self._wsi_lbl)
        form.addRow("Features:", self._feature_lbl)
        form.addRow("Measurements:", self._measure_lbl)
        form.addRow("Created:", self._created_lbl)
        form.addRow("Last opened:", self._opened_lbl)

    @staticmethod
    def _fmt_count(value: Optional[int]) -> str:
        """Format an integer count or '–' when None (project not open)."""
        return f"{value:,}" if value is not None else "–"

    @staticmethod
    def _fmt_dt(value) -> str:
        """Format a datetime or return '–'."""
        if value is None:
            return "–"
        try:
            return value.strftime("%Y-%m-%d %H:%M")
        except Exception:
            return str(value)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Reset all labels to the placeholder dash."""
        for lbl in (
            self._name_lbl, self._guid_lbl, self._size_lbl, self._wsi_lbl,
            self._feature_lbl, self._measure_lbl,
            self._created_lbl, self._opened_lbl,
        ):
            lbl.setText("–")

    def refresh(self, guid: Optional[str]) -> None:
        """Refresh the panel for the given project GUID.

        Args:
            guid: GUID of the project to display, or None to clear.
        """
        if not guid:
            self.clear()
            return

        try:
            stats = self._db_manager.get_project_stats(guid)
        except Exception:
            log.warning("DatabaseInfoPanel: failed to get stats for %s", guid, exc_info=True)
            self.clear()
            return

        if not stats:
            self.clear()
            return

        size_mb = stats.get("db_size_mb", 0.0)
        size_str = f"{size_mb:.2f} MB" if size_mb else "< 0.01 MB"

        self._name_lbl.setText(stats.get("name", "–"))
        self._guid_lbl.setText(guid)
        self._size_lbl.setText(size_str)
        self._wsi_lbl.setText(self._fmt_count(stats.get("wsi_count")))
        self._feature_lbl.setText(self._fmt_count(stats.get("feature_count")))
        self._measure_lbl.setText(self._fmt_count(stats.get("measurement_count")))
        self._created_lbl.setText(self._fmt_dt(stats.get("created_at")))
        self._opened_lbl.setText(self._fmt_dt(stats.get("last_opened")))
