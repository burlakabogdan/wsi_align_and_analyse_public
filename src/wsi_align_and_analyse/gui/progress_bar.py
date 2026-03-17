from __future__ import annotations

"""Qt6 progress bar widget that listens to *logic.ProgressReporter* updates.

Placed in the *gui* package (UI only). Attach a `ProgressReporter` instance via
`attach(progress)` to automatically reflect its value and text.  The widget
keeps showing 100 % until a new task attaches or *reset()* is called.  It is
intended for permanent placement in the status bar.
"""

from typing import Optional
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QPushButton,
    QHBoxLayout,
)
from PyQt6.QtCore import Qt, pyqtSignal, pyqtSlot
from PyQt6.QtCore import pyqtSlot

from ..logic.progress import ProgressReporter
import logging
log = logging.getLogger(__name__)

class ProgressBarWidget(QWidget):
    """Small composite widget: QLabel + QProgressBar (0-100 %) with thread-safe updates."""

    # Signal used to marshal updates to the GUI thread
    _update_sig = pyqtSignal(int, str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:  # noqa: D401
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 0, 12, 0)
        layout.setSpacing(4)

        # First row: only label
        label_row = QHBoxLayout()
        label_row.setContentsMargins(0, 0, 0, 0)
        label_row.setSpacing(6)

        self._label = QLabel("Idle")
        self._label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._label.setMinimumWidth(260)
        label_row.addWidget(self._label, alignment=Qt.AlignmentFlag.AlignLeft)

        layout.addLayout(label_row)

        # Second row: progress bar + Cancel button
        bar_row = QHBoxLayout()
        bar_row.setContentsMargins(0, 0, 0, 0)
        bar_row.setSpacing(6)

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        self._bar.setTextVisible(False)
        self._bar.setFixedWidth(220)
        bar_row.addWidget(self._bar, alignment=Qt.AlignmentFlag.AlignLeft)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.setFixedHeight(22)
        self._cancel_btn.clicked.connect(self._on_cancel)
        # Place the *Cancel* button right next to the progress bar
        bar_row.addWidget(self._cancel_btn, alignment=Qt.AlignmentFlag.AlignLeft)

        layout.addLayout(bar_row)
        layout.addStretch(1)

        # Connect cross-thread update signal to slot that applies changes
        self._update_sig.connect(self._apply)

        self._progress: Optional[ProgressReporter] = None

    # ------------------------------------------------------------------
    def attach(self, progress: ProgressReporter) -> None:
        """Start reflecting *progress* updates in the widget."""
        log.debug("attach OK")
        if self._progress is not None:
            self._progress.unsubscribe(self._on_update)  # type: ignore[arg-type]
        self._progress = progress
        self._progress.subscribe(self._on_update)  # type: ignore[arg-type]
        # Initial sync
        self._on_update(progress.value, progress.text)
        # Enable cancel button now that a task is active
        self._cancel_btn.setEnabled(True)

    # ------------------------------------------------------------------
    def _on_update(self, value: int, text: str) -> None:  # noqa: D401
        """Receive progress from *ProgressReporter* (may be worker thread)."""
        # log.debug("_on_update OK")
        # Always emit via signal – Qt delivers to GUI thread automatically.
        self._update_sig.emit(int(value), text or "")

    # ------------------------------------------------------------------
    @pyqtSlot(int, str)
    def _apply(self, value: int, text: str) -> None:  # noqa: D401
        """Apply progress update (always runs in GUI thread)."""
        # log.debug("ProgressBar _apply value=%s", value)
        self._bar.setValue(value)
        # Update external label only (bar text is hidden)
        if text and "%" in text:
            label_txt = text
        elif text:
            label_txt = f"{text} ({value}% – ETA …)"
        else:
            label_txt = f"{value}% – ETA …" if value < 100 else f"{value}%"
        self._label.setText(label_txt)

    # ------------------------------------------------------------------
    def _on_cancel(self) -> None:  # noqa: D401
        """User clicked *Cancel* → deactivate progress reporter."""
        if self._progress and self._progress.active:
            self._progress.deactivate()
            self._cancel_btn.setEnabled(False)

    # ------------------------------------------------------------------
    def reset(self) -> None:  # noqa: D401
        """Clear the widget to idle state."""
        self._label.setText("Idle")
        self._bar.setValue(0)
        self._bar.setFormat("0%")
        self._cancel_btn.setEnabled(False)
