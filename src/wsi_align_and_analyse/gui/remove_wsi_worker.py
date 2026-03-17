from __future__ import annotations

from pathlib import Path
from typing import List

from PyQt6.QtCore import QThread, pyqtSignal

from ..logic.progress import ProgressReporter
from ..logic.project_manager import ProjectManager
import logging

log = logging.getLogger(__name__)

class RemoveWsiWorker(QThread):
    """Background thread that deletes many WSI rows so UI stays responsive."""

    finished = pyqtSignal(int)  # number of deleted rows

    def __init__(self, project_manager: ProjectManager, wsi_ids: List[int], progress: ProgressReporter):
        super().__init__()
        self._pm = project_manager
        self._ids = wsi_ids
        self._progress = progress

    # --------------------------------------------------------------
    def run(self) -> None:  # noqa: D401
        total = len(self._ids)
        if total == 0:
            self.finished.emit(0)
            return

        # Fast path: use new bulk delete API and emit one progress step
        deleted = self._pm.remove_wsi_files(self._ids)
        self._progress.set_progress(100, "Removed")
        self._progress.finish("Done")
        self.finished.emit(deleted)
