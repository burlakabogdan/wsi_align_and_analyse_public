"""QThread wrapper around WSIImporter with progress signals (task 2.5).

The worker:
• Opens a slide via WSIImporter in a background thread so the GUI stays responsive.
• Emits incremental *progress* (0-100) while loading the first low-res level to
  give the user feedback. (For now we approximate progress with tile rows read.)
• Emits *finished* with the importer instance when done or *error* signal on
  exception.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple, Optional, Any

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from wsi_align_and_analyse.wsi import WSIImporter
from wsi_align_and_analyse.wsi.importer import UnsupportedFormatError


class ImportWorker(QObject):
    """Background slide importer emitting Qt signals."""

    progress = pyqtSignal(int)  # 0-100
    finished = pyqtSignal(object)  # WSIImporter
    error = pyqtSignal(str)

    def __init__(self, path: Path, thumb_max: Optional[Tuple[int, int]] = None) -> None:  # noqa: D401
        super().__init__()
        self._path = path
        self._thumb_max = thumb_max or (1024, 1024)
        self._importer: Optional[WSIImporter] = None

    # ------------------------------------------------------------------
    def run(self) -> None:  # noqa: D401  – executed in worker thread
        try:
            self._importer = WSIImporter(self._path, lazy=True)
            self._importer.open()
        except (UnsupportedFormatError, FileNotFoundError, Exception) as exc:  # noqa: BLE001 broad
            self.error.emit(str(exc))
            return

        # Generate thumbnail incrementally for perceived progress
        meta = self._importer.metadata
        assert meta is not None
        downsample = max(meta.width / self._thumb_max[0], meta.height / self._thumb_max[1], 1)
        tile_h = 256  # read in 256-row stripes
        rows = math.ceil(meta.height / downsample / tile_h)
        thumb = np.zeros((int(meta.height / downsample), int(meta.width / downsample), 3), dtype=np.uint8)
        for r in range(rows):
            y = int(r * tile_h * downsample)
            h = min(tile_h, thumb.shape[0] - r * tile_h)
            part = self._importer.read_region((0, y), 0, (thumb.shape[1], h))
            thumb[r * tile_h : r * tile_h + h] = part
            self.progress.emit(int((r + 1) / rows * 90))  # up to 90%
            if self.thread().isInterruptionRequested():
                return

        self._importer._thumbnail = thumb  # type: ignore[attr-defined]  # stash for GUI
        self._importer._thumbnail_downsample = downsample  # type: ignore[attr-defined]
        self.progress.emit(100)
        self.finished.emit(self._importer)
