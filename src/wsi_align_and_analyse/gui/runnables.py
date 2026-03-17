from pathlib import Path
from typing import Tuple, Optional, Dict, Any
import numpy as np

from PyQt6.QtCore import QObject, QRunnable, pyqtSignal, pyqtSlot
import logging

log = logging.getLogger(__name__)


class AlignmentSignals(QObject):
    """Signals for the AlignmentRunnable."""
    started = pyqtSignal()
    finished = pyqtSignal()
    result = pyqtSignal(object, float) # transform_matrix, dice
    error = pyqtSignal(str)


class AlignmentRunnable(QRunnable):
    """Worker thread for running WSI alignment."""

    def __init__(
        self,
        aligner,
        ref_path: Path,
        mov_path: Path,
        ref_cache_dir: Optional[Path] = None,
        mov_cache_dir: Optional[Path] = None,
    ):
        super().__init__()
        self.aligner = aligner
        self.ref_path = ref_path
        self.mov_path = mov_path
        self.ref_cache_dir = ref_cache_dir
        self.mov_cache_dir = mov_cache_dir
        self.signals = AlignmentSignals()

    @pyqtSlot()
    def run(self):
        """Execute the alignment process."""
        self.signals.started.emit()
        
        try:
            log.info(f"Starting async alignment for {self.mov_path.name} -> {self.ref_path.name}")
            
            # The align method is already instrumented with @profile_function in the aligner/two_step_align
            transform, dice = self.aligner.align(
                self.ref_path,
                self.mov_path,
                ref_cache_dir=self.ref_cache_dir,
                mov_cache_dir=self.mov_cache_dir
            )
            
            self.signals.result.emit(transform, dice)
            
        except Exception as e:
            log.error(f"Alignment failed: {e}", exc_info=True)
            self.signals.error.emit(str(e))
            
        finally:
            self.signals.finished.emit()
