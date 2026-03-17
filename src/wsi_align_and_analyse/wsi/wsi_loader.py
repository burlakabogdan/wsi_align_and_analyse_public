from typing import Optional, Tuple

from PyQt6.QtCore import QObject, pyqtSignal, QRunnable

from .importer import WSIImporter
from ..utils.profiler_decorator import profile_function, profile_section

# from ..logging import get_logger
import logging
 

log = logging.getLogger(__name__)


class WsiLoaderSignals(QObject):
    """
    Defines the signals available from a WsiLoaderWorker.

    Inherits from QObject to be able to emit signals.
    """
    slide_loaded = pyqtSignal(object, tuple, str)
    error = pyqtSignal(str, str)
    finished = pyqtSignal()


class WsiLoaderWorker(QRunnable):
    """
    A worker object that loads a WSI file in a separate thread using QThreadPool.
    """

    def __init__(self, file_path: str):
        super().__init__()
        self._file_path = file_path
        self.signals = WsiLoaderSignals()

    @staticmethod
    def _load_preview(importer: WSIImporter, *, max_size: int = 1024):
        """Best-effort coarse preview used as a startup fallback in the viewer."""
        try:
            return importer.get_thumbnail(max_size=max_size)
        except Exception:
            return None
        

    @profile_function(min_ms=10.0, tag="viewer.load")
    def run(self) -> None:
        """Load the WSI file and emit the result."""
        importer: Optional[WSIImporter] = None
        try:
            log.info(f"Starting to load WSI file in worker thread: {self._file_path}")
            with profile_section("WsiLoaderWorker.create_importer", min_ms=2.0, tag="viewer.load"):
                importer = WSIImporter(self._file_path)
            assert importer is not None
            with profile_section("WsiLoaderWorker.importer_open", min_ms=5.0, tag="viewer.load"):
                importer.open()
            with profile_section("WsiLoaderWorker.preview_thumbnail", min_ms=10.0, tag="viewer.load"):
                importer.preview_thumbnail = self._load_preview(importer)
            if importer.metadata:
                dimensions = (importer.metadata.width, importer.metadata.height)
                log.info(f"Successfully loaded: {self._file_path}")
                self.signals.slide_loaded.emit(importer, dimensions, self._file_path)
            else:
                raise ValueError("Could not read slide metadata.")
        except Exception as e:
            error_message = f"Failed to load WSI file: {self._file_path}\nError: {e}"
            log.error(error_message, exc_info=True)
            self.signals.error.emit(error_message, self._file_path)
        finally:
            self.signals.finished.emit()
