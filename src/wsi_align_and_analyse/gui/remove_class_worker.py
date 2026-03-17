from __future__ import annotations

import logging

from PyQt6.QtCore import QThread, pyqtSignal
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ..db.database_manager import _apply_sqlite_pragmas
from ..logic.progress import ProgressReporter
from ..logic.feature_repository import FeatureRepository
from ..logic.project_manager import ProjectManager

log = logging.getLogger(__name__)


class RemoveClassWorker(QThread):
    """Background thread that deletes a class so UI stays responsive."""

    finished = pyqtSignal(int, str, int)  # wsi_id, class_name, deleted_count
    error = pyqtSignal(str)

    def __init__(
        self,
        project_manager: ProjectManager,
        wsi_id: int,
        class_name: str,
        progress: ProgressReporter | None = None,
        expected_count: int = 0,
    ) -> None:
        super().__init__()
        self._pm = project_manager
        self._wsi_id = wsi_id
        self._class_name = class_name
        self._progress = progress
        self._expected_count = expected_count

    def run(self) -> None:  # noqa: D401
        try:
            log.info(
                "RemoveClassWorker start | wsi_id=%s class_name=%r",
                self._wsi_id,
                self._class_name,
            )
            db_path = self._pm.db_path
            if db_path is None:
                raise RuntimeError("No active project database is open.")

            if self._progress:
                self._progress.set_progress(5, "Resolving objects...")

            engine = create_engine(
                f"sqlite:///{db_path}",
                connect_args={"check_same_thread": False},
            )
            _apply_sqlite_pragmas(engine)
            SessionLocal = sessionmaker(bind=engine)
            session = SessionLocal()
            try:
                repo = FeatureRepository(session, self._pm.feature_cache_manager)
                deleted = repo.remove_features_by_class(
                    self._wsi_id,
                    self._class_name,
                    progress=self._progress,
                )
            finally:
                session.close()
                engine.dispose()

            if deleted == 0 and self._expected_count > 0:
                raise RuntimeError(
                    f"Class deletion returned 0 rows, expected to remove about {self._expected_count} object(s)."
                )

            if self._progress:
                self._progress.finish("Done")

            log.info(
                "RemoveClassWorker done | wsi_id=%s class_name=%r deleted=%s",
                self._wsi_id,
                self._class_name,
                deleted,
            )
            self.finished.emit(self._wsi_id, self._class_name, deleted)
        except Exception as exc:
            log.error(
                "RemoveClassWorker failed | wsi_id=%s class_name=%r",
                self._wsi_id,
                self._class_name,
                exc_info=True,
            )
            self.error.emit(str(exc))
