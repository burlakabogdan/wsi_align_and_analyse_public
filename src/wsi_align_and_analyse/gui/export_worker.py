"""QThread worker performing GeoJSON export via ExportService.

Keeps GUI responsive and reports progress through a shared ProgressReporter.
Creates its own SQLAlchemy engine + session in ``run()`` so the worker stays
fully thread-safe (SQLAlchemy ``Session`` objects are NOT thread-safe).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt6.QtCore import QObject, pyqtSignal

from ..logic.progress import ProgressReporter
from ..logic.geojson_guard import LossMode
from ..logic.export_service_geojson import ExportService


class ExportWorker(QObject):
    """Background GeoJSON exporter emitting Qt signals.

    Accepts ``project_db_path`` so it can create its own database engine and
    session in the worker thread, avoiding cross-thread Session sharing.

    Args:
        wsi_id: PK of the ``WsiFile`` row to export.
        project_root: Directory where the output GeoJSON will be written.
        project_db_path: Absolute Path to the project's SQLite DB file.
        filename: Optional GeoJSON file name override.
        progress: Shared ProgressReporter for status updates.
        allowed_classes: Restrict export to these feature classes.
    """

    finished = pyqtSignal(object)  # Path | None – written file or None
    error = pyqtSignal(str)

    def __init__(
        self,
        wsi_id: int,
        project_root: Path,
        *,
        project_db_path: Path,
        filename: str | None = None,
        progress: ProgressReporter,
        allowed_classes: set[str] | None = None,
        loss_mode: LossMode = "strict",
    ) -> None:
        super().__init__()
        self._wsi_id = wsi_id
        self._project_root = project_root
        self._project_db_path = project_db_path
        self._filename = filename
        self._progress = progress
        self._allowed_classes = allowed_classes
        self._loss_mode = loss_mode

    # ------------------------------------------------------------------
    def run(self) -> None:  # noqa: D401 – executes in worker thread
        """Export GeoJSON using a dedicated per-thread database session."""
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        from sqlalchemy.pool import NullPool

        engine = create_engine(
            f"sqlite:///{self._project_db_path}",
            connect_args={"check_same_thread": False},
            poolclass=NullPool,
        )
        session = sessionmaker(bind=engine)()
        result: object = None
        try:
            svc = ExportService(session)
            out_path = svc.export_geojson(
                self._wsi_id,
                self._project_root,
                filename=self._filename,
                progress=self._progress,
                allowed_classes=self._allowed_classes,
                loss_mode=self._loss_mode,
            )
            result = out_path
        except Exception as exc:  # pragma: no cover – propagate upstream
            self.error.emit(str(exc))
            result = None
        finally:
            session.close()
            engine.dispose()
        self.finished.emit(result)
