"""QThread worker that imports a QuPath project or single GeoJSON file in the background.

Keeps the GUI responsive while potentially large GeoJSON files are parsed and
written to the database.  Progress updates are propagated through the shared
*ProgressReporter* instance which is thread-safe.

Each mode creates its **own** database engine / session to remain thread-safe:

* **Full QuPath import** (``project_path`` given): Instantiates a fresh
  ``DatabaseManager(data_dir)`` so the new project is created independently
  from the main thread's session.

* **Single-GeoJSON import** (``wsi_id`` + ``geojson_path`` given): Opens the
  already-existing project DB via ``project_db_path`` using a dedicated engine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Set

from PyQt6.QtCore import QObject, pyqtSignal

from ..logic.progress import ProgressReporter
from ..logic.geojson_guard import LossMode


class ProjectImportWorker(QObject):
    """Background QuPath project / GeoJSON importer emitting Qt signals."""

    finished = pyqtSignal(object)  # str | bool | None
    error = pyqtSignal(str)

    def __init__(
        self,
        *,
        # --- Full QuPath project import ---
        project_path: Path | None = None,
        data_dir: Path | None = None,
        import_features: bool = True,
        # --- Single-GeoJSON import for an existing WSI ---
        wsi_id: int | None = None,
        geojson_path: Path | None = None,
        project_db_path: Path | None = None,
        # --- Common ---
        progress: ProgressReporter,
        allowed_classes: set[str] | None = None,
        loss_mode: LossMode = "strict",
    ) -> None:
        """Create worker.

        Exactly one of the two modes must be specified:

        * ``project_path`` + ``data_dir`` → full QuPath project
        * ``wsi_id`` + ``geojson_path`` + ``project_db_path`` → single GeoJSON

        Args:
            project_path: Path to the ``.qpproj`` file (full import).
            data_dir: Root data directory passed to ``DatabaseManager``
                (full import only).
            wsi_id: Target WSI row id (single GeoJSON mode).
            geojson_path: GeoJSON file to import (single GeoJSON mode).
            project_db_path: SQLite file of the target project (single mode).
            progress: Shared ProgressReporter for UI updates.
            allowed_classes: Annotation classes to include (None = all).
        """
        super().__init__()
        self._project_path = project_path
        self._data_dir = data_dir
        self._import_features = import_features
        self._wsi_id = wsi_id
        self._geojson_path = geojson_path
        self._project_db_path = project_db_path
        self._progress = progress
        self._allowed_classes = allowed_classes or set()
        self._loss_mode = loss_mode

        # Validate that exactly one mode is active
        full_mode = project_path is not None
        geojson_mode = wsi_id is not None and geojson_path is not None
        if full_mode == geojson_mode:  # both or neither
            raise ValueError(
                "Specify either project_path+data_dir  OR  wsi_id+geojson_path+project_db_path"
            )

    # ------------------------------------------------------------------
    def run(self) -> None:  # noqa: D401 – executed in worker thread
        """Execute the import using a thread-local database connection."""
        if self._project_path is not None:
            self._run_full_project_import()
        else:
            self._run_single_geojson_import()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _run_full_project_import(self) -> None:
        """Import an entire QuPath project into a new project database."""
        from ..db.database_manager import DatabaseManager
        from ..logic.project_manager import ProjectManager

        if self._project_path is None or self._data_dir is None:
            self.error.emit("Invalid full import parameters")
            self.finished.emit(None)
            return

        project_path = self._project_path
        data_dir = self._data_dir

        dm = DatabaseManager(data_dir)
        pm = ProjectManager(dm)
        result: object = None
        try:
            project = pm.import_qupath_project(
                project_path,
                self._progress,
                allowed_classes=self._allowed_classes or None,
                import_features=self._import_features,
            )
            result = project.name if project else None
        except Exception as exc:  # pragma: no cover
            self.error.emit(str(exc))
            result = None
        finally:
            dm.close_all()
        self.finished.emit(result)

    def _run_single_geojson_import(self) -> None:
        """Replace features for one WSI from a single GeoJSON file."""
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        from sqlalchemy.pool import NullPool
        from ..logic.project_manager import ProjectManager

        engine = create_engine(
            f"sqlite:///{self._project_db_path}",
            connect_args={"check_same_thread": False},
            poolclass=NullPool,
        )

        # Thin object that satisfies the interface ProjectManager.db expects
        class _MinimalDM:
            project_session = sessionmaker(bind=engine)()
            global_session = None
            current_project_guid = None
            current_project_db_path = None

        dm = _MinimalDM()
        pm = ProjectManager(dm)  # type: ignore[arg-type]
        result: object = None
        try:
            ok = pm.import_geojson_for_wsi(
                self._wsi_id,  # type: ignore[arg-type]
                self._geojson_path,  # type: ignore[arg-type]
                progress=self._progress,
                allowed_classes=self._allowed_classes or None,
                loss_mode=self._loss_mode,
            )
            result = ok
        except Exception as exc:  # pragma: no cover
            self.error.emit(str(exc))
            result = False
        finally:
            dm.project_session.close()
            engine.dispose()
        self.finished.emit(result)
