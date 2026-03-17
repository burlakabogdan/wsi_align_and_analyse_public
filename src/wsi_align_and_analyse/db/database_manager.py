"""Database manager for multi-database architecture.

Manages two levels of SQLite databases:

  1. **Global DB** (``data/global.db``) – always open; stores the project
     registry (GlobalProject) and application settings (AppSetting).

  2. **Project DB** (``data/project_<guid>/project_<guid>.db``) – opened on
     demand when the user selects a project; closed when switching projects or
     on application exit.  Only ONE project database may be active at a time.

Directory layout::

    data/
    ├── global.db
    ├── .migration_in_progress        # created during legacy-DB migration
    ├── project_<guid_A>/
    │   └── project_<guid_A>.db
    └── project_<guid_B>/
        └── project_<guid_B>.db

Usage::

    manager = DatabaseManager(Path("data"))
    # global_session is ready immediately
    projects = manager.global_session.query(GlobalProject).all()

    # Open a project
    session = manager.open_project(guid="abc-...")
    wsi_files = session.query(WsiFile).all()

    # Always close on exit
    manager.close_all()
"""

from __future__ import annotations

import json
import logging
import sqlite3
import shutil
import tempfile
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Optional

from sqlalchemy import create_engine, event, text
from sqlalchemy.pool import NullPool
from sqlalchemy.orm import Session, sessionmaker

from .alembic_utils import upgrade_database
from .global_models import AppSetting, GlobalBase, GlobalProject

log = logging.getLogger(__name__)

PROJECT_EXPORT_FORMAT_VERSION = 1
PROJECT_EXPORT_DB_NAME = "project.db"

# ---------------------------------------------------------------------------
# SQLite PRAGMA helper
# ---------------------------------------------------------------------------

def _apply_sqlite_pragmas(engine) -> None:
    """Register WAL / synchronous / temp_store PRAGMAs on every new connection.

    Args:
        engine: SQLAlchemy Engine to configure.

    Note:
        PRAGMAs are applied once per underlying DB-API connection, exactly as
        done in the original ``session.py``.
    """
    if engine.url.get_backend_name() != "sqlite":
        return

    @event.listens_for(engine, "connect")
    def _set_pragmas(dbapi_conn, _record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA temp_store=MEMORY")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


# ---------------------------------------------------------------------------
# DatabaseManager
# ---------------------------------------------------------------------------

class DatabaseManager:
    """Central hub for all SQLite connections in the application.

    Attributes:
        data_dir: Root directory that contains ``global.db`` and all project
            subdirectories.
        global_session: SQLAlchemy Session bound to ``global.db``.
        project_session: SQLAlchemy Session bound to the currently open
            project DB, or ``None`` when no project is open.
        current_project_guid: GUID of the currently open project, or ``None``.
    """

    def __init__(self, data_dir: Path) -> None:
        """Initialise the manager and open the global database.

        Creates ``data_dir`` if it does not exist, then bootstraps
        ``global.db`` schema using :func:`GlobalBase.metadata.create_all`.

        Args:
            data_dir: Path to the ``data/`` directory.
        """
        self.data_dir = Path(data_dir).resolve()  # always absolute — safe for worker threads
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # --- Global DB (always open) ---
        global_db_path = self.data_dir / "global.db"
        self._global_engine = create_engine(
            f"sqlite:///{global_db_path}",
            connect_args={"check_same_thread": False},
        )
        _apply_sqlite_pragmas(self._global_engine)

        # Bootstrap schema on first run (idempotent via checkfirst=True)
        GlobalBase.metadata.create_all(self._global_engine, checkfirst=True)

        _GlobalSession = sessionmaker(
            bind=self._global_engine, autocommit=False, autoflush=False
        )
        self.global_session: Session = _GlobalSession()

        # --- Project DB (opened on demand) ---
        self._project_engine = None
        self._ProjectSession = None
        self.project_session: Optional[Session] = None
        self.current_project_guid: Optional[str] = None

        log.info("DatabaseManager initialised (global DB: %s)", global_db_path)

    # ------------------------------------------------------------------
    # Project lifecycle
    # ------------------------------------------------------------------

    def open_project(self, guid: str) -> Session:
        """Open a project database by GUID.

        Closes any currently open project first, then locates the project DB
        under ``data/project_<guid>/project_<guid>.db`` and opens it.
        Applies Alembic migrations automatically to ensure the schema is
        up-to-date.

        Args:
            guid: UUID4 string identifying the project (must exist in
                ``global_projects`` table).

        Returns:
            A SQLAlchemy ``Session`` bound to the project database.

        Raises:
            ValueError: If the project is not registered in global.db.
            FileNotFoundError: If the project DB file is missing on disk.
            RuntimeError: If Alembic migration fails.
        """
        # Close existing project if open
        if self.project_session is not None:
            self.close_project()

        # Locate project in global registry
        project = (
            self.global_session.query(GlobalProject)
            .filter_by(guid=guid)
            .first()
        )
        if project is None:
            raise ValueError(f"Project with GUID {guid!r} not found in global registry")

        # Build path: data/project_<guid>/project_<guid>.db
        project_db_dir = self.data_dir / project.db_dir
        project_db_path = project_db_dir / f"{project.db_dir}.db"

        if not project_db_path.exists():
            raise FileNotFoundError(
                f"Project database not found: {project_db_path}. "
                "The project directory may have been moved or deleted."
            )

        # Apply Alembic migrations before opening (schema version safety)
        self._migrate_project_db_schema(project_db_path)

        # Open engine + session
        # NullPool: avoids SingletonThreadPool's thread-local connection binding.
        # Worker threads (QuPath parser, feature loader) can safely use the session
        # because each operation gets its own fresh connection.
        from sqlalchemy.pool import NullPool
        self._project_engine = create_engine(
            f"sqlite:///{project_db_path}",
            connect_args={"check_same_thread": False},
            poolclass=NullPool,
        )
        _apply_sqlite_pragmas(self._project_engine)
        self._ProjectSession = sessionmaker(
            bind=self._project_engine, autocommit=False, autoflush=False
        )
        self.project_session = self._ProjectSession()
        self.current_project_guid = guid

        # Update last_opened timestamp
        project.last_opened = datetime.utcnow()
        self.global_session.commit()

        log.info("Opened project %r (guid=%s)", project.name, guid)
        return self.project_session

    def close_project(self) -> None:
        """Close the currently open project database.

        Safe to call even when no project is open (no-op in that case).
        """
        if self.project_session is not None:
            try:
                self.project_session.close()
            except Exception:  # pragma: no cover
                log.warning("Error closing project session", exc_info=True)
            self.project_session = None

        if self._project_engine is not None:
            try:
                self._project_engine.dispose()
            except Exception:  # pragma: no cover
                log.warning("Error disposing project engine", exc_info=True)
            self._project_engine = None

        self._ProjectSession = None
        self.current_project_guid = None
        log.debug("Project database closed")

    def close_all(self) -> None:
        """Close all database connections.

        Must be called on application exit (e.g. in ``MainWindow.closeEvent``).
        """
        self.close_project()
        if self.global_session is not None:
            try:
                self.global_session.close()
            except Exception:  # pragma: no cover
                log.warning("Error closing global session", exc_info=True)
        if self._global_engine is not None:
            try:
                self._global_engine.dispose()
            except Exception:  # pragma: no cover
                log.warning("Error disposing global engine", exc_info=True)
        log.info("All database connections closed")

    # ------------------------------------------------------------------
    # Convenience helpers (used by service layer)
    # ------------------------------------------------------------------

    @property
    def session(self) -> Session:
        """Return the currently active project session.

        This is a backward-compatibility shim so that service classes that
        previously held a raw ``Session`` keep working after the multi-DB
        switch.

        Raises:
            RuntimeError: If no project is currently open.
        """
        if self.project_session is None:
            raise RuntimeError(
                "No project is currently open. "
                "Call open_project() or open_project_by_id() first."
            )
        return self.project_session

    def open_project_by_id(self, project_id: int) -> Session:
        """Open a project database by its global-registry integer ID.

        Convenience wrapper around :meth:`open_project` that accepts the
        surrogate integer PK (``GlobalProject.id``) instead of the GUID
        string.

        Args:
            project_id: ``GlobalProject.id`` value as stored in global.db.

        Returns:
            A SQLAlchemy ``Session`` bound to the project database.

        Raises:
            ValueError: If no project with the given id exists.
        """
        gp = (
            self.global_session.query(GlobalProject)
            .filter_by(id=project_id)
            .first()
        )
        if gp is None:
            raise ValueError(
                f"Project with id={project_id!r} not found in global registry"
            )
        return self.open_project(gp.guid)

    @property
    def current_project_db_path(self) -> Optional[Path]:
        """Return the file-system path to the currently open project DB.

        Returns ``None`` when no project is open.  Useful for passing the
        path to worker threads that must create their own engine.
        """
        if self.current_project_guid is None:
            return None
        gp = (
            self.global_session.query(GlobalProject)
            .filter_by(guid=self.current_project_guid)
            .first()
        )
        if gp is None:
            return None
        return self.data_dir / gp.db_dir / f"{gp.db_dir}.db"



    def create_project(self, name: str) -> GlobalProject:
        """Create a new project: directory + DB file + global registry entry.

        Steps:
          1. Generate a UUID4 for the project.
          2. Create ``data/project_<guid>/`` directory.
          3. Create the SQLite DB file and apply the project schema.
          4. Register the project in ``global.db``.

        Args:
            name: Human-readable project name (does not need to be unique).

        Returns:
            The newly created ``GlobalProject`` record (committed to global DB).
        """
        proj_guid = str(uuid.uuid4())
        db_dir_name = f"project_{proj_guid}"

        project_dir = self.data_dir / db_dir_name
        project_dir.mkdir(parents=True, exist_ok=True)

        project_db_path = project_dir / f"{db_dir_name}.db"

        # Apply project schema via Alembic
        self._migrate_project_db_schema(project_db_path)

        # Insert the initial project metadata row (always id=1 per project DB).
        # Uses sqlite3 directly to avoid SQLAlchemy engine lifecycle complexity.
        import sqlite3 as _sqlite3
        with _sqlite3.connect(str(project_db_path)) as _conn:
            _conn.execute(
                "INSERT INTO projects (name, status, version, is_deleted) "
                "VALUES (?, 'active', 1, 0)",
                (name,),
            )

        # Register in global DB
        gp = GlobalProject(
            guid=proj_guid,
            name=name,
            db_dir=db_dir_name,
        )
        self.global_session.add(gp)
        self.global_session.commit()
        self.global_session.refresh(gp)

        log.info("Created project %r (guid=%s, dir=%s)", name, proj_guid, db_dir_name)
        return gp


    # ------------------------------------------------------------------
    # Project deletion
    # ------------------------------------------------------------------

    def delete_project(self, guid: str, create_backup: bool = True) -> bool:
        """Delete a project: removes DB files and the global registry entry.

        Args:
            guid: GUID of the project to delete.
            create_backup: If True, a backup of the project directory is placed
                in ``backup/`` before deletion (default: True).

        Returns:
            True if the project was deleted; False if it was not found.

        Raises:
            RuntimeError: If the user tries to delete the currently open project.
        """
        if self.current_project_guid == guid:
            raise RuntimeError(
                "Cannot delete the currently open project. Close it first."
            )

        project = (
            self.global_session.query(GlobalProject).filter_by(guid=guid).first()
        )
        if project is None:
            log.warning("delete_project: GUID %r not found", guid)
            return False

        project_dir = self.data_dir / project.db_dir

        # Optional backup — goes to the same backup/ root folder as backup_all()
        if create_backup and project_dir.exists():
            # Use backup/ next to data/ (project root), not inside data/
            backup_root = self.data_dir.parent / "backup"
            backup_root.mkdir(exist_ok=True)
            timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            backup_path = backup_root / f"{project.name}_{timestamp}"
            log.info("Backing up project dir %s → %s", project_dir, backup_path)
            try:
                shutil.copytree(project_dir, backup_path)
                # Save metadata so restore_single_project can reconstruct the entry
                project_info = {
                    "name": project.name,
                    "guid": project.guid,
                    "db_dir": project.db_dir,
                    "backup_type": "single_project",
                    "timestamp": timestamp,
                }
                (backup_path / "project_info.json").write_text(
                    json.dumps(project_info, indent=2), encoding="utf-8"
                )
                log.info("Project backed up to %s", backup_path)
            except Exception as exc:
                log.error("Backup failed, aborting deletion: %s", exc, exc_info=True)
                return False

        # Remove directory
        if project_dir.exists():
            shutil.rmtree(project_dir)
            log.info("Removed project directory: %s", project_dir)

        # Remove from registry
        self.global_session.delete(project)
        self.global_session.commit()
        log.info("Deleted project %r (guid=%s)", project.name, guid)
        return True

    def restore_single_project(self, backup_folder: Path) -> "GlobalProject":
        """Restore a single project from a backup folder created by delete_project.

        The backup folder must contain:
        - ``project_info.json`` – metadata (name, guid, db_dir).
        - ``<db_dir>.db``       – the project SQLite database.

        A **new GUID** is assigned so the restored project never collides with
        any existing entry that may have been re-created in the meantime.

        Args:
            backup_folder: Path to the ``<name>_<timestamp>`` backup folder.

        Returns:
            The newly created ``GlobalProject`` registry entry.

        Raises:
            FileNotFoundError: If ``project_info.json`` or the ``.db`` file is missing.
            RuntimeError: On any filesystem or database error.
        """
        backup_folder = Path(backup_folder)
        info_file = backup_folder / "project_info.json"
        if not info_file.exists():
            raise FileNotFoundError(f"project_info.json not found in {backup_folder}")

        info = json.loads(info_file.read_text(encoding="utf-8"))
        original_db_dir = info.get("db_dir", "")
        project_name = info.get("name", backup_folder.name)

        # Locate the .db file in the backup folder
        db_file = backup_folder / f"{original_db_dir}.db"
        if not db_file.exists():
            # Fallback: any .db file that isn't project_info.json
            candidates = [f for f in backup_folder.glob("*.db")]
            if not candidates:
                raise FileNotFoundError(f"No .db file found in {backup_folder}")
            db_file = candidates[0]

        # Create a new project entry with a fresh GUID to avoid collisions
        import uuid as _uuid
        new_guid = str(_uuid.uuid4())
        new_db_dir = f"project_{new_guid}"
        new_project_dir = self.data_dir / new_db_dir
        new_project_dir.mkdir(parents=True, exist_ok=True)
        new_db_path = new_project_dir / f"{new_db_dir}.db"

        try:
            shutil.copy2(db_file, new_db_path)

            gp = GlobalProject(
                guid=new_guid,
                name=project_name,
                db_dir=new_db_dir,
            )
            self.global_session.add(gp)
            self.global_session.commit()
            self.global_session.refresh(gp)
            log.info(
                "Restored project %r from %s (new guid=%s)",
                project_name, backup_folder, new_guid,
            )
            return gp
        except Exception as exc:
            # Clean up partial state
            shutil.rmtree(new_project_dir, ignore_errors=True)
            raise RuntimeError(f"Failed to restore project: {exc}") from exc

    def read_project_export_metadata(self, archive_path: Path) -> dict:
        """Read and validate metadata from a single-project export archive."""
        archive_path = Path(archive_path)
        if not archive_path.exists():
            raise FileNotFoundError(f"Project export not found: {archive_path}")

        try:
            with zipfile.ZipFile(archive_path, "r") as zf:
                with zf.open("project_info.json") as fp:
                    metadata = json.load(fp)
        except KeyError as exc:
            raise FileNotFoundError("project_info.json missing from project export") from exc
        except zipfile.BadZipFile as exc:
            raise RuntimeError(f"Invalid project export archive: {archive_path}") from exc

        if not isinstance(metadata, dict):
            raise RuntimeError("Invalid project export metadata")
        if metadata.get("export_type") != "single_project":
            raise RuntimeError("Unsupported project export type")
        return metadata

    def export_project(self, guid: str, destination: Path) -> Path:
        """Export one project into a portable zip archive."""
        project = self.global_session.query(GlobalProject).filter_by(guid=guid).first()
        if project is None:
            raise ValueError(f"Project with GUID {guid!r} not found in global registry")

        project_db_path = self.data_dir / project.db_dir / f"{project.db_dir}.db"
        if not project_db_path.exists():
            raise FileNotFoundError(f"Project database not found: {project_db_path}")

        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)

        metadata = {
            "export_type": "single_project",
            "format_version": PROJECT_EXPORT_FORMAT_VERSION,
            "exported_at": datetime.utcnow().isoformat(),
            "project": {
                "name": project.name,
                "guid": project.guid,
                "db_dir": project.db_dir,
            },
            "includes_wsi_files": False,
        }

        with tempfile.TemporaryDirectory(prefix="wsi_project_export_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            temp_db_path = tmp_root / PROJECT_EXPORT_DB_NAME
            self._copy_sqlite_database(project_db_path, temp_db_path)

            metadata_path = tmp_root / "project_info.json"
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

            with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.write(temp_db_path, arcname=PROJECT_EXPORT_DB_NAME)
                zf.write(metadata_path, arcname="project_info.json")

        log.info("Exported project %r (guid=%s) to %s", project.name, guid, destination)
        return destination

    def import_project(self, archive_path: Path) -> GlobalProject:
        """Import a single-project export archive as a new project with a fresh GUID."""
        archive_path = Path(archive_path)
        metadata = self.read_project_export_metadata(archive_path)
        project_meta = metadata.get("project") or {}
        project_name = str(project_meta.get("name") or archive_path.stem)

        new_guid = str(uuid.uuid4())
        new_db_dir = f"project_{new_guid}"
        new_project_dir = self.data_dir / new_db_dir
        new_project_dir.mkdir(parents=True, exist_ok=True)
        new_db_path = new_project_dir / f"{new_db_dir}.db"

        try:
            with zipfile.ZipFile(archive_path, "r") as zf:
                try:
                    with zf.open(PROJECT_EXPORT_DB_NAME) as src, open(new_db_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                except KeyError as exc:
                    raise FileNotFoundError("project.db missing from project export") from exc

            self._migrate_project_db_schema(new_db_path)

            with sqlite3.connect(str(new_db_path)) as conn:
                conn.execute("UPDATE projects SET name = ? WHERE id = 1", (project_name,))
                conn.commit()

            gp = GlobalProject(guid=new_guid, name=project_name, db_dir=new_db_dir)
            self.global_session.add(gp)
            self.global_session.commit()
            self.global_session.refresh(gp)
            log.info("Imported project %r from %s (new guid=%s)", project_name, archive_path, new_guid)
            return gp
        except Exception:
            shutil.rmtree(new_project_dir, ignore_errors=True)
            raise

    # ------------------------------------------------------------------
    # Statistics for UI display
    # ------------------------------------------------------------------

    def get_project_stats(self, guid: str) -> dict:
        """Return statistics about a project database for UI display.

        Queries the global registry for metadata and, if the project is
        currently open, queries the project DB for row counts.

        Args:
            guid: GUID of the project.

        Returns:
            Dict with keys::

                name          – str
                guid          – str
                db_dir        – str
                db_size_mb    – float  (0.0 if file missing)
                created_at    – datetime | None
                last_opened   – datetime | None
                wsi_count     – int | None  (only when project is open)
                feature_count – int | None  (only when project is open)
                measurement_count – int | None  (only when project is open)
        """
        project = (
            self.global_session.query(GlobalProject).filter_by(guid=guid).first()
        )
        if project is None:
            return {}

        project_db_path = self.data_dir / project.db_dir / f"{project.db_dir}.db"
        db_size_mb = 0.0
        if project_db_path.exists():
            db_size_mb = round(project_db_path.stat().st_size / (1024 * 1024), 2)

        stats: dict = {
            "name": project.name,
            "guid": project.guid,
            "db_dir": project.db_dir,
            "db_size_mb": db_size_mb,
            "created_at": project.created_at,
            "last_opened": project.last_opened,
            "wsi_count": None,
            "feature_count": None,
            "measurement_count": None,
        }

        # Row counts — only when the project is currently open
        if self.current_project_guid == guid and self.project_session is not None:
            from . import models as m  # local import to avoid circular deps

            stats["wsi_count"] = (
                self.project_session.query(m.WsiFile).count()
            )
            stats["feature_count"] = (
                self.project_session.query(m.Feature).count()
            )
            stats["measurement_count"] = (
                self.project_session.query(m.FeatureMeasurement).count()
            )

        return stats

    # ------------------------------------------------------------------
    # Integrity checks
    # ------------------------------------------------------------------

    def verify_integrity(self) -> tuple[list[GlobalProject], list[Path]]:
        """Check consistency between global.db and project directories.

        Returns:
            Tuple of:
            - ``orphaned_registrations``: GlobalProject records whose
              directory/DB file no longer exists on disk.
            - ``orphaned_dirs``: Directories matching ``project_*/`` under
              ``data_dir`` that have no corresponding GlobalProject entry.
        """
        orphaned_registrations: list[GlobalProject] = []
        orphaned_dirs: list[Path] = []

        # Check registered projects exist on disk
        all_projects = self.global_session.query(GlobalProject).all()
        registered_dirs = {p.db_dir for p in all_projects}

        for proj in all_projects:
            db_path = self.data_dir / proj.db_dir / f"{proj.db_dir}.db"
            if not db_path.exists():
                log.warning(
                    "Orphaned registration: %r (db missing: %s)", proj.name, db_path
                )
                orphaned_registrations.append(proj)

        # Check directories on disk are registered
        for candidate in self.data_dir.glob("project_*"):
            if candidate.is_dir() and candidate.name not in registered_dirs:
                log.warning("Orphaned directory: %s", candidate)
                orphaned_dirs.append(candidate)

        return orphaned_registrations, orphaned_dirs

    def cleanup_orphaned_databases(self, backup: bool = True) -> None:
        """Remove orphaned registrations and directories found by verify_integrity.

        Args:
            backup: If True, orphaned directories are moved to ``backup/``
                instead of being permanently deleted.
        """
        orphaned_regs, orphaned_dirs = self.verify_integrity()

        # Remove invalid registry entries
        for proj in orphaned_regs:
            log.info("Removing orphaned registration: %r", proj.name)
            self.global_session.delete(proj)
        if orphaned_regs:
            self.global_session.commit()

        # Handle orphaned directories
        backup_dir = Path("backup")
        for dir_path in orphaned_dirs:
            if backup:
                backup_dir.mkdir(exist_ok=True)
                timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
                dest = backup_dir / f"orphaned_{dir_path.name}_{timestamp}"
                shutil.move(str(dir_path), dest)
                log.info("Moved orphaned dir %s → %s", dir_path, dest)
            else:
                shutil.rmtree(dir_path)
                log.info("Deleted orphaned dir: %s", dir_path)

    # ------------------------------------------------------------------
    # Backup / Restore
    # ------------------------------------------------------------------

    def backup_all(self, backup_dir: Path) -> Path:
        """Create a full backup of global.db and all project databases.

        The backup consists of:
        - ``<timestamp>_global.db`` – copy of global.db
        - ``<timestamp>_<db_dir>.db`` – copy of each project DB
        - ``<timestamp>_MANIFEST.json`` – metadata for restore

        The currently open project (if any) is closed before backup and
        reopened afterwards.

        Args:
            backup_dir: Directory where backup files will be written.

        Returns:
            Path to the generated MANIFEST.json file.

        Raises:
            OSError: If any file operation fails.
        """
        backup_dir = Path(backup_dir)
        backup_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        # Remember which project was open
        open_guid = self.current_project_guid
        if open_guid:
            self.close_project()

        manifest: dict = {
            "timestamp": datetime.utcnow().isoformat(),
            "type": "full",
            "databases": {"global": "", "projects": []},
        }

        # Each backup lives in its own timestamped subdirectory for clarity.
        # Structure: backup/<timestamp>/global.db, <proj>.db, MANIFEST.json
        backup_slot = backup_dir / timestamp
        backup_slot.mkdir(parents=True, exist_ok=True)

        # Backup global DB
        # Force a WAL checkpoint so all recent commits (e.g. project renames) are
        # flushed from the .db-wal sidecar into the main .db file before we copy.
        self.global_session.execute(text("PRAGMA wal_checkpoint(FULL)"))
        self.global_session.commit()
        global_src = self.data_dir / "global.db"
        shutil.copy2(global_src, backup_slot / "global.db")
        manifest["databases"]["global"] = "global.db"

        # Backup each project DB
        all_projects = self.global_session.query(GlobalProject).all()
        for proj in all_projects:
            proj_db_src = self.data_dir / proj.db_dir / f"{proj.db_dir}.db"
            if proj_db_src.exists():
                dst_name = f"{proj.db_dir}.db"
                shutil.copy2(proj_db_src, backup_slot / dst_name)
                manifest["databases"]["projects"].append(
                    {
                        "guid": proj.guid,
                        "name": proj.name,
                        "db_dir": proj.db_dir,
                        "file": dst_name,
                    }
                )

        # Write manifest
        manifest_path = backup_slot / "MANIFEST.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8"
        )
        log.info("Backup complete: %s", manifest_path)

        # Reopen project if it was open before
        if open_guid:
            try:
                self.open_project(open_guid)
            except Exception:
                log.warning(
                    "Could not reopen project %s after backup", open_guid, exc_info=True
                )

        return manifest_path

    def restore_from_backup(self, manifest_path: Path) -> None:
        """Restore all databases from a backup manifest.

        Steps:
          1. Parse MANIFEST.json.
          2. Close all current connections.
          3. Backup current ``data/`` to ``data_backup_<timestamp>/`` (rollback point).
          4. Restore global.db and all project DBs.
          5. Reinitialise connections.

        Args:
            manifest_path: Path to a ``*_MANIFEST.json`` file created by
                :meth:`backup_all`.

        Raises:
            FileNotFoundError: If manifest or any backup file is missing.
            RuntimeError: If restore fails; original data is kept in backup dir.
        """
        manifest_path = Path(manifest_path)
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        backup_dir = manifest_path.parent

        # Close all current connections
        self.close_all()

        # Create rollback copy of current data/ inside temp/ (keeps project root clean)
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        temp_dir = self.data_dir.parent / "temp"
        temp_dir.mkdir(exist_ok=True)
        rollback_dir = temp_dir / f"data_rollback_{timestamp}"
        if self.data_dir.exists():
            shutil.copytree(self.data_dir, rollback_dir)
            log.info("Rollback copy saved to %s", rollback_dir)

        try:
            # Restore global DB
            global_src = backup_dir / manifest["databases"]["global"]
            shutil.copy2(global_src, self.data_dir / "global.db")

            # Restore each project DB
            for proj_info in manifest["databases"]["projects"]:
                proj_dir = self.data_dir / proj_info["db_dir"]
                proj_dir.mkdir(parents=True, exist_ok=True)
                src = backup_dir / proj_info["file"]
                dst = proj_dir / f"{proj_info['db_dir']}.db"
                shutil.copy2(src, dst)

            # Reinitialise global connection
            self.__init__(self.data_dir)

            log.info("Restore complete from %s", manifest_path)

        except Exception as exc:
            log.error("Restore failed: %s – rolling back", exc)
            # Restore from rollback copy
            if rollback_dir.exists():
                shutil.rmtree(self.data_dir, ignore_errors=True)
                shutil.copytree(rollback_dir, self.data_dir)
                self.__init__(self.data_dir)
            raise RuntimeError(
                f"Restore failed and rolled back to previous state: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _migrate_project_db_schema(self, db_path: Path) -> None:
        """Bootstrap or upgrade the schema for a project database.

        All project schema changes must flow through Alembic so that runtime,
        tests, and production upgrades use the same revision history.

        Args:
            db_path: Absolute path to the project SQLite file.
        """
        db_url = f"sqlite:///{db_path}"
        engine = create_engine(
            db_url,
            connect_args={"check_same_thread": False},
            poolclass=NullPool,  # no pool — avoids cross-thread disposal warnings
        )
        _apply_sqlite_pragmas(engine)
        try:
            upgrade_database(
                db_url,
                revision="head",
                connectable=engine,
            )
            log.debug("Project DB schema migrated via Alembic: %s", db_path)
        except Exception as exc:
            log.error("Failed to migrate project DB schema for %s: %s", db_path, exc)
            raise RuntimeError(
                f"Failed to apply Alembic migrations to {db_path}: {exc}"
            ) from exc
        finally:
            engine.dispose()

    @staticmethod
    def _copy_sqlite_database(source_path: Path, destination_path: Path) -> None:
        """Write a consistent copy of a SQLite database to *destination_path*."""
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(source_path)) as src_conn:
            src_conn.execute("PRAGMA wal_checkpoint(FULL)")
            with sqlite3.connect(str(destination_path)) as dst_conn:
                src_conn.backup(dst_conn)

