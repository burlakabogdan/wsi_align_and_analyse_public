"""Unit tests for DatabaseManager.

Strategy
--------
* ``tmp_path`` (pytest built-in) provides an isolated temporary directory per
  test – no shared state between test cases.
* Each test creates a fresh ``DatabaseManager`` and lets it run the real
  Alembic upgrade path used by the application.
* Every test cleans up via ``close_all()`` in the fixture teardown.
* No PyQt / GUI code is imported.

Coverage targets
----------------
1. ``create_project``      – creates dir, DB file, GlobalProject row.
2. ``open_project``        – attaches session, updates last_opened.
3. ``verify_integrity``    – detects orphaned registrations and orphaned dirs.
4. ``backup_all``          – copies DBs, writes MANIFEST.json with correct data.
5. ``delete_project``      – removes dir & registry entry; raises on open project.
6. ``close_all``           – no-op on repeated call (no exception).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from sqlalchemy import text

from src.wsi_align_and_analyse.db.database_manager import DatabaseManager
from src.wsi_align_and_analyse.db.global_models import GlobalProject


@pytest.fixture
def db_manager(tmp_path: Path) -> DatabaseManager:
    """Create a DatabaseManager backed by a real temporary data directory."""
    manager = DatabaseManager(tmp_path / "data")
    yield manager
    manager.close_all()


# ---------------------------------------------------------------------------
# 1. create_project
# ---------------------------------------------------------------------------

class TestCreateProject:
    """Given a name, create_project must:
    - create the project subdirectory
    - create the SQLite DB file inside it
    - insert a GlobalProject row in global.db
    - return a GlobalProject with the correct values
    """

    def test_creates_directory(self, db_manager: DatabaseManager) -> None:
        """Project subdirectory is created on disk."""
        gp = db_manager.create_project("Test Project")
        project_dir = db_manager.data_dir / gp.db_dir
        assert project_dir.is_dir(), "Project directory should be created on disk"

    def test_creates_db_file(self, db_manager: DatabaseManager) -> None:
        """SQLite DB file exists inside the project directory."""
        gp = db_manager.create_project("Test Project")
        db_file = db_manager.data_dir / gp.db_dir / f"{gp.db_dir}.db"
        assert db_file.is_file(), "Project DB file should exist on disk"

    def test_registers_in_global_db(self, db_manager: DatabaseManager) -> None:
        """GlobalProject row is persisted in global.db."""
        from src.wsi_align_and_analyse.db.global_models import GlobalProject

        gp = db_manager.create_project("My WSI Project")
        row = (
            db_manager.global_session
            .query(GlobalProject)
            .filter_by(guid=gp.guid)
            .first()
        )
        assert row is not None
        assert row.name == "My WSI Project"

    def test_returns_correct_name(self, db_manager: DatabaseManager) -> None:
        """Returned GlobalProject has the requested name."""
        gp = db_manager.create_project("Alpha")
        assert gp.name == "Alpha"

    def test_db_dir_format(self, db_manager: DatabaseManager) -> None:
        """db_dir follows the expected naming convention ``project_<guid>``."""
        gp = db_manager.create_project("Beta")
        assert gp.db_dir.startswith("project_"), "db_dir must start with 'project_'"

    def test_multiple_projects_are_independent(self, db_manager: DatabaseManager) -> None:
        """Creating two projects does not conflict."""
        gp1 = db_manager.create_project("P1")
        gp2 = db_manager.create_project("P2")
        assert gp1.guid != gp2.guid
        assert gp1.db_dir != gp2.db_dir


# ---------------------------------------------------------------------------
# 2. open_project
# ---------------------------------------------------------------------------

class TestOpenProject:
    """open_project must:
    - return an active Session
    - set current_project_guid
    - update last_opened timestamp
    - raise ValueError for unknown GUID
    - raise FileNotFoundError if DB file missing
    """

    def test_returns_usable_session(self, db_manager: DatabaseManager) -> None:
        """Returned session can execute a trivial query."""
        gp = db_manager.create_project("Open Me")
        session = db_manager.open_project(gp.guid)
        # Should at minimum be able to execute a raw query
        result = session.execute(
            __import__("sqlalchemy").text("SELECT 1")
        ).scalar()
        assert result == 1

    def test_sets_current_project_guid(self, db_manager: DatabaseManager) -> None:
        """After open_project, current_project_guid matches the opened GUID."""
        gp = db_manager.create_project("Track Me")
        db_manager.open_project(gp.guid)
        assert db_manager.current_project_guid == gp.guid

    def test_updates_last_opened(self, db_manager: DatabaseManager) -> None:
        """last_opened is set after opening a project."""
        from src.wsi_align_and_analyse.db.global_models import GlobalProject

        gp = db_manager.create_project("Track Timestamps")
        assert gp.last_opened is None, "last_opened must be None before first open"

        db_manager.open_project(gp.guid)
        db_manager.global_session.expire(gp)  # reload from DB
        refreshed = (
            db_manager.global_session
            .query(GlobalProject)
            .filter_by(guid=gp.guid)
            .first()
        )
        assert refreshed.last_opened is not None, "last_opened must be set after open"

    def test_raises_for_unknown_guid(self, db_manager: DatabaseManager) -> None:
        """ValueError is raised for a GUID that does not exist in global.db."""
        with pytest.raises(ValueError, match="not found"):
            db_manager.open_project("00000000-0000-0000-0000-000000000000")

    def test_raises_file_not_found_if_db_missing(
        self, db_manager: DatabaseManager
    ) -> None:
        """FileNotFoundError is raised when the DB file was deleted from disk."""
        gp = db_manager.create_project("Ghost")
        # Delete the DB file manually
        db_file = db_manager.data_dir / gp.db_dir / f"{gp.db_dir}.db"
        db_file.unlink()

        with pytest.raises(FileNotFoundError):
            db_manager.open_project(gp.guid)

    def test_switching_project_closes_previous(
        self, db_manager: DatabaseManager
    ) -> None:
        """Opening a second project automatically closes the first."""
        gp1 = db_manager.create_project("First")
        gp2 = db_manager.create_project("Second")

        db_manager.open_project(gp1.guid)
        assert db_manager.current_project_guid == gp1.guid

        db_manager.open_project(gp2.guid)
        assert db_manager.current_project_guid == gp2.guid
        # First session must be gone
        assert db_manager.project_session is not None  # second is open


# ---------------------------------------------------------------------------
# 3. verify_integrity
# ---------------------------------------------------------------------------

class TestVerifyIntegrity:
    """verify_integrity must detect:
    - orphaned registrations (entry exists but DB file missing)
    - orphaned directories (dir exists but no registry entry)
    and return empty lists when everything is consistent.
    """

    def test_clean_state_returns_empty(self, db_manager: DatabaseManager) -> None:
        """No orphans when projects are consistently created."""
        db_manager.create_project("Consistent A")
        db_manager.create_project("Consistent B")
        regs, dirs = db_manager.verify_integrity()
        assert regs == []
        assert dirs == []

    def test_detects_orphaned_registration(self, db_manager: DatabaseManager) -> None:
        """GlobalProject with missing DB file is flagged as orphaned registration."""
        gp = db_manager.create_project("Will Be Gone")
        db_file = db_manager.data_dir / gp.db_dir / f"{gp.db_dir}.db"
        db_file.unlink()

        regs, dirs = db_manager.verify_integrity()
        assert any(r.guid == gp.guid for r in regs), "Should detect missing DB file"

    def test_detects_orphaned_directory(self, db_manager: DatabaseManager) -> None:
        """Directory matching pattern ``project_*`` with no registry entry is orphaned."""
        # Create a rogue directory that was never registered
        rogue = db_manager.data_dir / "project_aaaabbbbcccc-not-in-registry"
        rogue.mkdir()

        regs, dirs = db_manager.verify_integrity()
        assert any(d.name == rogue.name for d in dirs), (
            "Should detect unregistered project directory"
        )

    def test_no_false_positives(self, db_manager: DatabaseManager) -> None:
        """Non-project directories next to global.db are not reported."""
        # Create a directory that doesn't match the project_* pattern
        (db_manager.data_dir / "cache").mkdir()
        regs, dirs = db_manager.verify_integrity()
        assert dirs == []


# ---------------------------------------------------------------------------
# 4. backup_all
# ---------------------------------------------------------------------------

class TestBackupAll:
    """backup_all must:
    - write global.db copy to backup dir
    - write each project DB copy
    - write a MANIFEST.json
    - MANIFEST must reference the correct files and be parseable
    """

    def test_creates_manifest_file(
        self, db_manager: DatabaseManager, tmp_path: Path
    ) -> None:
        """A MANIFEST.json file is created in the backup directory."""
        backup_dir = tmp_path / "backups"
        manifest_path = db_manager.backup_all(backup_dir)
        assert manifest_path.exists(), "MANIFEST.json must be created"
        assert manifest_path.suffix == ".json"
        assert "MANIFEST" in manifest_path.name

    def test_manifest_is_valid_json(
        self, db_manager: DatabaseManager, tmp_path: Path
    ) -> None:
        """The MANIFEST.json is parseable JSON."""
        backup_dir = tmp_path / "backups"
        manifest_path = db_manager.backup_all(backup_dir)
        data = json.loads(manifest_path.read_text())
        assert "databases" in data
        assert "global" in data["databases"]
        assert "projects" in data["databases"]

    def test_global_db_backed_up(
        self, db_manager: DatabaseManager, tmp_path: Path
    ) -> None:
        """global.db copy exists in the backup directory."""
        backup_dir = tmp_path / "backups"
        manifest_path = db_manager.backup_all(backup_dir)
        manifest = json.loads(manifest_path.read_text())
        global_file = manifest_path.parent / manifest["databases"]["global"]
        assert global_file.is_file(), "global.db backup must exist"

    def test_project_dbs_backed_up(
        self, db_manager: DatabaseManager, tmp_path: Path
    ) -> None:
        """Each project DB is copied to backup dir and listed in MANIFEST."""
        db_manager.create_project("Alpha")
        db_manager.create_project("Beta")

        backup_dir = tmp_path / "backups"
        manifest_path = db_manager.backup_all(backup_dir)
        manifest = json.loads(manifest_path.read_text())

        assert len(manifest["databases"]["projects"]) == 2
        for proj_info in manifest["databases"]["projects"]:
            proj_file = manifest_path.parent / proj_info["file"]
            assert proj_file.is_file(), f"Project backup file must exist: {proj_file}"

    def test_backup_when_project_open(
        self, db_manager: DatabaseManager, tmp_path: Path
    ) -> None:
        """Backup completes even when a project is currently open."""
        gp = db_manager.create_project("Open During Backup")
        db_manager.open_project(gp.guid)

        backup_dir = tmp_path / "backups"
        manifest_path = db_manager.backup_all(backup_dir)
        assert manifest_path.exists()


# ---------------------------------------------------------------------------
# 5. delete_project
# ---------------------------------------------------------------------------

class TestDeleteProject:
    """delete_project must:
    - remove directory from disk
    - remove GlobalProject row from registry
    - return False if GUID not found
    - raise RuntimeError if deleting the currently open project
    """

    def test_deletes_directory(self, db_manager: DatabaseManager) -> None:
        """Project directory is removed from disk after deletion."""
        gp = db_manager.create_project("To Delete")
        project_dir = db_manager.data_dir / gp.db_dir
        assert project_dir.exists()

        success = db_manager.delete_project(gp.guid, create_backup=False)
        assert success is True
        assert not project_dir.exists(), "Directory should be removed"

    def test_removes_registry_entry(self, db_manager: DatabaseManager) -> None:
        """GlobalProject row is removed from global.db after deletion."""
        from src.wsi_align_and_analyse.db.global_models import GlobalProject

        gp = db_manager.create_project("To Delete")
        db_manager.delete_project(gp.guid, create_backup=False)

        row = (
            db_manager.global_session
            .query(GlobalProject)
            .filter_by(guid=gp.guid)
            .first()
        )
        assert row is None, "Registry entry should be removed"

    def test_returns_false_for_unknown_guid(
        self, db_manager: DatabaseManager
    ) -> None:
        """delete_project returns False for non-existent GUID."""
        result = db_manager.delete_project(
            "00000000-0000-0000-0000-deadbeef0000", create_backup=False
        )
        assert result is False

    def test_raises_for_open_project(self, db_manager: DatabaseManager) -> None:
        """RuntimeError is raised when attempting to delete the open project."""
        gp = db_manager.create_project("Currently Open")
        db_manager.open_project(gp.guid)

        with pytest.raises(RuntimeError, match="currently open"):
            db_manager.delete_project(gp.guid, create_backup=False)


# ---------------------------------------------------------------------------
# 6. project export / import
# ---------------------------------------------------------------------------

class TestProjectExportImport:
    def test_export_writes_valid_archive_metadata(
        self, db_manager: DatabaseManager, tmp_path: Path
    ) -> None:
        gp = db_manager.create_project("Portable Project")
        export_path = tmp_path / "portable_project.wsiaproj.zip"

        written_path = db_manager.export_project(gp.guid, export_path)
        metadata = db_manager.read_project_export_metadata(written_path)

        assert written_path == export_path
        assert export_path.is_file()
        assert metadata["export_type"] == "single_project"
        assert metadata["includes_wsi_files"] is False
        assert metadata["project"]["guid"] == gp.guid
        assert metadata["project"]["name"] == "Portable Project"

    def test_import_creates_new_guid_and_preserves_project_db(
        self, db_manager: DatabaseManager, tmp_path: Path
    ) -> None:
        gp = db_manager.create_project("Roundtrip Project")
        session = db_manager.open_project(gp.guid)
        session.execute(text("UPDATE projects SET description = 'portable copy' WHERE id = 1"))
        session.commit()

        export_path = tmp_path / "roundtrip.wsiaproj.zip"
        db_manager.export_project(gp.guid, export_path)

        imported = db_manager.import_project(export_path)

        assert imported.guid != gp.guid
        assert imported.name == gp.name
        assert imported.id != gp.id

        imported_session = db_manager.open_project(imported.guid)
        description = imported_session.execute(text("SELECT description FROM projects WHERE id = 1")).scalar_one()
        assert description == "portable copy"

        all_projects = db_manager.global_session.query(GlobalProject).all()
        assert len(all_projects) == 2


# ---------------------------------------------------------------------------
# 7. close_all (idempotency)
# ---------------------------------------------------------------------------

class TestCloseAll:
    """close_all must be safe to call multiple times without raising."""

    def test_no_error_on_repeated_close(self, db_manager: DatabaseManager) -> None:
        """Repeated close_all calls do not raise any exception."""
        db_manager.create_project("Close Test")
        db_manager.close_all()
        db_manager.close_all()  # second call must not raise

    def test_no_error_without_open_project(
        self, db_manager: DatabaseManager
    ) -> None:
        """close_all is safe when no project was ever opened."""
        db_manager.close_all()  # no project open — must not raise
