"""One-time migration script: wsi_align.db → multi-database architecture.

This script migrates the legacy single-file database (``wsi_align.db``) to
the new structure where each project has its own SQLite file under
``data/project_<guid>/``.

Run::

    python scripts/migrate_to_multidb.py

Safety guarantees:
  - Creates a backup of ``wsi_align.db`` in ``backup/`` before touching anything.
  - Creates a ``.migration_in_progress`` flag file in ``data/``.
  - Validates row counts for every migrated project.
  - Rolls back (removes partially created ``data/``) if any error occurs.
  - Removes the flag file only on full success.

After a successful run you can keep ``wsi_align.db`` in place (it is not
deleted) or remove it manually once you are satisfied with the migration.
"""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import sys
import uuid
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure the project src/ is on the path so we can import app modules.
# Run from project root: python scripts/migrate_to_multidb.py
# ---------------------------------------------------------------------------
project_root = Path(__file__).resolve().parent.parent
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s – %(message)s",
)
log = logging.getLogger("migrate_to_multidb")


# ---------------------------------------------------------------------------
# Core migration logic
# ---------------------------------------------------------------------------

LEGACY_DB = project_root / "wsi_align.db"
DATA_DIR = project_root / "data"
BACKUP_DIR = project_root / "backup"
MIGRATION_FLAG = DATA_DIR / ".migration_in_progress"
MIGRATED_FLAG = DATA_DIR / ".migrated"


def _check_already_migrated() -> bool:
    """Return True if migration has already been completed successfully."""
    return MIGRATED_FLAG.exists()


def _check_in_progress() -> bool:
    """Return True if a previous migration attempt was interrupted."""
    return MIGRATION_FLAG.exists() and DATA_DIR.exists()


def _backup_legacy_db() -> Path:
    """Create a timestamped backup of wsi_align.db in backup/."""
    BACKUP_DIR.mkdir(exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"wsi_align_{timestamp}.db"
    shutil.copy2(LEGACY_DB, backup_path)
    log.info("Legacy DB backed up → %s", backup_path)
    return backup_path


def _apply_project_schema(db_path: Path) -> None:
    """Apply Alembic 'head' migrations to a project DB file.

    Builds a NullPool engine pointing at ``db_path`` and passes it via
    ``config.attributes['connectable']`` so that ``alembic/env.py`` uses
    it *directly* instead of calling ``engine_from_config()`` which would
    read the wrong URL from ``alembic.ini`` (the legacy ``wsi_align.db``).

    After upgrade the engine is disposed and GC is run to release all file
    handles before the caller opens a native ``sqlite3`` connection.

    Args:
        db_path: Absolute path to the project SQLite file to migrate.
    """
    import gc
    from alembic.config import Config
    from alembic import command
    from sqlalchemy import create_engine
    from sqlalchemy.pool import NullPool

    url = f"sqlite:///{db_path.resolve()}"
    engine = create_engine(url, poolclass=NullPool)

    alembic_cfg = Config(str(project_root / "alembic.ini"))
    alembic_cfg.set_main_option("sqlalchemy.url", url)
    # Pass engine directly so env.py skips engine_from_config()
    alembic_cfg.attributes["connectable"] = engine
    # Prevent env.py from calling fileConfig() which deadlocks in PyQt
    # because fileConfig() acquires the logging lock that PyQt already holds
    alembic_cfg.config_file_name = None

    logging.getLogger("alembic").setLevel(logging.INFO)
    log.info("    Starting Alembic upgrade for %s ...", db_path.name)
    command.upgrade(alembic_cfg, "head")
    log.info("    Alembic upgrade done for %s", db_path.name)

    engine.dispose()
    gc.collect()



def _migrate_project(
    legacy_conn: sqlite3.Connection,
    proj_row: tuple,
    data_dir: Path,
    global_conn: sqlite3.Connection,
) -> None:
    """Migrate a single project from the legacy DB to its own file.

    Args:
        legacy_conn: Connection to the legacy wsi_align.db.
        proj_row:    Row from ``SELECT id, name, description, qupath_project_link,
                     export_template, created_at FROM projects``.
        data_dir:    Root data directory.
        global_conn: Connection to data/global.db for registry insertion.
    """
    (
        proj_id,
        proj_name,
        proj_desc,
        proj_qp_link,
        proj_export_tpl,
        proj_created_at,
    ) = proj_row

    proj_guid = str(uuid.uuid4())
    db_dir_name = f"project_{proj_guid}"
    project_dir = data_dir / db_dir_name
    project_dir.mkdir(parents=True, exist_ok=True)
    project_db_path = project_dir / f"{db_dir_name}.db"

    log.info("  Migrating project %d %r → %s", proj_id, proj_name, project_db_path)

    # Apply schema (Alembic)
    _apply_project_schema(project_db_path)
    log.info("    [1/8] Schema applied")

    # Connect to new project DB
    proj_conn = sqlite3.connect(project_db_path)
    proj_conn.execute("PRAGMA journal_mode=DELETE")  # use rollback-journal during migration
    log.info("    [2/8] Connected to project DB")
    proj_conn.execute("PRAGMA foreign_keys=OFF")  # Disable FK checks during bulk insert
    proj_conn.execute("PRAGMA synchronous=OFF")   # Speed up bulk inserts

    try:
        # ----------------------------------------------------------------
        # 1. Insert project metadata
        # ----------------------------------------------------------------
        proj_conn.execute(
            """INSERT OR REPLACE INTO projects
               (name, description, qupath_project_link, export_template, created_at,
                status, version, is_deleted)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (proj_name, proj_desc, proj_qp_link, proj_export_tpl, proj_created_at,
             "active", 1, 0),
        )
        new_proj_id = proj_conn.execute(
            "SELECT last_insert_rowid()"
        ).fetchone()[0]
        log.info("    [3/8] Project metadata inserted (new id=%d)", new_proj_id)

        # ----------------------------------------------------------------
        # 2. WSI files — remap project_id
        # ----------------------------------------------------------------
        wsi_rows = legacy_conn.execute(
            """SELECT path, pos_x, pos_y, turn_degree, opacity, gamma,
                      is_locked, m00, m01, m02, m10, m11, m12
               FROM wsi_files WHERE project_id = ?""",
            (proj_id,),
        ).fetchall()
        # Build old_id → new_id mapping
        old_to_new_wsi: dict[int, int] = {}
        old_wsi_ids = legacy_conn.execute(
            "SELECT id FROM wsi_files WHERE project_id = ? ORDER BY id",
            (proj_id,),
        ).fetchall()
        for idx, old_wsi_row in enumerate(old_wsi_ids):
            row = wsi_rows[idx]
            proj_conn.execute(
                """INSERT INTO wsi_files
                   (project_id, path, pos_x, pos_y, turn_degree, opacity, gamma,
                    is_locked, m00, m01, m02, m10, m11, m12)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (new_proj_id, *row),
            )
            new_wsi_id = proj_conn.execute(
                "SELECT last_insert_rowid()"
            ).fetchone()[0]
            old_to_new_wsi[old_wsi_row[0]] = new_wsi_id
        log.info("    [4/8] WSI files migrated: %d rows", len(old_to_new_wsi))

        # ----------------------------------------------------------------
        # 3. Features (bulk) — explicit legacy-to-new column mapping
        #
        # The Feature model was significantly redesigned vs legacy schema.
        # Legacy columns → new columns:
        #   qupath_id       → guid_qupath
        #   name            → class_name  (if feature_class absent/empty)
        #   feature_class   → class_name
        #   geometry_type   → object_type (NOT NULL, fallback: 'Feature')
        #   geometry_json   → geometry_json  (same)
        #   color           → classification_color
        # New required columns without legacy equivalent:
        #   object_type     → geometry_type value OR 'Feature'
        #   is_transferred  → 0
        # ----------------------------------------------------------------
        old_wsi_id_list = list(old_to_new_wsi.keys())
        if old_wsi_id_list:
            placeholders = ",".join("?" * len(old_wsi_id_list))

            # Detect available legacy columns
            legacy_feat_cols = {
                row[1]
                for row in legacy_conn.execute("PRAGMA table_info(features)").fetchall()
            }

            def _get(row_dict: dict, *keys: str, default=None):
                """Return first non-empty value from row_dict for given keys."""
                for k in keys:
                    v = row_dict.get(k)
                    if v is not None and v != "":
                        return v
                return default

            # Build SELECT with only columns that exist in legacy
            available = [c for c in
                         ["id", "wsi_id", "qupath_id", "name", "class_name", "geometry_type",
                          "geometry_json", "feature_class", "color", "created_at",
                          "nucleus_json", "exported_class_name", "exported_classification_color",
                          "exported_geometry_json", "exported_nucleus_json", "is_transferred", "is_locked"]
                         if c in legacy_feat_cols]
            sel = ", ".join(f"f.{c}" for c in available)
            raw_rows = legacy_conn.execute(
                f"SELECT {sel} FROM features f WHERE f.wsi_id IN ({placeholders})",
                old_wsi_id_list,
            ).fetchall()

            old_to_new_feature: dict[int, int] = {}
            for row_tuple in raw_rows:
                rd = dict(zip(available, row_tuple))
                new_wsi_id = old_to_new_wsi[rd["wsi_id"]]
                obj_type = rd.get("geometry_type") or "Feature"
                class_name = rd.get("class_name") or rd.get("feature_class") or rd.get("name")
                proj_conn.execute(
                    """INSERT INTO features
                       (wsi_id, guid_qupath, object_type, class_name,
                        geometry_json, nucleus_json, classification_color,
                        exported_class_name, exported_classification_color,
                        exported_geometry_json, exported_nucleus_json,
                        is_transferred, is_locked)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        new_wsi_id,
                        rd.get("qupath_id"),
                        obj_type,
                        class_name,
                        rd.get("geometry_json"),
                        rd.get("nucleus_json"),
                        rd.get("color"),
                        rd.get("exported_class_name"),
                        rd.get("exported_classification_color"),
                        rd.get("exported_geometry_json"),
                        rd.get("exported_nucleus_json"),
                        rd.get("is_transferred", 0), # Default to 0 if missing
                        rd.get("is_locked", 0),      # Default to 0 if missing
                    ),
                )
                new_feat_id = proj_conn.execute(
                    "SELECT last_insert_rowid()"
                ).fetchone()[0]
                old_to_new_feature[rd["id"]] = new_feat_id
        else:
            old_to_new_feature = {}
        log.info("    [5/8] Features migrated: %d rows", len(old_to_new_feature))


        # ----------------------------------------------------------------
        # 4. Feature points (bulk) — chunked, with legacy→new column mapping
        #
        # New schema (bc5945b39d6c):
        #   feature_id, is_nucleus, seq, x_orig, y_orig, x_aligned, y_aligned
        # Legacy columns detected via PRAGMA table_info.
        # Mapping: x → x_orig, y → y_orig; is_nucleus/seq default to False/0
        # ----------------------------------------------------------------
        old_feat_ids = list(old_to_new_feature.keys()) if old_to_new_feature else []
        _CHUNK = 500  # Stay well under SQLite's 999-variable limit
        fp_total = 0
        if old_feat_ids:
            legacy_fp_cols = {
                row[1]
                for row in legacy_conn.execute("PRAGMA table_info(feature_points)").fetchall()
            }
            has_fp = bool(legacy_fp_cols)
            if has_fp:
                # Determine x/y column names in legacy
                x_col = "x_orig" if "x_orig" in legacy_fp_cols else "x"
                y_col = "y_orig" if "y_orig" in legacy_fp_cols else "y"
                is_nucleus_col = "is_nucleus" if "is_nucleus" in legacy_fp_cols else None
                seq_col = "seq" if "seq" in legacy_fp_cols else None

                for i in range(0, len(old_feat_ids), _CHUNK):
                    chunk = old_feat_ids[i : i + _CHUNK]
                    pp = ",".join("?" * len(chunk))
                    sel = f"feature_id, {x_col}, {y_col}"
                    if is_nucleus_col:
                        sel += f", {is_nucleus_col}"
                    if seq_col:
                        sel += f", {seq_col}"
                    fp_rows = legacy_conn.execute(
                        f"SELECT {sel} FROM feature_points WHERE feature_id IN ({pp})",
                        chunk,
                    ).fetchall()
                    rows_to_insert = []
                    for r in fp_rows:
                        feat_id = r[0]
                        x_v, y_v = r[1], r[2]
                        is_nuc = r[3] if is_nucleus_col else False
                        seq_v = r[4] if seq_col else 0
                        rows_to_insert.append((
                            old_to_new_feature[feat_id],
                            is_nuc, seq_v, x_v, y_v,
                        ))
                    proj_conn.executemany(
                        "INSERT INTO feature_points (feature_id, is_nucleus, seq, x_orig, y_orig) VALUES (?, ?, ?, ?, ?)",
                        rows_to_insert,
                    )
                    fp_total += len(fp_rows)
        log.info("    [6/8] Feature points migrated: %d rows", fp_total)

        # ----------------------------------------------------------------
        # 5. Feature measurements (bulk) — chunked
        #    New schema: feature_id, name, value (same as legacy)
        # ----------------------------------------------------------------
        fm_total = 0
        if old_feat_ids:
            _has_fm = legacy_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='feature_measurements'"
            ).fetchone()
            if _has_fm:
                for i in range(0, len(old_feat_ids), _CHUNK):
                    chunk = old_feat_ids[i : i + _CHUNK]
                    pp = ",".join("?" * len(chunk))
                    fm_rows = legacy_conn.execute(
                        f"SELECT feature_id, name, value FROM feature_measurements WHERE feature_id IN ({pp})",
                        chunk,
                    ).fetchall()
                    proj_conn.executemany(
                        "INSERT INTO feature_measurements (feature_id, name, value) VALUES (?, ?, ?)",
                        [(old_to_new_feature[r[0]], r[1], r[2]) for r in fm_rows],
                    )
                    fm_total += len(fm_rows)
        log.info("    [7/8] Feature measurements migrated: %d rows", fm_total)



        # ----------------------------------------------------------------
        # 6. Processing stats — introspect legacy columns dynamically
        #
        # New schema: id, project_id, tre_score, iou_score, avg_dice_coefficient
        # Legacy may also have: created_at, status, notes, etc.
        # We only INSERT columns that exist in the new schema.
        # ----------------------------------------------------------------
        new_stat_cols = {"tre_score", "iou_score", "avg_dice_coefficient"}
        legacy_stat_cols = {
            row[1]
            for row in legacy_conn.execute("PRAGMA table_info(processing_stats)").fetchall()
        }
        stat_shared = [c for c in ["tre_score", "iou_score", "avg_dice_coefficient"]
                       if c in legacy_stat_cols]
        # Build SELECT: only id + shared cols
        stat_sel = "id" + (", " + ", ".join(stat_shared) if stat_shared else "")
        stat_rows = legacy_conn.execute(
            f"SELECT {stat_sel} FROM processing_stats WHERE project_id = ?",
            (proj_id,),
        ).fetchall()

        old_to_new_stat: dict[int, int] = {}
        for st_row in stat_rows:
            old_stat_id = st_row[0]
            shared_vals = dict(zip(stat_shared, st_row[1:]))
            if stat_shared:
                ins_cols = ", ".join(["project_id"] + stat_shared)
                ins_ph = ", ".join(["?"] * (1 + len(stat_shared)))
                ins_vals = [new_proj_id] + [shared_vals[c] for c in stat_shared]
            else:
                ins_cols = "project_id"
                ins_ph = "?"
                ins_vals = [new_proj_id]
            proj_conn.execute(
                f"INSERT INTO processing_stats ({ins_cols}) VALUES ({ins_ph})",
                ins_vals,
            )
            new_stat_id = proj_conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            old_to_new_stat[old_stat_id] = new_stat_id

        # ----------------------------------------------------------------
        # 7. Processing stats WSI — introspect legacy columns dynamically
        # ----------------------------------------------------------------
        if old_to_new_stat:
            old_stat_ids = list(old_to_new_stat.keys())
            legacy_sw_cols = {
                row[1]
                for row in legacy_conn.execute("PRAGMA table_info(processing_stats_wsi)").fetchall()
            }
            # Required columns for new schema
            sw_new_required = ["processing_stat_id", "ref_wsi_id", "aligned_wsi_id", "alignment_type"]
            sw_opt = [c for c in ["processing_time", "tre_score", "iou_score", "dice_coefficient"]
                     if c in legacy_sw_cols]
            sw_available = [c for c in sw_new_required if c in legacy_sw_cols]

            if sw_available == sw_new_required:  # all required cols present
                sel_sw = ", ".join(sw_new_required + sw_opt)
                sp = ",".join("?" * len(old_stat_ids))
                sw_rows = legacy_conn.execute(
                    f"SELECT {sel_sw} FROM processing_stats_wsi WHERE processing_stat_id IN ({sp})",
                    old_stat_ids,
                ).fetchall()
                ins_sw_cols = ", ".join(sw_new_required + sw_opt)
                ins_sw_ph = ", ".join("?" * len(sw_new_required + sw_opt))
                for sw in sw_rows:
                    vals = list(sw)
                    vals[0] = old_to_new_stat[vals[0]]           # remap stat id
                    vals[1] = old_to_new_wsi.get(vals[1], vals[1])  # remap ref_wsi
                    vals[2] = old_to_new_wsi.get(vals[2], vals[2])  # remap al_wsi
                    proj_conn.execute(
                        f"INSERT INTO processing_stats_wsi ({ins_sw_cols}) VALUES ({ins_sw_ph})",
                        vals,
                    )
            else:
                log.warning("    processing_stats_wsi: required columns missing in legacy, skipping")

        # ----------------------------------------------------------------
        # 8. Class filters
        # ----------------------------------------------------------------
        # class_filters has no project_id — migrate all to every project
        # (they are user presets, project-scoped — duplicate is acceptable)
        cf_rows = legacy_conn.execute(
            "SELECT name, classes_json, last_used FROM class_filters"
        ).fetchall()
        proj_conn.executemany(
            "INSERT OR IGNORE INTO class_filters (name, classes_json, last_used) VALUES (?, ?, ?)",
            cf_rows,
        )

        proj_conn.execute("PRAGMA foreign_keys=ON")
        proj_conn.commit()
        # PRAGMA synchronous must be set OUTSIDE a transaction
        proj_conn.execute("PRAGMA synchronous=NORMAL")
        log.info("    [8/8] Committed — data copy complete")


    except Exception:
        proj_conn.rollback()
        proj_conn.close()
        raise

    proj_conn.close()

    # ----------------------------------------------------------------
    # Validate counts
    # ----------------------------------------------------------------
    _validate_integrity(legacy_conn, project_db_path, proj_id, old_to_new_wsi)

    # ----------------------------------------------------------------
    # Register in global DB
    # ----------------------------------------------------------------
    global_conn.execute(
        """INSERT INTO global_projects (guid, name, db_dir, created_at)
           VALUES (?, ?, ?, ?)""",
        (proj_guid, proj_name, db_dir_name, proj_created_at or datetime.utcnow().isoformat()),
    )

    log.info(
        "  → Project %r migrated successfully (guid=%s)", proj_name, proj_guid
    )


def _validate_integrity(
    legacy_conn: sqlite3.Connection,
    project_db_path: Path,
    legacy_proj_id: int,
    old_to_new_wsi: dict[int, int],
) -> None:
    """Assert migrated row counts match source data.

    Args:
        legacy_conn:     Connection to legacy wsi_align.db.
        project_db_path: Path to the newly created project DB.
        legacy_proj_id:  Project ID in the legacy DB.
        old_to_new_wsi:  Mapping of old WSI IDs to new ones.

    Raises:
        AssertionError: If counts do not match.
    """
    proj_conn = sqlite3.connect(project_db_path)

    legacy_wsi = legacy_conn.execute(
        "SELECT COUNT(*) FROM wsi_files WHERE project_id = ?", (legacy_proj_id,)
    ).fetchone()[0]
    new_wsi = proj_conn.execute("SELECT COUNT(*) FROM wsi_files").fetchone()[0]
    assert legacy_wsi == new_wsi, (
        f"WSI count mismatch for project {legacy_proj_id}: {legacy_wsi} != {new_wsi}"
    )

    if old_to_new_wsi:
        old_ids = list(old_to_new_wsi.keys())
        pp = ",".join("?" * len(old_ids))
        legacy_feat = legacy_conn.execute(
            f"SELECT COUNT(*) FROM features WHERE wsi_id IN ({pp})", old_ids
        ).fetchone()[0]
        new_feat = proj_conn.execute("SELECT COUNT(*) FROM features").fetchone()[0]
        assert legacy_feat == new_feat, (
            f"Feature count mismatch for project {legacy_proj_id}: {legacy_feat} != {new_feat}"
        )

    proj_conn.close()
    log.debug("Integrity validation passed for legacy project %d", legacy_proj_id)


def _create_global_db(data_dir: Path) -> sqlite3.Connection:
    """Bootstrap global.db schema and return an SQLite connection."""
    global_db_path = data_dir / "global.db"
    conn = sqlite3.connect(global_db_path)
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS global_projects (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            guid       TEXT    NOT NULL UNIQUE,
            name       TEXT    NOT NULL,
            db_dir     TEXT    NOT NULL UNIQUE,
            created_at TEXT    NOT NULL,
            last_opened TEXT
        );
        CREATE TABLE IF NOT EXISTS app_settings (
            key   TEXT PRIMARY KEY,
            value TEXT
        );
        """
    )
    conn.commit()
    log.info("global.db ready at %s", global_db_path)
    return conn


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def migrate() -> None:
    """Run the full migration."""
    if _check_already_migrated():
        log.info("Migration already completed (%s exists). Nothing to do.", MIGRATED_FLAG)
        return

    if not LEGACY_DB.exists():
        log.info("No legacy database found at %s. Nothing to migrate.", LEGACY_DB)
        return

    if _check_in_progress():
        log.warning(
            "Previous migration was interrupted (%s exists). "
            "Removing partial data/ and retrying...",
            MIGRATION_FLAG,
        )
        shutil.rmtree(DATA_DIR, ignore_errors=True)

    # Step 1: Backup
    backup_path = _backup_legacy_db()

    # Step 2: Create data dir + flag
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MIGRATION_FLAG.touch()
    log.info("Migration started (flag: %s)", MIGRATION_FLAG)

    try:
        # Step 3: Bootstrap global.db
        global_conn = _create_global_db(DATA_DIR)

        # Step 4: Migrate each project
        legacy_conn = sqlite3.connect(LEGACY_DB)
        projects = legacy_conn.execute(
            "SELECT id, name, description, qupath_project_link, export_template, created_at "
            "FROM projects ORDER BY id"
        ).fetchall()

        log.info("Found %d project(s) to migrate.", len(projects))

        for proj_row in projects:
            _migrate_project(legacy_conn, proj_row, DATA_DIR, global_conn)

        global_conn.commit()
        legacy_conn.close()
        global_conn.close()

        # Step 5: Write success manifest
        manifest = {
            "migrated_at": datetime.utcnow().isoformat(),
            "source": str(LEGACY_DB),
            "backup": str(backup_path),
            "projects_count": len(projects),
        }
        (DATA_DIR / "migration_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

        # Step 6: Mark as done
        MIGRATION_FLAG.unlink()
        MIGRATED_FLAG.touch()
        log.info("✅ Migration completed successfully!")

    except Exception as exc:
        log.error("❌ Migration failed: %s — rolling back data/", exc)
        try:
            shutil.rmtree(DATA_DIR, ignore_errors=True)
        except Exception:
            pass
        raise  # Let the caller handle it (e.g. log and continue)


if __name__ == "__main__":
    migrate()
