from __future__ import annotations

import json
import sqlite3

from wsi_align_and_analyse.db.alembic_utils import upgrade_database


def _db_url(db_path) -> str:
    return f"sqlite:///{db_path}"


def _seed_project_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT INTO projects (id, name, status, version, is_deleted) VALUES (?, ?, ?, ?, ?)",
        (1, "Migration", "active", 1, 0),
    )
    conn.executemany(
        """
        INSERT INTO wsi_files (
            id, path, project_id, pos_x, pos_y, turn_degree, opacity, gamma,
            is_locked, m00, m01, m02, m10, m11, m12
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (1, "ref.svs", 1, 0.0, 0.0, 0.0, 1.0, 1.0, 0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            (2, "mov.svs", 1, 0.0, 0.0, 0.0, 1.0, 1.0, 0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        ],
    )


def test_pairwise_migration_backfills_landmarks_from_tps(tmp_path) -> None:
    db_path = tmp_path / "project.db"
    upgrade_database(_db_url(db_path), revision="a1b2c3d4e5f6")

    conn = sqlite3.connect(db_path)
    _seed_project_schema(conn)
    warp_data = json.dumps(
        {
            "src_pts": [[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]],
            "dst_pts": [[5.0, 10.0], [105.0, 10.0], [5.0, 110.0]],
            "regularization": 0.0,
            "source_resolution": 0.0,
        }
    )
    conn.execute(
        """
        INSERT INTO wsi_landmarks (id, wsi_id, ref_x, ref_y, mov_x, mov_y, order_idx)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (1, 2, 10.0, 20.0, 12.0, 22.0, 0),
    )
    conn.execute(
        """
        INSERT INTO wsi_tps_warp_fields (
            id, moving_wsi_id, ref_wsi_id, warp_data, n_landmarks, regularization
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (1, 2, 1, warp_data, 3, 0.0),
    )
    conn.commit()
    conn.close()

    upgrade_database(_db_url(db_path), revision="head")

    conn = sqlite3.connect(db_path)
    cols = {
        row[1] for row in conn.execute("PRAGMA table_info('wsi_landmarks')").fetchall()
    }
    assert "moving_wsi_id" in cols
    assert "ref_wsi_id" in cols
    assert "wsi_id" not in cols

    landmark_row = conn.execute(
        "SELECT moving_wsi_id, ref_wsi_id, order_idx FROM wsi_landmarks"
    ).fetchone()
    assert landmark_row == (2, 1, 0)
    pair_row = conn.execute(
        "SELECT moving_wsi_id, ref_wsi_id FROM wsi_tps_warp_fields"
    ).fetchone()
    assert pair_row == (2, 1)
    conn.close()


def test_pairwise_migration_backfills_landmarks_from_processing_stats(tmp_path) -> None:
    db_path = tmp_path / "project_stats.db"
    upgrade_database(_db_url(db_path), revision="a1b2c3d4e5f6")

    conn = sqlite3.connect(db_path)
    _seed_project_schema(conn)
    conn.execute(
        "INSERT INTO processing_stats (id, project_id) VALUES (?, ?)",
        (1, 1),
    )
    conn.execute(
        """
        INSERT INTO processing_stats_wsi (
            id, processing_stat_id, ref_wsi_id, aligned_wsi_id, alignment_type
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (1, 1, 1, 2, "Smart Landmark (TPS)"),
    )
    conn.execute(
        """
        INSERT INTO wsi_landmarks (id, wsi_id, ref_x, ref_y, mov_x, mov_y, order_idx)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (1, 2, 15.0, 25.0, 17.0, 27.0, 0),
    )
    conn.commit()
    conn.close()

    upgrade_database(_db_url(db_path), revision="head")

    conn = sqlite3.connect(db_path)
    landmark_row = conn.execute(
        "SELECT moving_wsi_id, ref_wsi_id FROM wsi_landmarks"
    ).fetchone()
    assert landmark_row == (2, 1)
    conn.close()


def test_head_revision_contains_selected_landmark_set_metrics_table(tmp_path) -> None:
    db_path = tmp_path / "project_metrics.db"
    upgrade_database(_db_url(db_path), revision="head")

    conn = sqlite3.connect(db_path)
    try:
        cols = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info('wsi_selected_landmark_set_metrics')"
            ).fetchall()
        }
    finally:
        conn.close()

    assert {
        "moving_wsi_id",
        "ref_wsi_id",
        "points_count",
        "tre_loo_mean",
        "tre_loo_p90",
        "mean_ncc",
        "inliers",
        "detector_name",
        "thumb_size",
        "stats_source",
    }.issubset(cols)
