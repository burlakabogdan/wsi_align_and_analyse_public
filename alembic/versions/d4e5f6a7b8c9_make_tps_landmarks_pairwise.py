"""make_tps_landmarks_pairwise

Revision ID: d4e5f6a7b8c9
Revises: c3f4d5e6a7b8
Create Date: 2026-02-28 12:30:00.000000

"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy import text


# revision identifiers, used by Alembic.
revision: str = "d4e5f6a7b8c9"
down_revision: Union[str, Sequence[str], None] = "c3f4d5e6a7b8"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


_TPS_ALIGNMENT_TYPE = "Smart Landmark (TPS)"


def _create_pairwise_landmarks_table(table_name: str) -> None:
    op.create_table(
        table_name,
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("moving_wsi_id", sa.Integer(), nullable=False),
        sa.Column("ref_wsi_id", sa.Integer(), nullable=True),
        sa.Column("ref_x", sa.Float(), nullable=False),
        sa.Column("ref_y", sa.Float(), nullable=False),
        sa.Column("mov_x", sa.Float(), nullable=False),
        sa.Column("mov_y", sa.Float(), nullable=False),
        sa.Column("order_idx", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["moving_wsi_id"], ["wsi_files.id"]),
        sa.ForeignKeyConstraint(["ref_wsi_id"], ["wsi_files.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table(table_name, schema=None) as batch_op:
        batch_op.create_index(
            f"ix_{table_name}_moving_ref",
            ["moving_wsi_id", "ref_wsi_id"],
            unique=False,
        )
        batch_op.create_index(
            f"ix_{table_name}_moving_ref_order",
            ["moving_wsi_id", "ref_wsi_id", "order_idx"],
            unique=False,
        )


def _create_pairwise_tps_table(table_name: str) -> None:
    op.create_table(
        table_name,
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("moving_wsi_id", sa.Integer(), nullable=False),
        sa.Column("ref_wsi_id", sa.Integer(), nullable=False),
        sa.Column("warp_data", sa.Text(), nullable=False),
        sa.Column("n_landmarks", sa.Integer(), nullable=False),
        sa.Column("regularization", sa.Float(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["moving_wsi_id"], ["wsi_files.id"]),
        sa.ForeignKeyConstraint(["ref_wsi_id"], ["wsi_files.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("moving_wsi_id", "ref_wsi_id", name=f"uq_{table_name}_pair"),
    )
    with op.batch_alter_table(table_name, schema=None) as batch_op:
        batch_op.create_index(
            f"ix_{table_name}_moving_ref",
            ["moving_wsi_id", "ref_wsi_id"],
            unique=False,
        )


def upgrade() -> None:
    bind = op.get_bind()

    _create_pairwise_landmarks_table("wsi_landmarks_pairwise")
    _create_pairwise_tps_table("wsi_tps_warp_fields_pairwise")

    bind.execute(
        text(
            """
            INSERT INTO wsi_tps_warp_fields_pairwise (
                id, moving_wsi_id, ref_wsi_id, warp_data,
                n_landmarks, regularization, created_at, updated_at
            )
            SELECT
                id, moving_wsi_id, ref_wsi_id, warp_data,
                n_landmarks, regularization, created_at, updated_at
            FROM wsi_tps_warp_fields
            """
        )
    )

    bind.execute(
        text(
            f"""
            INSERT INTO wsi_landmarks_pairwise (
                id, moving_wsi_id, ref_wsi_id, ref_x, ref_y, mov_x, mov_y, order_idx, created_at
            )
            SELECT
                l.id,
                l.wsi_id AS moving_wsi_id,
                COALESCE(
                    (
                        SELECT t.ref_wsi_id
                        FROM wsi_tps_warp_fields AS t
                        WHERE t.moving_wsi_id = l.wsi_id
                        ORDER BY t.id DESC
                        LIMIT 1
                    ),
                    (
                        SELECT s.ref_wsi_id
                        FROM processing_stats_wsi AS s
                        WHERE s.aligned_wsi_id = l.wsi_id
                          AND s.alignment_type = :alignment_type
                        ORDER BY s.processing_stat_id DESC, s.id DESC
                        LIMIT 1
                    )
                ) AS ref_wsi_id,
                l.ref_x,
                l.ref_y,
                l.mov_x,
                l.mov_y,
                l.order_idx,
                l.created_at
            FROM wsi_landmarks AS l
            """
        ),
        {"alignment_type": _TPS_ALIGNMENT_TYPE},
    )

    unresolved = bind.execute(
        text("SELECT COUNT(*) FROM wsi_landmarks_pairwise WHERE ref_wsi_id IS NULL")
    ).scalar_one()
    if unresolved:
        raise RuntimeError(
            "Failed to backfill ref_wsi_id for one or more legacy wsi_landmarks rows. "
            "Repair the project DB or re-save the Smart Landmark alignment before retrying."
        )

    op.drop_table("wsi_landmarks")
    op.drop_table("wsi_tps_warp_fields")
    op.rename_table("wsi_landmarks_pairwise", "wsi_landmarks")
    op.rename_table("wsi_tps_warp_fields_pairwise", "wsi_tps_warp_fields")

    with op.batch_alter_table("wsi_landmarks", schema=None) as batch_op:
        batch_op.alter_column("ref_wsi_id", existing_type=sa.Integer(), nullable=False)


def downgrade() -> None:
    bind = op.get_bind()

    op.create_table(
        "wsi_landmarks_legacy",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("wsi_id", sa.Integer(), nullable=False),
        sa.Column("ref_x", sa.Float(), nullable=False),
        sa.Column("ref_y", sa.Float(), nullable=False),
        sa.Column("mov_x", sa.Float(), nullable=False),
        sa.Column("mov_y", sa.Float(), nullable=False),
        sa.Column("order_idx", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["wsi_id"], ["wsi_files.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("wsi_landmarks_legacy", schema=None) as batch_op:
        batch_op.create_index("ix_wsi_landmarks_wsi_id", ["wsi_id"], unique=False)
        batch_op.create_index(
            "ix_wsi_landmarks_wsi_id_order",
            ["wsi_id", "order_idx"],
            unique=False,
        )

    op.create_table(
        "wsi_tps_warp_fields_legacy",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("moving_wsi_id", sa.Integer(), nullable=False),
        sa.Column("ref_wsi_id", sa.Integer(), nullable=False),
        sa.Column("warp_data", sa.Text(), nullable=False),
        sa.Column("n_landmarks", sa.Integer(), nullable=False),
        sa.Column("regularization", sa.Float(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["moving_wsi_id"], ["wsi_files.id"]),
        sa.ForeignKeyConstraint(["ref_wsi_id"], ["wsi_files.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("moving_wsi_id"),
    )
    with op.batch_alter_table("wsi_tps_warp_fields_legacy", schema=None) as batch_op:
        batch_op.create_index(
            "ix_wsi_tps_warp_fields_moving_wsi_id",
            ["moving_wsi_id"],
            unique=False,
        )

    bind.execute(
        text(
            """
            INSERT INTO wsi_landmarks_legacy (
                id, wsi_id, ref_x, ref_y, mov_x, mov_y, order_idx, created_at
            )
            SELECT
                id, moving_wsi_id, ref_x, ref_y, mov_x, mov_y, order_idx, created_at
            FROM wsi_landmarks
            """
        )
    )
    bind.execute(
        text(
            """
            INSERT INTO wsi_tps_warp_fields_legacy (
                id, moving_wsi_id, ref_wsi_id, warp_data,
                n_landmarks, regularization, created_at, updated_at
            )
            SELECT
                id, moving_wsi_id, ref_wsi_id, warp_data,
                n_landmarks, regularization, created_at, updated_at
            FROM wsi_tps_warp_fields
            GROUP BY moving_wsi_id
            """
        )
    )

    op.drop_table("wsi_landmarks")
    op.drop_table("wsi_tps_warp_fields")
    op.rename_table("wsi_landmarks_legacy", "wsi_landmarks")
    op.rename_table("wsi_tps_warp_fields_legacy", "wsi_tps_warp_fields")
