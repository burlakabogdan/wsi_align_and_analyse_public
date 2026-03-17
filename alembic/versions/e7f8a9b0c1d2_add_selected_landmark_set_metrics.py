"""add selected landmark set metrics

Revision ID: e7f8a9b0c1d2
Revises: d4e5f6a7b8c9
Create Date: 2026-03-04 11:40:00.000000

"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "e7f8a9b0c1d2"
down_revision: Union[str, Sequence[str], None] = "d4e5f6a7b8c9"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "wsi_selected_landmark_set_metrics",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("moving_wsi_id", sa.Integer(), nullable=False),
        sa.Column("ref_wsi_id", sa.Integer(), nullable=False),
        sa.Column("set_name", sa.String(length=64), nullable=True),
        sa.Column("points_count", sa.Integer(), nullable=False),
        sa.Column("tre_loo_mean", sa.Float(), nullable=True),
        sa.Column("tre_loo_p90", sa.Float(), nullable=True),
        sa.Column("mean_ncc", sa.Float(), nullable=True),
        sa.Column("inliers", sa.Integer(), nullable=True),
        sa.Column("detector_name", sa.String(length=64), nullable=False),
        sa.Column("thumb_size", sa.Integer(), nullable=True),
        sa.Column("stats_source", sa.String(length=32), nullable=False),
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
        sa.UniqueConstraint(
            "moving_wsi_id",
            "ref_wsi_id",
            name="uq_wsi_selected_landmark_set_metrics_pair",
        ),
    )
    with op.batch_alter_table("wsi_selected_landmark_set_metrics", schema=None) as batch_op:
        batch_op.create_index(
            "ix_wsi_selected_landmark_set_metrics_moving_ref",
            ["moving_wsi_id", "ref_wsi_id"],
            unique=False,
        )


def downgrade() -> None:
    op.drop_table("wsi_selected_landmark_set_metrics")
