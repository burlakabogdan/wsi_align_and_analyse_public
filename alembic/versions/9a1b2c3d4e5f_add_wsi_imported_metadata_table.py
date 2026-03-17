"""add wsi imported metadata table

Revision ID: 9a1b2c3d4e5f
Revises: 7b8c9d0e1f2a
Create Date: 2026-03-10 14:30:00.000000
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "9a1b2c3d4e5f"
down_revision: Union[str, Sequence[str], None] = "7b8c9d0e1f2a"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "wsi_imported_metadata",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("wsi_id", sa.Integer(), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("width", sa.Integer(), nullable=True),
        sa.Column("height", sa.Integer(), nullable=True),
        sa.Column("pixel_size_x", sa.Float(), nullable=True),
        sa.Column("pixel_size_y", sa.Float(), nullable=True),
        sa.Column("objective_magnification", sa.Float(), nullable=True),
        sa.Column("level_downsamples_json", sa.Text(), nullable=True),
        sa.Column("preferred_tile_width", sa.Integer(), nullable=True),
        sa.Column("preferred_tile_height", sa.Integer(), nullable=True),
        sa.Column("raw_metadata_json", sa.Text(), nullable=True),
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
        sa.ForeignKeyConstraint(["wsi_id"], ["wsi_files.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("wsi_id", name="uq_wsi_imported_metadata_wsi"),
    )
    with op.batch_alter_table("wsi_imported_metadata", schema=None) as batch_op:
        batch_op.create_index(
            "ix_wsi_imported_metadata_wsi_source",
            ["wsi_id", "source_type"],
            unique=False,
        )


def downgrade() -> None:
    op.drop_table("wsi_imported_metadata")
