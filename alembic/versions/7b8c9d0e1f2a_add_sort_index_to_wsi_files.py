"""add sort_index to wsi_files

Revision ID: 7b8c9d0e1f2a
Revises: f9a0b1c2d3e4
Create Date: 2026-03-09 12:00:00.000000
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "7b8c9d0e1f2a"
down_revision: Union[str, Sequence[str], None] = "f9a0b1c2d3e4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("wsi_files", schema=None) as batch_op:
        batch_op.add_column(sa.Column("sort_index", sa.Integer(), nullable=False, server_default="0"))

    op.execute("UPDATE wsi_files SET sort_index = id")


def downgrade() -> None:
    with op.batch_alter_table("wsi_files", schema=None) as batch_op:
        batch_op.drop_column("sort_index")
