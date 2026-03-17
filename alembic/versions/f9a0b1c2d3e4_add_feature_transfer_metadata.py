"""add feature transfer metadata

Revision ID: f9a0b1c2d3e4
Revises: e7f8a9b0c1d2
Create Date: 2026-03-05 14:10:00.000000
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "f9a0b1c2d3e4"
down_revision: Union[str, Sequence[str], None] = "e7f8a9b0c1d2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("features", schema=None) as batch_op:
        batch_op.add_column(sa.Column("transfer_id", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("transfer_method", sa.String(length=32), nullable=True))
        batch_op.create_index(
            "ix_features_wsi_id_transfer_id",
            ["wsi_id", "transfer_id"],
            unique=False,
        )
        batch_op.create_index(
            "ix_features_transfer_lookup",
            [
                "wsi_id",
                "is_transferred",
                "transferred_from_wsi_id",
                "transfer_method",
                "guid_qupath",
            ],
            unique=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("features", schema=None) as batch_op:
        batch_op.drop_index("ix_features_transfer_lookup")
        batch_op.drop_index("ix_features_wsi_id_transfer_id")
        batch_op.drop_column("transfer_method")
        batch_op.drop_column("transfer_id")
