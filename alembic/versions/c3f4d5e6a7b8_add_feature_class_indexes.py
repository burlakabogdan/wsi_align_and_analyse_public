"""add feature class indexes

Revision ID: c3f4d5e6a7b8
Revises: a1b2c3d4e5f6
Create Date: 2026-02-28 00:00:00.000000
"""

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "c3f4d5e6a7b8"
down_revision = "a1b2c3d4e5f6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("features", schema=None) as batch_op:
        batch_op.create_index(
            "ix_features_wsi_id_class_name",
            ["wsi_id", "class_name"],
            unique=False,
        )
        batch_op.create_index(
            "ix_features_wsi_id_exported_class_name",
            ["wsi_id", "exported_class_name"],
            unique=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("features", schema=None) as batch_op:
        batch_op.drop_index("ix_features_wsi_id_exported_class_name")
        batch_op.drop_index("ix_features_wsi_id_class_name")
