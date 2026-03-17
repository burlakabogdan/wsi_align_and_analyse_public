"""add_wsi_tps_warp_fields_table

Revision ID: a1b2c3d4e5f6
Revises: 8d3c5a7b015c
Create Date: 2026-02-26 23:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a1b2c3d4e5f6'
down_revision: Union[str, Sequence[str], None] = '8d3c5a7b015c'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'wsi_tps_warp_fields',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('moving_wsi_id', sa.Integer(), nullable=False),
        sa.Column('ref_wsi_id', sa.Integer(), nullable=False),
        sa.Column('warp_data', sa.Text(), nullable=False),
        sa.Column('n_landmarks', sa.Integer(), nullable=False),
        sa.Column('regularization', sa.Float(), nullable=False),
        sa.Column('created_at', sa.DateTime(), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
        sa.Column('updated_at', sa.DateTime(), server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
        sa.ForeignKeyConstraint(['moving_wsi_id'], ['wsi_files.id'], ),
        sa.ForeignKeyConstraint(['ref_wsi_id'], ['wsi_files.id'], ),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('moving_wsi_id'),
    )
    with op.batch_alter_table('wsi_tps_warp_fields', schema=None) as batch_op:
        batch_op.create_index('ix_wsi_tps_warp_fields_moving_wsi_id', ['moving_wsi_id'], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table('wsi_tps_warp_fields', schema=None) as batch_op:
        batch_op.drop_index('ix_wsi_tps_warp_fields_moving_wsi_id')

    op.drop_table('wsi_tps_warp_fields')
