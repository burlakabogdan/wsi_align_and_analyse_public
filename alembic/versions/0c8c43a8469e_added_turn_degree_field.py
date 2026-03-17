"""added_turn_degree_field

Revision ID: 0c8c43a8469e
Revises: 7387497ce8ed
Create Date: 2025-08-09 11:07:46.668749

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '0c8c43a8469e'
down_revision: Union[str, Sequence[str], None] = '7387497ce8ed'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table('wsi_files', schema=None) as batch_op:
        batch_op.add_column(
            sa.Column('turn_degree', sa.Float(), nullable=False, server_default=sa.text('0'))
        )

def downgrade() -> None:
    with op.batch_alter_table('wsi_files', schema=None) as batch_op:
        batch_op.drop_column('turn_degree')
