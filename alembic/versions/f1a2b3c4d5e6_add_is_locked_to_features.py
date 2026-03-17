"""add is_locked to features

Revision ID: f1a2b3c4d5e6
Revises: 01080a752e94
Create Date: 2026-02-19 22:15:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'f1a2b3c4d5e6'
down_revision = '01080a752e94'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('features', sa.Column('is_locked', sa.Boolean(), server_default=sa.text('0'), nullable=False))


def downgrade() -> None:
    op.drop_column('features', 'is_locked')
