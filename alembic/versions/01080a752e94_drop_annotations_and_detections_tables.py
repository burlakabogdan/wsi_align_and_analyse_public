"""drop_annotations_and_detections_tables

Revision ID: 01080a752e94
Revises: 2d62db92f2fd
Create Date: 2025-11-28 19:26:44.330657

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '01080a752e94'
down_revision: Union[str, Sequence[str], None] = '2d62db92f2fd'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Drop old tables that were replaced by the unified 'features' table
    # These tables are no longer used after the refactoring
    op.execute('DROP TABLE IF EXISTS detections')
    op.execute('DROP TABLE IF EXISTS annotations')


def downgrade() -> None:
    # Cannot restore dropped tables - this migration is irreversible
    # If you need to restore, use a database backup
    pass
