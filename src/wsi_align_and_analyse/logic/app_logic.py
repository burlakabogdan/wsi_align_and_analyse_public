import os

from alembic.config import Config
from alembic import command
from ..db.session import DATABASE_URL

# from ..logging import get_logger
import logging
 
# setup_logging(debug=True)
log = logging.getLogger(__name__)

def initialize_database():
    """Check if the database exists, and if not, create it and run migrations."""
    # Assumes DATABASE_URL is like 'sqlite:///path/to/database.db'
    db_path_str = DATABASE_URL.split("///", 1)[1]
    db_path = os.path.abspath(db_path_str)

    # Ensure the parent directory exists before attempting upgrade/creation
    db_dir = os.path.dirname(db_path)
    if not os.path.exists(db_dir):
        os.makedirs(db_dir, exist_ok=True)

    if not os.path.exists(db_path):
        log.info("Database not found at %s – it will be created.", db_path)

    # Always run Alembic migrations to ensure schema is current. This is safe:
    # Alembic skips migrations that have already been applied.
    try:
        alembic_cfg = Config("alembic.ini")
        command.upgrade(alembic_cfg, "head")
        log.info("Database schema is up-to-date.")
    except Exception as exc:
        log.error("Failed to apply Alembic migrations: %s", exc, exc_info=True)
