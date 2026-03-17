"""Helpers for running Alembic migrations against application databases."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from alembic import command
from alembic.config import Config


_REPO_ROOT = Path(__file__).resolve().parents[3]
_ALEMBIC_INI = _REPO_ROOT / "alembic.ini"
_ALEMBIC_SCRIPT = _REPO_ROOT / "alembic"


def build_alembic_config(db_url: Optional[str] = None) -> Config:
    """Build an Alembic config with repo-root-relative paths.

    This keeps migrations independent from the current working directory.
    """
    cfg = Config(str(_ALEMBIC_INI))
    cfg.set_main_option("script_location", str(_ALEMBIC_SCRIPT))
    if db_url is not None:
        cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


def upgrade_database(
    db_url: Optional[str] = None,
    *,
    revision: str = "head",
    connectable=None,
) -> None:
    """Run ``alembic upgrade`` for the given database."""
    cfg = build_alembic_config(db_url)
    if connectable is not None:
        cfg.attributes["connectable"] = connectable
    command.upgrade(cfg, revision)


def downgrade_database(
    db_url: Optional[str] = None,
    *,
    revision: str,
    connectable=None,
) -> None:
    """Run ``alembic downgrade`` for the given database."""
    cfg = build_alembic_config(db_url)
    if connectable is not None:
        cfg.attributes["connectable"] = connectable
    command.downgrade(cfg, revision)
