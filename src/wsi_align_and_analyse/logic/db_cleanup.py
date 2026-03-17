"""Database cleanup utilities executed on application shutdown.

NOTE: This module was written for the legacy single-file database
(``wsi_align.db``).  Since migration to the multi-database architecture
(``data/global.db`` + per-project DBs managed by ``DatabaseManager``),
the functions below are **no-ops**.  Journal mode and VACUUM are handled
per-project inside ``DatabaseManager.close_project()`` / ``close_all()``.
"""

import logging

log = logging.getLogger(__name__)


def reset_sqlite_journal_mode() -> None:
    """No-op: journal mode is managed by DatabaseManager for each project DB."""
    log.debug("reset_sqlite_journal_mode: skipped (legacy single-DB removed)")


def compact_database() -> None:
    """No-op: use DatabaseManager.compact() per project DB instead."""
    log.debug("compact_database: skipped (legacy single-DB removed)")
