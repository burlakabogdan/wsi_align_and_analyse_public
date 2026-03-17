"""Legacy single-database session module.

This module is DEPRECATED. The application now uses
``DatabaseManager`` (multi-database architecture in ``db/database_manager.py``).

The engine and ``SessionLocal`` are no longer created at module level to
prevent the legacy ``wsi_align.db`` file from being auto-created on startup.

For CLI / migration scripts that still need a legacy session, create your
own engine explicitly:

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    engine = create_engine("sqlite:///wsi_align.db")
    SessionLocal = sessionmaker(bind=engine)
"""

# Legacy constant kept for references in migration scripts.
DATABASE_URL = "sqlite:///wsi_align.db"


# Lazy stubs so that `from .session import SessionLocal, init_db` still
# resolves without creating a real engine.

class _LegacySessionLocal:  # noqa: N801
    """Stub that raises a clear error if accidentally used."""
    def __call__(self, *a, **kw):  # noqa: ANN001, ANN002, ANN003
        raise RuntimeError(
            "SessionLocal (legacy) is disabled. "
            "Use DatabaseManager.project_session instead."
        )


SessionLocal = _LegacySessionLocal()


def init_db() -> None:  # noqa: D401
    """No-op stub kept for import compatibility."""