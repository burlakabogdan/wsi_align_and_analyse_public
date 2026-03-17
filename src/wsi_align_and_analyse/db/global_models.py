"""SQLAlchemy ORM models for the global registry database (data/global.db).

The global database stores only the project registry (GlobalProject) and
application-wide settings (AppSetting). All project-specific data lives in
per-project databases under data/project_<guid>/.

Usage:
    from wsi_align_and_analyse.db.global_models import GlobalBase, GlobalProject, AppSetting
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, String, Text, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class GlobalBase(DeclarativeBase):
    """Declarative base for the global database only.

    Kept separate from the project-DB ``Base`` so that
    ``GlobalBase.metadata.create_all()`` does not touch project tables and
    vice-versa.
    """


class GlobalProject(GlobalBase):
    """Registry entry for a single project stored in the global database.

    One row per project. Points to the project's own SQLite file via
    ``db_dir`` (the name of the subdirectory under ``data/``).

    Columns:
        id         – Auto-increment surrogate PK (local to this installation).
        guid       – UUID4 string; unique across installations and used as the
                     subdirectory / filename identifier.
        name       – Human-readable project name.
        db_dir     – Name of the project's subdirectory, e.g. ``project_<guid>``.
                     The actual DB file is at ``data/<db_dir>/<db_dir>.db``.
        created_at – UTC timestamp when the project was first created.
        last_opened – UTC timestamp of the last open_project() call (nullable).
    """

    __tablename__ = "global_projects"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    guid: Mapped[str] = mapped_column(String(36), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    db_dir: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )
    last_opened: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    @property
    def db_path_relative(self) -> str:
        """Return the relative path to the project DB file.

        Example: ``project_abc123/project_abc123.db``
        """
        return f"{self.db_dir}/{self.db_dir}.db"

    def __repr__(self) -> str:  # pragma: no cover
        return f"<GlobalProject id={self.id} guid={self.guid!r} name={self.name!r}>"


class AppSetting(GlobalBase):
    """Key-value store for application-wide settings.

    Intended for future use (e.g. UI preferences that are not project-specific).

    Columns:
        key   – Unique setting identifier (e.g. ``"theme"``, ``"language"``).
        value – JSON-encoded string value.
    """

    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String, primary_key=True)
    value: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<AppSetting key={self.key!r} value={self.value!r}>"
