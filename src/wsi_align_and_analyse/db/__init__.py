"""Database package for WSI Align and Analyse."""

# NOTE: session.py (legacy single-DB) intentionally NOT imported here —
# it creates create_engine('sqlite:///wsi_align.db') at module level which
# would create wsi_align.db on every app start.
from .database_manager import DatabaseManager
from .global_models import GlobalProject, AppSetting
from .crud import (
    get_wsi_files_by_project,
    update_wsi_position,
    update_wsi_lock_status,
)

__all__ = [
    # Multi-DB architecture
    "DatabaseManager",
    "GlobalProject",
    "AppSetting",
    # CRUD helpers
    "get_wsi_files_by_project",
    "update_wsi_position",
    "update_wsi_lock_status",
]
