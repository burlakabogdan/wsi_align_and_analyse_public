"""WSI Align and Analyse package.

Provides tools for registering and analysing Whole Slide Images.
"""

# import logging, traceback

# def _noop_basic_config(*_a, **_kw):
#     # опціонально відлагоджуємо, хто намагався збити конфіг
#     logging.getLogger().debug(
#         "Ignored stray basicConfig from:\n%s",
#         "".join(traceback.format_stack(limit=3)),
#     )


import logging.config   
from .logging_config import configure_logging
from .sentry_integration import init_sentry

# Import wsi (and thus slideio) BEFORE configuring logging (which imports PyQt6)
# to avoid DLL conflicts between slideio and PyQt6.
from .wsi import WSIMetadata, WSIImporter  # noqa: E402

configure_logging()

# Optional Sentry error tracking (no-op when not configured)
# init_sentry()

__all__ = [
    # Submodules will be added here as they are implemented
    "db",
    "wsi",
]

from .__version__ import __version__

# Setup logging before importing submodules
# from wsi_align_and_analyse.logging import setup_logging
# setup_logging(debug=True)      # send ERROR/DEBUG to console

# Expose key classes at package root for convenience, if available
try:
    from .db import DatabaseManager, initialize_database  # type: ignore
except (ModuleNotFoundError, ImportError):
    # Provide graceful fallback if DB layer not yet implemented
    DatabaseManager = None  # type: ignore[var-annotated]
    initialize_database = None  # type: ignore[var-annotated]

__all__.extend([
    "DatabaseManager",
    "initialize_database",
    "WSIMetadata",
    "WSIImporter",
])
