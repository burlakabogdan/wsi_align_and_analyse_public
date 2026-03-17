"""Service layer for importing a QuPath project (.qpproj) into database.

This isolates all DB writes from GUI code.  Usage:

    from .import_qupath import import_qupath_project
    import_qupath_project(Path("/path/to/proj.qpproj"), session)

It returns the created Project instance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
from datetime import datetime

from sqlalchemy.orm import Session

# Legacy lightweight parser (annotations/detections only)
# retained for backward-compat projects
from .qupath_parser_full import parse_qupath_project
from ..db.models import Project, WsiFile
from ..db.session import SessionLocal
# from ..logging import get_logger, setup_logging
import logging
 
# setup_logging(debug=True)
log = logging.getLogger(__name__)

__all__: Sequence[str] = ("import_qupath_project",)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def import_qupath_project(project_path: Path, session: Session | None = None) -> Project | None:
    """Import a QuPath project, persisting entries & detections.

    Parameters
    ----------
    project_path : Path
        Path to *.qpproj* (or directory) of a QuPath project.
    session : Session | None, optional
        Existing SQLAlchemy session; if *None* a temporary one will be opened.

    Returns
    -------
    Project | None
        The created *Project* ORM instance, or *None* on failure.
    """

    own_session = False
    if session is None:
        session = SessionLocal()
        own_session = True

    log.debug("import_qupath_project: reading %s", project_path)
    log.debug("ATTACH", progress)

    try:
        entries = parse_qupath_project(project_path)
        if not entries:
            log.warning("No images parsed from project – aborting import")
            return None

        qp_proj = Project(
            name=project_path.stem,
            created_at=datetime.utcnow(),
            qupath_project_link=str(project_path.resolve()),
        )
        session.add(qp_proj)
        session.flush()  # assign id for FK

        for e in entries:
            wsi = WsiFile(path=e["uri"], project=qp_proj)
            session.add(wsi)
            session.flush()

        session.commit()
        log.info("Imported QuPath project '%s' with %d slides", qp_proj.name, len(entries))
        
        return qp_proj

    except Exception:
        session.rollback()
        log.exception("Failed to import QuPath project: %s", project_path)
        return None

    finally:
        if own_session:
            session.close()
