"""QuPath project / GeoJSON import and GeoJSON export helpers.

Extracted from ProjectManager to keep that class focused on project-level
orchestration.  All methods here operate on a single SQLAlchemy Session
that is injected at construction time, plus a reference to the owning
ProjectManager for project-creation calls.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional
from urllib.parse import unquote, urlparse

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ..db.models import Feature, Project, WsiFile
from .export_service_geojson import ExportService
from .geojson_guard import LossMode
from .progress import ProgressReporter
from .qupath_parser_full import import_geojson as _import_geojson_full
from .qupath_parser_full import parse_qupath_project
from .wsi_metadata import upsert_imported_wsi_metadata

if TYPE_CHECKING:
    pass

log = logging.getLogger(__name__)


class ImportExportService:
    """Handles QuPath project import, per-WSI GeoJSON import and GeoJSON export."""

    def __init__(self, session: Session, project_manager) -> None:
        """
        Parameters
        ----------
        session:
            Active SQLAlchemy session for the current project DB.
        project_manager:
            Owning ProjectManager – needed only for ``create_project`` and
            ``_db_manager`` access during import.
        """
        self._db = session
        self._pm = project_manager

    # ------------------------------------------------------------------
    # QuPath project import
    # ------------------------------------------------------------------

    def import_qupath_project(
        self,
        project_path: Path,
        progress: Optional[ProgressReporter] = None,
        *,
        allowed_classes: Optional[set[str]] = None,
        import_features: bool = True,
    ) -> Optional[Project]:
        """Import a QuPath project, creating a new project and adding WSI files.

        Parameters
        ----------
        project_path:
            Path to the *.qpproj* file.
        progress:
            Optional progress reporter (0–100 %).
        allowed_classes:
            Restrict import to these classes (default: all).
        """
        image_entries = [
            img
            for img in parse_qupath_project(
                project_path,
                include_geojson_data=import_features,
            )
            if img.get("uri")
        ]
        if not image_entries:
            log.error("No images with valid URI in %s", project_path)
            return None

        project_name = project_path.stem
        start_time = time.perf_counter()
        if progress:
            progress.set_progress(0, f"Creating project '{project_name}' …")

        new_project = self._pm.create_project(name=project_name)
        if not new_project:
            return None

        db = self._pm.db
        if db is None:
            log.error("Project session is not available after create_project(%s)", project_name)
            cleanup_guid = getattr(self._pm._db_manager, "current_project_guid", None)
            if cleanup_guid:
                try:
                    self._pm._db_manager.close_project()
                    self._pm._db_manager.delete_project(cleanup_guid)
                except Exception:
                    log.warning("Failed to cleanup project after missing session", exc_info=True)
            return None
        self._db = db

        new_project.qupath_project_link = str(project_path.resolve())
        db.flush()

        try:
            total_imgs = len(image_entries)
            log.debug("Importing %d images from QuPath project %s", total_imgs, project_path)
            next_sort_index = 0

            for idx, img in enumerate(image_entries, start=1):
                if progress and not progress.active:
                    raise RuntimeError("Import cancelled by user")

                uri_path = self._uri_to_path(img["uri"])
                wsi_path_str = str(uri_path.resolve())

                if self._db.query(WsiFile).filter_by(
                    path=wsi_path_str, project_id=new_project.id
                ).first():
                    log.warning(
                        "Skipping duplicate WSI path %d/%d: %s",
                        idx, total_imgs, uri_path.name,
                    )
                    continue

                wsi_file = WsiFile(
                    path=wsi_path_str,
                    project_id=new_project.id,
                    sort_index=next_sort_index,
                )
                db.add(wsi_file)
                db.flush()
                try:
                    upsert_imported_wsi_metadata(
                        db,
                        wsi_id=int(wsi_file.id),
                        image_entry=img.get("image_entry") or img,
                        source_type="qpproj",
                    )
                    db.flush()
                except Exception:
                    log.warning(
                        "Failed to cache imported metadata for %s",
                        uri_path.name,
                        exc_info=True,
                    )
                next_sort_index += 1

                if import_features:
                    qpproj_root = Path(project_path).parent
                    geojson_path = self._find_geojson(qpproj_root, uri_path)
                    if geojson_path:
                        try:
                            _import_geojson_full(
                                geojson_path,
                                wsi_file.id,
                                session=db,
                                allowed_classes=allowed_classes,
                                progress_cb=progress.set_progress if progress else None,
                                pct_start=int((idx - 1) / total_imgs * 100),
                                pct_span=int(100 / total_imgs),
                                cancel_flag=(lambda: not progress.active) if progress else None,
                                loss_mode="soft" if allowed_classes else "strict",
                            )
                            log.debug("Imported features from %s", geojson_path.name)
                        except Exception as exc:
                            log.warning(
                                "Failed to import features from %s for %s – continuing. Error: %s",
                                geojson_path, uri_path.name, exc,
                            )
                    else:
                        log.debug("No GeoJSON found for %s", uri_path.name)

                log.debug("Prepared WSI '%s'", uri_path.name)

                if progress:
                    pct = int(idx / total_imgs * 100 * 0.9)
                    elapsed = time.perf_counter() - start_time
                    if pct > 0:
                        eta = elapsed / pct * (100 - pct)
                        mm, ss = divmod(int(eta), 60)
                        eta_txt = f"ETA {mm:02d}:{ss:02d}"
                    else:
                        eta_txt = "ETA …"
                    progress.set_progress(pct, f"Імпорт {idx}/{total_imgs} ({pct}% – {eta_txt})")

            log.debug("Committing session …")
            _t0 = time.perf_counter()
            try:
                db.commit()
            except Exception as exc:
                log.error("commit raised: %r", exc)
                import traceback; traceback.print_exc()
                raise
            else:
                log.debug("Commit OK in %.2fs", time.perf_counter() - _t0)

            if progress:
                progress.set_progress(90, "Saving to database …")

            if progress and progress.active:
                progress.finish("Done")

            log.info(
                "Successfully imported QuPath project '%s' with %d images.",
                project_name, len(image_entries),
            )
            return new_project

        except SQLAlchemyError:
            self._rollback_and_cleanup()
            log.error("DB error while importing QuPath project %s", project_name, exc_info=True)
            return None
        except Exception as exc:
            self._rollback_and_cleanup()
            log.error("Unexpected error during import: %r", exc)
            import traceback, sys
            traceback.print_exc()
            return None

    # ------------------------------------------------------------------
    # Per-WSI GeoJSON import
    # ------------------------------------------------------------------

    def import_geojson_for_wsi(
        self,
        wsi_id: int,
        geojson_path: Path,
        *,
        progress: Optional[ProgressReporter] = None,
        allowed_classes: Optional[set[str]] = None,
        loss_mode: LossMode = "strict",
    ) -> bool:
        """Replace existing features for *wsi_id* with contents of *geojson_path*.

        Returns True on success, False on any exception (already logged).
        Caller must ensure user confirmation before invoking.
        """
        try:
            self._db.query(Feature).filter(Feature.wsi_id == wsi_id).delete(
                synchronize_session=False
            )

            audit = _import_geojson_full(
                Path(geojson_path),
                wsi_id,
                session=self._db,
                allowed_classes=allowed_classes,
                progress_cb=(progress.set_progress if progress else None),
                cancel_flag=(lambda: not progress.active) if progress else None,
                commit_batches=False,
                loss_mode=loss_mode,
            )
            self._db.commit()

            cache_manager = getattr(self._pm, "feature_cache_manager", None)
            if cache_manager is not None:
                cache_manager.invalidate_wsi(wsi_id)
                log.info("Invalidated feature cache for WSI %s after GeoJSON import", wsi_id)

            log.info("[Import audit] WSI=%s %s", wsi_id, audit)
            if progress:
                progress.finish("Imported")
            return True
        except Exception:
            self._db.rollback()
            log.exception("import_geojson_for_wsi failed for WSI %s from %s", wsi_id, geojson_path)
            return False

    # ------------------------------------------------------------------
    # GeoJSON export
    # ------------------------------------------------------------------

    def export_geojson(self, wsi_id: int, *, loss_mode: LossMode = "strict") -> Optional[Path]:
        """Export annotations & positive detections of *wsi_id* to GeoJSON.

        Locates the parent project's qupath_project_link, writes the file
        next to the .qpproj, and returns the written path.
        Returns None on any failure.
        """
        project: Optional[Project] = None
        wsi = self._db.query(WsiFile).filter(WsiFile.id == wsi_id).first()
        if wsi:
            project = wsi.project

        if project is None:
            log.error("Unable to determine project for WSI %s – export aborted", wsi_id)
            return None

        qp_link = project.qupath_project_link
        if not qp_link:
            log.warning("Project %s lacks qupath_project_link", project.id)
            return None

        project_root = Path(qp_link).parent
        try:
            svc = ExportService(self._db)
            out_path = svc.export_geojson(wsi_id, project_root, loss_mode=loss_mode)
            log.info("Exported GeoJSON for WSI %s to %s", wsi_id, out_path)
            return out_path
        except Exception:
            log.exception("export_geojson failed for WSI %s", wsi_id)
            return None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _uri_to_path(self, uri: str) -> Path:
        """Convert a file:// URI or plain path string to pathlib.Path."""
        if uri.startswith("file:"):
            parsed = urlparse(uri)
            if parsed.netloc:
                unc_path = f"//{parsed.netloc}{unquote(parsed.path)}"
                return Path(unc_path)
            path_str = unquote(parsed.path)
            if path_str.startswith("/") and len(path_str) > 2 and path_str[2] == ":":
                path_str = path_str[1:]
            return Path(path_str)
        return Path(uri)

    def _find_geojson(self, qpproj_root: Path, wsi_path: Path) -> Optional[Path]:
        """Locate the GeoJSON file corresponding to *wsi_path* in a QuPath project."""
        stem = wsi_path.stem
        for p in (
            qpproj_root / "detections" / f"{stem}.geojson",
            qpproj_root / "detections" / f"{stem}.json",
            qpproj_root / f"{stem}.geojson",
            qpproj_root / f"{stem}.json",
            wsi_path.with_suffix(".geojson"),
            wsi_path.with_suffix(".json"),
        ):
            if p.exists():
                return p
        return None

    def _rollback_and_cleanup(self) -> None:
        """Roll back the session and remove the partially-created project."""
        try:
            self._db.rollback()
        except Exception:
            pass
        cleanup_guid = self._pm._db_manager.current_project_guid
        if cleanup_guid:
            self._pm._db_manager.close_project()
            try:
                self._pm._db_manager.delete_project(cleanup_guid)
            except Exception:
                log.warning("Failed to remove partially-created project %s", cleanup_guid)

