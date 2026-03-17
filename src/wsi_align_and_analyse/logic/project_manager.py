from __future__ import annotations
"""Manages the business logic for projects and WSI files."""
from typing import Optional, Tuple, TYPE_CHECKING

from sqlalchemy.orm import Session

if TYPE_CHECKING:
    from ..db.database_manager import DatabaseManager
    from ..db.global_models import GlobalProject

import logging
from pathlib import Path
from sqlalchemy import delete
import time

from ..db.models import (
    Project,
    WsiFile,
    Feature,
)
from .progress import ProgressReporter
from .geojson_guard import LossMode
from .transfer_service import TransferService

# New focused repositories / services
from .wsi_repository import WsiRepository
from .feature_repository import FeatureRepository
from .import_export_service import ImportExportService

log = logging.getLogger(__name__)

class ProjectManager:
    """Handles loading, saving, and managing project data.

    Accepts either a legacy SQLAlchemy ``Session`` (backward-compat) or
    a ``DatabaseManager`` (new multi-DB architecture).
    """

    def __init__(self, db_manager: "DatabaseManager" | Session):
        """Initialise with a DatabaseManager or legacy Session.

        Args:
            db_manager: The application's DatabaseManager instance, or a legacy
                SQLAlchemy Session used in tests and older call paths.
        """
        self._db_manager = db_manager
        self.current_project: Optional[Project] = None
        self.feature_cache_manager = None  # Set by SlideViewer or external caller

    # ------------------------------------------------------------------
    # Lazy repository / service accessors
    # Repositories are created on first use so they always get the current
    # session (which changes when a new project is opened).
    # ------------------------------------------------------------------

    @property
    def _wsi_repo(self) -> "WsiRepository":
        return WsiRepository(self.db)

    @property
    def _feat_repo(self) -> "FeatureRepository":
        return FeatureRepository(self.db, self.feature_cache_manager)

    @property
    def _import_export(self) -> "ImportExportService":
        return ImportExportService(self.db, self)

    @property
    def db(self) -> Session:
        """Return the currently active project session.

        Backward-compatibility shim: all existing code that used ``self.db``
        continues to work after the multi-DB switch.
        """
        if isinstance(self._db_manager, Session):
            return self._db_manager
        return self._db_manager.project_session

    @property
    def db_path(self):
        """Return the Path to the currently open project DB file, or None.

        Useful for passing to worker threads that must create their own
        database engines (SQLAlchemy sessions are not thread-safe).
        """
        if isinstance(self._db_manager, Session):
            return None
        return self._db_manager.current_project_db_path

    def get_project_root(self) -> Optional[Path]:
        """Return the QuPath project root directory for the currently open project.

        Reads ``Project.qupath_project_link`` from the active project session.
        Returns the parent directory of the linked ``.qpproj`` file, or ``None``
        if no project is open or the link was never set.

        Used by the export workflow to determine where to write GeoJSON output
        without requiring the user to choose a directory every time.
        """
        try:
            if isinstance(self._db_manager, Session):
                local_proj = self._db_manager.query(Project).first()
            else:
                local_proj = self._db_manager.project_session.query(Project).first()
            if local_proj and local_proj.qupath_project_link:
                p = Path(local_proj.qupath_project_link)
                if p.exists():
                    return p.parent
                # Return parent even if the .qpproj itself is gone — directory may still exist
                return p.parent if p.parent.exists() else None
        except Exception:
            log.debug("get_project_root: no project session open or query failed", exc_info=True)
        return None

    def get_all_projects(self) -> list:
        """Return all projects from the global registry (data/global.db).

        Returns a list of ``GlobalProject`` objects ordered by name.
        The ``id`` and ``name`` attributes match what the UI expects.
        """
        try:
            from ..db.global_models import GlobalProject as _GP
            return (
                self._db_manager.global_session
                .query(_GP)
                .order_by(_GP.name)
                .all()
            )
        except Exception:
            log.error("Failed to get all projects", exc_info=True)
            return []

    def get_project_by_id(self, project_id: int):
        """Return the GlobalProject registry entry by its integer ID."""
        try:
            from ..db.global_models import GlobalProject as _GP
            return (
                self._db_manager.global_session
                .query(_GP)
                .filter_by(id=project_id)
                .first()
            )
        except Exception:
            log.error(f"Failed to get project {project_id}", exc_info=True)
            return None

    def create_project(self, name: str) -> Optional[Project]:
        """Create a new project: DB file + global registry + open session.

        Delegates to DatabaseManager to create the project directory and
        SQLite file, registers it in global.db, then opens the project
        session so the caller can immediately use ``self.db`` for inserts.

        Returns:
            The local ``Project`` metadata row (id=1) from the new project DB,
            or None on failure.
        """
        try:
            gp = self._db_manager.create_project(name)
            self._db_manager.open_project(gp.guid)
            local_proj = self._db_manager.project_session.query(Project).first()
            if local_proj is None:
                log.error("create_project: metadata row missing after schema init")
                return None
            log.info("Created new project: %s (local id=%d, guid=%s)", name, local_proj.id, gp.guid)
            return local_proj
        except Exception:
            log.error(f"Failed to create project {name!r}", exc_info=True)
            return None

    def update_project_name(self, project_id: int, new_name: str) -> bool:
        """Update the project name in global registry and in the open project DB.

        Args:
            project_id: GlobalProject.id (from the global registry).
            new_name: The new human-readable name.
        """
        try:
            from ..db.global_models import GlobalProject as _GP
            gp = self._db_manager.global_session.query(_GP).filter_by(id=project_id).first()
            if not gp:
                return False
            gp.name = new_name
            self._db_manager.global_session.commit()
            # Sync name in the open project DB if it's the right one
            if (
                self._db_manager.current_project_guid == gp.guid
                and self._db_manager.project_session is not None
            ):
                local_proj = self._db_manager.project_session.query(Project).first()
                if local_proj:
                    local_proj.name = new_name
                    self._db_manager.project_session.commit()
            log.debug("Updated project %d to name %r", project_id, new_name)
            return True
        except Exception:
            log.error(f"Failed to update project {project_id}", exc_info=True)
            return False

    def delete_project(self, project_id: int, *, backup: bool = False) -> bool:
        """Delete a project by its GlobalProject.id.

        Closes the project session if it is currently open, then delegates
        to ``DatabaseManager.delete_project(guid)`` which removes the project
        directory and global-registry entry.

        Args:
            project_id: GlobalProject.id (the panel stores this in UserRole).
            backup: When True, a backup copy of the project directory is made
                before deletion (delegated to DatabaseManager).
        """
        log.debug("delete_project called for id=%s backup=%s", project_id, backup)
        try:
            from ..db.global_models import GlobalProject as _GP
            gp = (
                self._db_manager.global_session
                .query(_GP)
                .filter_by(id=project_id)
                .first()
            )
            if gp is None:
                # Fallback: project_id may be the LOCAL id (=1) of the currently
                # open project (called from import_qupath_project error handler).
                current_guid = self._db_manager.current_project_guid
                if current_guid:
                    log.warning(
                        "delete_project: GlobalProject.id=%d not found; "
                        "cleaning up currently open project (guid=%s)",
                        project_id, current_guid,
                    )
                    self._db_manager.close_project()
                    return self._db_manager.delete_project(current_guid, create_backup=backup)
                log.warning("delete_project: no project found with id=%d", project_id)
                return False

            if self._db_manager.current_project_guid == gp.guid:
                self._db_manager.close_project()
            return self._db_manager.delete_project(gp.guid, create_backup=backup)
        except Exception:
            log.error("Delete failed for project %d", project_id, exc_info=True)
            return False

    def restore_single_project(self, backup_folder: "Path") -> bool:
        """Restore a previously deleted project from its backup folder.

        Delegates to ``DatabaseManager.restore_single_project()``.
        On success, invalidates the global session cache so the caller
        can immediately call ``get_all_projects()`` / ``load_projects()``.

        Args:
            backup_folder: Path to the ``<name>_<timestamp>`` backup folder
                produced by ``delete_project(backup=True)``.

        Returns:
            True on success, False on any error (details logged).
        """
        try:
            self._db_manager.restore_single_project(backup_folder)
            # Expire cache so load_projects() sees the new row immediately
            self._db_manager.global_session.expire_all()
            return True
        except Exception:
            log.error("restore_single_project failed: %s", backup_folder, exc_info=True)
            return False

    def read_project_export_metadata(self, archive_path: Path) -> Optional[dict]:
        """Return metadata from a project export archive, or None on error."""
        try:
            return self._db_manager.read_project_export_metadata(archive_path)
        except Exception:
            log.error("read_project_export_metadata failed: %s", archive_path, exc_info=True)
            return None

    def export_project(self, project_id: int, destination: Path) -> bool:
        """Export one project selected by global registry id."""
        try:
            gp = self.get_project_by_id(project_id)
            if gp is None:
                return False
            self._db_manager.export_project(gp.guid, destination)
            return True
        except Exception:
            log.error("export_project failed for id=%s -> %s", project_id, destination, exc_info=True)
            return False

    def import_project(self, archive_path: Path) -> Optional["GlobalProject"]:
        """Import a project archive as a new project entry."""
        try:
            gp = self._db_manager.import_project(archive_path)
            self._db_manager.global_session.expire_all()
            return gp
        except Exception:
            log.error("import_project failed: %s", archive_path, exc_info=True)
            return None

    def _bulk_delete(self, model, whereclause) -> None:
        """Execute a bulk DELETE on *model* using *whereclause* without loading objects."""
        self.db.execute(delete(model).where(whereclause))

    def import_qupath_project(
        self,
        project_path: Path,
        progress: ProgressReporter | None = None,
        *,
        allowed_classes: set[str] | None = None,
        import_features: bool = True,
    ) -> Optional[Project]:
        """Import a QuPath project, creating a new project and adding WSI files."""
        return self._import_export.import_qupath_project(
            project_path,
            progress,
            allowed_classes=allowed_classes,
            import_features=import_features,
        )

    def load_project(self, project_id: int) -> "Optional[Project]":
        """Open the project DB and cache the local Project metadata row.

        In the multi-DB architecture *project_id* is the ``GlobalProject.id``.
        The project DB must already be open (call
        ``db_manager.open_project_by_id`` first).  This method reads the
        single ``Project`` row from the open project session and stores it in
        ``self.current_project``.

        Returns:
            The local ``Project`` row (always ``id=1``), or ``None`` if no
            project DB is open.
        """
        sess = self._db_manager.project_session
        if sess is None:
            self.current_project = None
            return None
        try:
            local = sess.query(Project).first()
            self.current_project = local
            return local
        except Exception:
            log.error("load_project: failed to read local Project row", exc_info=True)
            self.current_project = None
            return None

    def get_wsi_files_by_project(self, project_id: int) -> "list[WsiFile]":
        """Return all WsiFile rows from the currently open project DB."""
        return self._wsi_repo.get_wsi_files_by_project(project_id)

    def get_wsi_file_by_id(self, wsi_id: int) -> Optional[WsiFile]:
        """Retrieve a single WSI file by its ID."""
        return self._wsi_repo.get_wsi_file_by_id(wsi_id)

    def get_wsi_with_features_eager(self, wsi_id: int) -> Optional[WsiFile]:
        """Retrieve WSI with all features and points eagerly loaded (avoids N+1)."""
        return self._wsi_repo.get_wsi_with_features_eager(wsi_id)

    # TODO: REMOVE - Use get_features_as_dicts() instead for thread-safe access.
    def get_features_with_geometry(self, wsi_id: int) -> list[Feature]:
        """Get features that have geometry."""
        return self._feat_repo.get_features_with_geometry(wsi_id)

    def get_features_as_dicts(self, wsi_id: int, session=None) -> list[dict]:
        """Get features with geometry as dicts (thread-safe)."""
        repo = FeatureRepository(session or self.db, self.feature_cache_manager)
        return repo.get_features_as_dicts(wsi_id, session)

    def update_feature_export_info(
        self,
        wsi_id: int,
        class_name: str | None,
        color: list[int] | None,
        *,
        layer_type: str,
        donor_id: int | None = None,
    ) -> None:
        """Update exported_* fields for all features of *wsi_id* matching object_type."""
        self._feat_repo.update_feature_export_info(
            wsi_id, class_name, color, layer_type=layer_type, donor_id=donor_id
        )

    def get_wsi_opacity(self, wsi_id: int) -> int:
        """Get the opacity for a specific WSI file (returns 0-100 int)."""
        wsi_file = self._wsi_repo.get_wsi_file_by_id(wsi_id)
        if wsi_file:
            return int(wsi_file.opacity * 100)
        return 100

    def get_wsi_classes(self, wsi_id: int) -> list[dict]:
        """Get unique {name, color} dicts for a WSI, respecting transfer status."""
        return self._feat_repo.get_wsi_classes(wsi_id)

    def get_annotation_classes_for_wsi(self, wsi_id: int) -> list[str]:
        """Return unique annotation class names for a WSI (sorted, None → '')."""
        return self._feat_repo.get_annotation_classes_for_wsi(wsi_id)

    def add_wsi_files_to_project(self, project_id: int, file_paths: list[str]) -> list[WsiFile]:
        """Add WSI files to the currently open project."""
        return self._wsi_repo.add_wsi_files_to_project(project_id, file_paths)

    def relink_wsi_file(self, wsi_id: int, new_path: str) -> bool:
        """Update a WSI path while preserving the existing row id and data."""
        return self._wsi_repo.relink_wsi_file(wsi_id, new_path)

    def bulk_relink_wsi_files(self, path_mapping: dict[int, str]) -> tuple[int, list[str]]:
        """Bulk-update WSI paths while preserving the original rows."""
        return self._wsi_repo.bulk_relink_wsi_files(path_mapping)

    def remove_wsi_file(self, wsi_id: int) -> bool:
        """Remove a single WSI file from the database."""
        return self._wsi_repo.remove_wsi_file(wsi_id)

    def remove_wsi_files(self, wsi_ids: list[int]) -> int:
        """Bulk-delete multiple WSI files. Returns count of removed rows."""
        return self._wsi_repo.remove_wsi_files(wsi_ids)

    def move_wsi_file_up(self, wsi_id: int) -> bool:
        """Move a WSI one position earlier in the project order."""
        return self._wsi_repo.move_wsi_file(wsi_id, -1)

    def move_wsi_file_down(self, wsi_id: int) -> bool:
        """Move a WSI one position later in the project order."""
        return self._wsi_repo.move_wsi_file(wsi_id, 1)

    def count_features_by_class(self, wsi_id: int, class_name: str) -> int:
        """Count features for a WSI matching the given class name."""
        return self._feat_repo.count_features_by_class(wsi_id, class_name)

    def get_feature_info(self, feature_id: int) -> dict | None:
        """Return detailed info for a single feature."""
        return self._feat_repo.get_feature_info(feature_id)

    def remove_features_by_class(self, wsi_id: int, class_name: str) -> int:
        """Remove all features (+ points + measurements) for a class. Returns deleted count."""
        return self._feat_repo.remove_features_by_class(wsi_id, class_name)

    def update_class_for_wsi(
        self, wsi_id: int, old_class_name: str, new_class_name: str, new_color: list[int]
    ) -> int:
        """Rename a class and update its color for all matching features."""
        return self._feat_repo.update_class_for_wsi(wsi_id, old_class_name, new_class_name, new_color)

    def save_wsi_position(self, wsi_id: int, pos_x: float, pos_y: float) -> None:
        """Save the position of a specific WSI file."""
        self._wsi_repo.save_wsi_position(wsi_id, pos_x, pos_y)

    def reset_wsi_alignment(self, wsi_id: int) -> None:
        """Reset position and affine transform to defaults."""
        self._wsi_repo.reset_wsi_alignment(wsi_id)

    def reset_wsi_position(self, wsi_id: int) -> None:
        """Reset the position of a specific WSI file to (0,0)."""
        self._wsi_repo.reset_wsi_position(wsi_id)

    def toggle_wsi_lock(self, wsi_id: int, is_locked: bool) -> None:
        """Toggle the lock status of a specific WSI file."""
        self._wsi_repo.toggle_wsi_lock(wsi_id, is_locked)

    def update_wsi_alignment(
        self,
        wsi_id: int,
        ref_wsi_id: int,
        transform_matrix: dict,
        alignment_type: str,
        dice_coefficient: float,
    ) -> bool:
        """Persist alignment stats and update the WsiFile transform."""
        return self._wsi_repo.update_wsi_alignment(
            wsi_id, ref_wsi_id, transform_matrix, alignment_type, dice_coefficient
        )

    # ---------------------------------------------------------------------
    # Affine transform helpers
    # ---------------------------------------------------------------------

    def save_wsi_transform(
        self,
        wsi_id: int,
        m00: float,
        m01: float,
        m02: float,
        m10: float,
        m11: float,
        m12: float,
    ) -> None:
        """Persist the 2×3 affine transform for a WSI."""
        self._wsi_repo.save_wsi_transform(wsi_id, m00, m01, m02, m10, m11, m12)

    def get_wsi_transform(self, wsi_id: int) -> tuple[float, float, float, float, float, float]:
        """Return (m00..m12) for the given WSI. Falls back to identity."""
        return self._wsi_repo.get_wsi_transform(wsi_id)

    def has_saved_manual_alignment(self, moving_wsi_id: int, ref_wsi_id: int) -> bool:
        """Return True when the WSI pair has a persisted manual rough alignment."""
        return self._wsi_repo.has_saved_manual_alignment(moving_wsi_id, ref_wsi_id)

    def reset_wsi_transform(self, wsi_id: int) -> None:
        """Reset the affine transform to the identity matrix."""
        self._wsi_repo.reset_wsi_transform(wsi_id)

    # ------------------------------------------------------------------
    # Annotation / Detection layer helpers
    # ------------------------------------------------------------------

    def get_layers_for_wsi(self, wsi_id: int) -> Tuple[list, list]:
        """Return (annotation_layers, detection_layers) as (id, display_name) tuples."""
        return self._feat_repo.get_layers_for_wsi(wsi_id)

    def get_split_layers_for_wsi(self, wsi_id: int) -> Tuple[list, list]:
        """Return (annotation_layers, detection_layers) split by object_type."""
        return self._feat_repo.get_split_layers_for_wsi(wsi_id)

    def get_wsi_display_name(self, wsi_id: int) -> str | None:
        """Return basename of WSI file path or None if not found."""
        return self._wsi_repo.get_wsi_display_name(wsi_id)

    def get_features_by_wsi(self, wsi_id: int, *, only_nucleus: bool | None = None) -> list[Feature]:
        """Return all Feature rows for *wsi_id*."""
        return self._feat_repo.get_features_by_wsi(wsi_id, only_nucleus=only_nucleus)

    def get_points_for_feature(
        self,
        feature_id: int,
        *,
        use_aligned: bool = False,
        nucleus: bool = False,
    ) -> list[tuple[float, float]]:
        """Return ordered coordinates [(x, y)] for a feature polygon."""
        return self._feat_repo.get_points_for_feature(
            feature_id, use_aligned=use_aligned, nucleus=nucleus
        )

    def fetch_features_bulk(
        self,
        wsi_id: int,
        *,
        use_aligned: bool = False,
        nucleus: bool | None = None,
        pack: bool = False,
    ) -> list[bytes | dict]:
        """Return all features with aggregated points in one SQL query."""
        return self._feat_repo.fetch_features_bulk(
            wsi_id, use_aligned=use_aligned, nucleus=nucleus, pack=pack
        )

    def has_tps_warp_field_for_pair(self, moving_wsi_id: int, ref_wsi_id: int) -> bool:
        """Return True if a TPS warp field exists for the reference/moving pair."""
        from ..db import models as m
        return (
            self.db.query(m.WsiTpsWarpField)
            .filter_by(moving_wsi_id=moving_wsi_id, ref_wsi_id=ref_wsi_id)
            .first()
            is not None
        )

    def get_tps_warp_field_for_pair(self, moving_wsi_id: int, ref_wsi_id: int):
        """Return the saved TPS warp row for the reference/moving pair, if any."""
        from ..db import models as m
        return (
            self.db.query(m.WsiTpsWarpField)
            .filter_by(moving_wsi_id=moving_wsi_id, ref_wsi_id=ref_wsi_id)
            .first()
        )

    def list_tps_pairs_for_moving(self, moving_wsi_id: int) -> list[tuple[int, str]]:
        """Return available reference slide ids and names for a moving WSI."""
        from ..db import models as m

        rows = (
            self.db.query(m.WsiTpsWarpField.ref_wsi_id, m.WsiFile.path)
            .join(m.WsiFile, m.WsiTpsWarpField.ref_wsi_id == m.WsiFile.id)
            .filter(m.WsiTpsWarpField.moving_wsi_id == moving_wsi_id)
            .order_by(m.WsiFile.path)
            .all()
        )
        return [(ref_id, Path(path).name) for ref_id, path in rows]

    def list_project_tps_pairs(self, project_id: int) -> list:
        """Return all TPS rows for the given project."""
        from ..db import models as m

        local_project_id = self.get_local_project_id()
        if local_project_id is None:
            return []
        return (
            self.db.query(m.WsiTpsWarpField)
            .join(m.WsiFile, m.WsiTpsWarpField.moving_wsi_id == m.WsiFile.id)
            .filter(m.WsiFile.project_id == local_project_id)
            .all()
        )

    def transfer_layers(
        self,
        source_wsi_ids: list[int],
        target_wsi_id: int,
        annotation_ids: list[int],
        detection_ids: list[int],
        *,
        overwrite_duplicates: bool = False,
        ann_export_class: str | None = None,
        ann_export_color: list[int] | None = None,
        det_export_class: str | None = None,
        det_export_color: list[int] | None = None,
        skip_overlapping_cells: bool = True,
        annotation_class_filter: list[str] | None = None,
        loss_mode: LossMode | None = None,
        use_tps: bool = False,
        transfer_method: str | None = None,
        progress: "ProgressReporter" | None = None,
    ) -> bool:
        """High-level wrapper around TransferService.transfer()."""
        log.info(
            "[ProjectManager] transfer_layers | src=%s tgt=%d use_tps=%s "
            "ann_ids=%d det_ids=%d",
            source_wsi_ids, target_wsi_id, use_tps,
            len(annotation_ids or []), len(detection_ids or []),
        )
        try:
            _t0 = time.perf_counter()

            total_steps = max(1, len(source_wsi_ids))

            for idx, sid in enumerate(source_wsi_ids, start=1):
                if progress and not progress.active:
                    raise RuntimeError("Import cancelled by user")

                pct = int(((idx - 1) / total_steps) * 90)
                if progress:
                    progress.set_progress(pct, f"Донор {idx}/{total_steps}")

                ts = TransferService(self.db)
                effective_loss_mode: LossMode = (
                    loss_mode
                    or (
                        "soft"
                        if skip_overlapping_cells or (annotation_class_filter is not None and len(annotation_class_filter) > 0)
                        else "strict"
                    )
                )
                resolved_transfer_method = transfer_method or ("tps" if use_tps else "affine")
                ts.transfer(
                    source_wsi_ids=[sid],
                    target_wsi_id=target_wsi_id,
                    annotation_ids=annotation_ids or None,
                    detection_ids=detection_ids or None,
                    ann_export_class=ann_export_class,
                    ann_export_color=ann_export_color,
                    det_export_class=det_export_class,
                    det_export_color=det_export_color,
                    overwrite_duplicates=overwrite_duplicates,
                    skip_overlapping_cells=skip_overlapping_cells,
                    annotation_class_filter=annotation_class_filter,
                    loss_mode=effective_loss_mode,
                    use_tps=use_tps,
                    transfer_method=resolved_transfer_method,
                    progress=progress,
                    pct_base=pct,
                    pct_span=90 - pct,
                )

            if progress:
                progress.set_progress(95, "Committing to DB …")

            elapsed = time.perf_counter() - _t0
            log.info(
                "[ProjectManager] transfer_layers COMMITTED | elapsed=%.2fs",
                elapsed,
            )

            if self.feature_cache_manager:
                self.feature_cache_manager.invalidate_wsi(target_wsi_id)
                log.info("Invalidated feature cache for target WSI %s after transfer", target_wsi_id)

            if progress:
                progress.finish("Done")
            return True
        except Exception as exc:
            import traceback, sys
            traceback.print_exc(file=sys.stdout)
            self.db.rollback()
            log.exception("Failed to transfer layers: %s", exc)
            raise

    def export_geojson(self, wsi_id: int, *, loss_mode: LossMode = "strict") -> Optional[Path]:
        """Export annotations & positive detections of *wsi_id* to GeoJSON."""
        return self._import_export.export_geojson(wsi_id, loss_mode=loss_mode)

    def set_qupath_project_link(self, project_id: int, qpproj_path: str) -> None:
        """Persist *qpproj_path* to the given project."""
        proj = self.db.get(Project, project_id)
        if proj:
            proj.qupath_project_link = qpproj_path
            self.db.commit()

    def get_project_id_by_wsi(self, wsi_id: int) -> Optional[int]:
        """Return project.id for the given *wsi_id* or None if not found."""
        wsi = self.db.get(WsiFile, wsi_id)
        if wsi and wsi.project:
            return wsi.project.id
        return None

    def get_local_project_id(self) -> Optional[int]:
        """Return the local Project.id from the currently open project DB."""
        if self.current_project is not None and getattr(self.current_project, "id", None) is not None:
            return int(self.current_project.id)
        try:
            local_project = self.db.query(Project).first()
        except Exception:
            log.error("Failed to resolve local project id from project DB", exc_info=True)
            return None
        if local_project is None:
            return None
        self.current_project = local_project
        return int(local_project.id)

    def has_features_for_wsi(self, wsi_id: int) -> bool:
        """Return True if any Feature rows exist for *wsi_id*."""
        return self._feat_repo.has_features_for_wsi(wsi_id)

    def get_transfer_source_wsi_ids(self, wsi_id: int) -> list[int]:
        """Return donor WSI ids that transferred features into *wsi_id*."""
        return self._feat_repo.get_transfer_source_wsi_ids(wsi_id)

    def has_transferred_features_for_wsi(self, wsi_id: int) -> bool:
        """Return True if WSI likely contains transferred features."""
        return self._feat_repo.has_transferred_features_for_wsi(wsi_id)

    def import_geojson_for_wsi(
        self,
        wsi_id: int,
        geojson_path: Path,
        *,
        progress: "ProgressReporter | None" = None,
        allowed_classes: set[str] | None = None,
        loss_mode: LossMode = "strict",
    ) -> bool:
        """Replace existing features for *wsi_id* with contents of *geojson_path*."""
        return self._import_export.import_geojson_for_wsi(
            wsi_id,
            geojson_path,
            progress=progress,
            allowed_classes=allowed_classes,
            loss_mode=loss_mode,
        )


