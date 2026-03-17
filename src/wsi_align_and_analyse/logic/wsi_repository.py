"""WSI file CRUD and transform persistence helpers.

Extracted from ProjectManager to keep that class focused on project-level
orchestration.  All public methods here operate on a single SQLAlchemy
Session that is injected at construction time.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from sqlalchemy import delete, func
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ..db.models import (
    ProcessingStat,
    ProcessingStatWSI,
    Project,
    WsiFile,
)

log = logging.getLogger(__name__)


class WsiRepository:
    """Data-access helpers for WsiFile rows and their alignment state."""

    def __init__(self, session: Session) -> None:
        self._db = session

    # ------------------------------------------------------------------
    # Basic queries
    # ------------------------------------------------------------------

    def get_wsi_file_by_id(self, wsi_id: int) -> Optional[WsiFile]:
        """Return a single WsiFile by primary key, or None."""
        if self._db is None:
            return None
        try:
            return self._db.query(WsiFile).filter(WsiFile.id == wsi_id).first()
        except SQLAlchemyError:
            log.error("get_wsi_file_by_id failed for id=%s", wsi_id, exc_info=True)
            return None

    def get_wsi_files_by_project(self, project_id: int) -> list[WsiFile]:
        """Return all WsiFile rows in the currently open project DB.

        *project_id* is the GlobalProject.id and is accepted for API
        compatibility but not used in the query – each project has its own
        SQLite file so ``session.query(WsiFile).all()`` already scopes
        correctly.
        """
        try:
            local_proj = self._db.query(Project).first()
            if local_proj is None:
                return []
            return self._ordered_project_wsis(int(local_proj.id))
        except SQLAlchemyError:
            log.error("get_wsi_files_by_project query failed", exc_info=True)
            return []

    def get_wsi_with_features_eager(self, wsi_id: int) -> Optional[WsiFile]:
        """Return WsiFile with all features and points eagerly loaded (avoids N+1)."""
        from sqlalchemy.orm import selectinload
        from ..db.models import Feature

        try:
            return (
                self._db.query(WsiFile)
                .filter(WsiFile.id == wsi_id)
                .options(
                    selectinload(WsiFile.features).selectinload(Feature.points)
                )
                .first()
            )
        except SQLAlchemyError:
            log.error("get_wsi_with_features_eager failed for id=%s", wsi_id, exc_info=True)
            return None

    def get_wsi_display_name(self, wsi_id: int) -> Optional[str]:
        """Return basename of WSI file path, or None if not found."""
        wsi = self.get_wsi_file_by_id(wsi_id)
        return Path(wsi.path).name if wsi else None

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------

    def add_wsi_files_to_project(self, project_id: int, file_paths: list[str]) -> list[WsiFile]:
        """Add WSI files to the currently open project.

        Returns newly created WsiFile rows (empty list on error or duplicate).
        """
        new_files: list[WsiFile] = []
        try:
            local_proj = self._db.query(Project).first()
            if local_proj is None:
                log.error("add_wsi_files_to_project: local Project row missing")
                return []
            local_pid = local_proj.id
            next_sort_index = self._next_sort_index(local_pid)
            seen_paths: set[str] = set()

            for raw_path in file_paths:
                path = str(Path(raw_path).expanduser().resolve())
                if path in seen_paths:
                    continue
                seen_paths.add(path)
                exists = (
                    self._db.query(WsiFile)
                    .filter(WsiFile.project_id == local_pid, WsiFile.path == path)
                    .first()
                )
                if exists:
                    log.warning("WSI already present in project %s: %s", project_id, path)
                    continue
                wsi_file = WsiFile(path=path, project_id=local_pid, sort_index=next_sort_index)
                self._db.add(wsi_file)
                new_files.append(wsi_file)
                next_sort_index += 1

            if new_files:
                self._db.commit()
                for f in new_files:
                    self._db.refresh(f)
                log.info("Added %d new WSI files to project %s", len(new_files), project_id)
            else:
                log.info("No new WSI files added to project %s", project_id)
            return new_files
        except SQLAlchemyError:
            self._db.rollback()
            log.error("add_wsi_files_to_project failed for project=%s", project_id, exc_info=True)
            return []

    def relink_wsi_file(self, wsi_id: int, new_path: str) -> bool:
        """Update a single WSI path while preserving the existing row."""
        updated, errors = self.bulk_relink_wsi_files({wsi_id: new_path})
        return updated == 1 and not errors

    def bulk_relink_wsi_files(self, path_mapping: dict[int, str]) -> tuple[int, list[str]]:
        """Bulk-update WSI paths in a single transaction.

        The existing WSI rows are preserved so all related features, alignment
        state and history remain attached to the same ids.
        """
        if not path_mapping:
            return 0, []

        normalized_mapping: dict[int, str] = {}
        errors: list[str] = []

        try:
            local_proj = self._db.query(Project).first()
            if local_proj is None:
                return 0, ["Local project row is missing."]
            local_pid = int(local_proj.id)

            seen_paths: dict[str, int] = {}
            for raw_wsi_id, raw_path in path_mapping.items():
                wsi_id = int(raw_wsi_id)
                normalized_path = str(Path(raw_path).expanduser().resolve())
                path_obj = Path(normalized_path)
                if not path_obj.exists() or not path_obj.is_file():
                    errors.append(f"WSI {wsi_id}: file does not exist: {normalized_path}")
                    continue
                duplicate_wsi_id = seen_paths.get(normalized_path)
                if duplicate_wsi_id is not None and duplicate_wsi_id != wsi_id:
                    errors.append(
                        f"WSI {wsi_id}: selected path duplicates WSI {duplicate_wsi_id}: {normalized_path}"
                    )
                    continue
                seen_paths[normalized_path] = wsi_id
                normalized_mapping[wsi_id] = normalized_path

            if errors:
                return 0, errors

            rows = (
                self._db.query(WsiFile)
                .filter(WsiFile.id.in_(list(normalized_mapping.keys())))
                .all()
            )
            rows_by_id = {int(row.id): row for row in rows}

            missing_ids = sorted(set(normalized_mapping) - set(rows_by_id))
            if missing_ids:
                return 0, [f"Unknown WSI ids: {', '.join(str(wsi_id) for wsi_id in missing_ids)}"]

            for wsi_id, normalized_path in normalized_mapping.items():
                existing = (
                    self._db.query(WsiFile)
                    .filter(
                        WsiFile.project_id == local_pid,
                        WsiFile.path == normalized_path,
                        WsiFile.id != wsi_id,
                    )
                    .first()
                )
                if existing is not None:
                    errors.append(
                        f"WSI {wsi_id}: selected path already belongs to WSI {existing.id}: {normalized_path}"
                    )

            if errors:
                return 0, errors

            for wsi_id, normalized_path in normalized_mapping.items():
                rows_by_id[wsi_id].path = normalized_path

            self._db.commit()
            return len(normalized_mapping), []
        except SQLAlchemyError:
            self._db.rollback()
            log.error("bulk_relink_wsi_files failed", exc_info=True)
            return 0, ["Database error while relinking WSI files."]

    def move_wsi_file(self, wsi_id: int, direction: int) -> bool:
        """Move a WSI row one position up/down within its project order."""
        if direction not in (-1, 1):
            raise ValueError("direction must be -1 or 1")

        try:
            wsi_file = self._db.query(WsiFile).filter(WsiFile.id == wsi_id).first()
            if wsi_file is None:
                return False

            ordered = self._ordered_project_wsis(wsi_file.project_id)
            needs_normalization = any(row.sort_index != idx for idx, row in enumerate(ordered))
            if needs_normalization:
                for idx, row in enumerate(ordered):
                    row.sort_index = idx
                self._db.flush()

            current_idx = next((idx for idx, row in enumerate(ordered) if row.id == wsi_id), None)
            if current_idx is None:
                return False

            swap_idx = current_idx + direction
            if swap_idx < 0 or swap_idx >= len(ordered):
                return False

            current_row = ordered[current_idx]
            swap_row = ordered[swap_idx]
            current_row.sort_index, swap_row.sort_index = swap_row.sort_index, current_row.sort_index
            self._db.commit()
            return True
        except SQLAlchemyError:
            self._db.rollback()
            log.exception("move_wsi_file failed for id=%s direction=%s", wsi_id, direction)
            return False

    def _ordered_project_wsis(self, project_id: int) -> list[WsiFile]:
        return (
            self._db.query(WsiFile)
            .filter(WsiFile.project_id == project_id)
            .order_by(WsiFile.sort_index.asc(), WsiFile.id.asc())
            .all()
        )

    def remove_wsi_file(self, wsi_id: int) -> bool:
        """Remove a single WsiFile from the database."""
        try:
            wsi_file = self._db.query(WsiFile).filter(WsiFile.id == wsi_id).first()
            if wsi_file:
                self._db.delete(wsi_file)
                self._db.commit()
                log.info("Removed WSI file %s", wsi_id)
                return True
            return False
        except SQLAlchemyError:
            self._db.rollback()
            log.error("remove_wsi_file failed for id=%s", wsi_id, exc_info=True)
            return False

    def remove_wsi_files(self, wsi_ids: list[int]) -> int:
        """Bulk-delete multiple WsiFile rows. Returns count of removed rows."""
        if not wsi_ids:
            return 0
        try:
            result = self._db.execute(
                delete(WsiFile).where(WsiFile.id.in_(wsi_ids))  # type: ignore[arg-type]
            )
            self._db.commit()
            count = int(getattr(result, "rowcount", 0) or 0)
            log.info("Bulk-removed %s WSI files", count)
            return count
        except SQLAlchemyError:
            self._db.rollback()
            log.exception("remove_wsi_files bulk delete failed")
            return 0

    def _next_sort_index(self, project_id: int) -> int:
        current_max = (
            self._db.query(func.max(WsiFile.sort_index))
            .filter(WsiFile.project_id == project_id)
            .scalar()
        )
        return int(current_max) + 1 if current_max is not None else 0

    # ------------------------------------------------------------------
    # Position & lock
    # ------------------------------------------------------------------

    def save_wsi_position(self, wsi_id: int, pos_x: float, pos_y: float) -> None:
        """Persist pos_x / pos_y for a WSI."""
        try:
            wsi_file = self._db.query(WsiFile).filter(WsiFile.id == wsi_id).first()
            if wsi_file:
                wsi_file.pos_x = pos_x
                wsi_file.pos_y = pos_y
                self._db.commit()
        except SQLAlchemyError:
            self._db.rollback()
            log.error("save_wsi_position failed for id=%s", wsi_id, exc_info=True)

    def toggle_wsi_lock(self, wsi_id: int, is_locked: bool) -> None:
        """Set is_locked on a WsiFile."""
        try:
            wsi_file = self._db.query(WsiFile).filter(WsiFile.id == wsi_id).first()
            if wsi_file:
                wsi_file.is_locked = is_locked
                self._db.commit()
        except SQLAlchemyError:
            self._db.rollback()
            log.error("toggle_wsi_lock failed for id=%s", wsi_id, exc_info=True)

    # ------------------------------------------------------------------
    # Affine transform
    # ------------------------------------------------------------------

    def save_wsi_transform(
        self,
        wsi_id: int,
        m00: float, m01: float, m02: float,
        m10: float, m11: float, m12: float,
    ) -> None:
        """Persist the 2×3 affine transform for a WSI."""
        try:
            wsi_file = self._db.query(WsiFile).filter(WsiFile.id == wsi_id).first()
            if wsi_file:
                wsi_file.m00, wsi_file.m01, wsi_file.m02 = m00, m01, m02
                wsi_file.m10, wsi_file.m11, wsi_file.m12 = m10, m11, m12
                self._db.commit()
        except SQLAlchemyError:
            self._db.rollback()
            log.error("save_wsi_transform failed for id=%s", wsi_id, exc_info=True)

    def get_wsi_transform(self, wsi_id: int) -> tuple[float, float, float, float, float, float]:
        """Return (m00..m12) for the given WSI. Falls back to identity."""
        try:
            wsi_file = self.get_wsi_file_by_id(wsi_id)
            if wsi_file:
                return (wsi_file.m00, wsi_file.m01, wsi_file.m02,
                        wsi_file.m10, wsi_file.m11, wsi_file.m12)
        except SQLAlchemyError:
            log.error("get_wsi_transform failed for id=%s", wsi_id, exc_info=True)
        return 1.0, 0.0, 0.0, 0.0, 1.0, 0.0

    def reset_wsi_transform(self, wsi_id: int) -> None:
        """Reset affine transform to identity."""
        self.save_wsi_transform(wsi_id, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

    def reset_wsi_alignment(self, wsi_id: int) -> None:
        """Reset pos_x/pos_y and affine transform to defaults in one commit."""
        try:
            wsi_file = self._db.query(WsiFile).filter(WsiFile.id == wsi_id).first()
            if wsi_file:
                wsi_file.pos_x = 0.0
                wsi_file.pos_y = 0.0
                wsi_file.m00, wsi_file.m01, wsi_file.m02 = 1.0, 0.0, 0.0
                wsi_file.m10, wsi_file.m11, wsi_file.m12 = 0.0, 1.0, 0.0
                self._db.commit()
        except SQLAlchemyError:
            self._db.rollback()
            log.error("reset_wsi_alignment failed for id=%s", wsi_id, exc_info=True)

    def reset_wsi_position(self, wsi_id: int) -> None:
        """Alias for reset_wsi_alignment (resets both position and transform)."""
        self.reset_wsi_alignment(wsi_id)

    def has_saved_manual_alignment(self, moving_wsi_id: int, ref_wsi_id: int) -> bool:
        """Return True when this pair has a persisted manual rough alignment."""
        from ..db.models import ProcessingStatWSI

        try:
            row = (
                self._db.query(ProcessingStatWSI)
                .filter_by(
                    aligned_wsi_id=moving_wsi_id,
                    ref_wsi_id=ref_wsi_id,
                    alignment_type="Manual",
                )
                .first()
            )
            return row is not None
        except SQLAlchemyError:
            log.error(
                "has_saved_manual_alignment failed for moving=%s ref=%s",
                moving_wsi_id,
                ref_wsi_id,
                exc_info=True,
            )
            return False

    # ------------------------------------------------------------------
    # Alignment statistics
    # ------------------------------------------------------------------

    def update_wsi_alignment(
        self,
        wsi_id: int,
        ref_wsi_id: int,
        transform_matrix: dict,
        alignment_type: str,
        dice_coefficient: float,
    ) -> bool:
        """Persist alignment stats and update the WsiFile transform.

        Returns True on success, False on any error.
        """
        try:
            wsi_file = self.get_wsi_file_by_id(wsi_id)
            ref_wsi_file = self.get_wsi_file_by_id(ref_wsi_id)

            if not wsi_file or not ref_wsi_file:
                log.error("update_wsi_alignment: WSI %s or ref %s not found", wsi_id, ref_wsi_id)
                return False

            # Apply transform matrix
            for key, value in transform_matrix.items():
                setattr(wsi_file, key, value)

            # Split translation into pos_x/pos_y for Auto alignment
            if alignment_type != "Manual":
                log.debug("Before split: m02=%.1f m12=%.1f", wsi_file.m02, wsi_file.m12)
                wsi_file.pos_x = wsi_file.m02
                wsi_file.pos_y = wsi_file.m12
                wsi_file.m02 = 0.0
                wsi_file.m12 = 0.0
                log.debug("After split: pos_x=%.1f pos_y=%.1f", wsi_file.pos_x, wsi_file.pos_y)

            wsi_file.is_locked = True
            ref_wsi_file.is_locked = True

            # ProcessingStat upsert
            project_id = wsi_file.project_id
            proc_stat = self._db.query(ProcessingStat).filter_by(project_id=project_id).first()
            if not proc_stat:
                proc_stat = ProcessingStat(project_id=project_id)
                self._db.add(proc_stat)
                self._db.flush()

            proc_stat_wsi = (
                self._db.query(ProcessingStatWSI)
                .filter_by(
                    processing_stat_id=proc_stat.id,
                    ref_wsi_id=ref_wsi_id,
                    aligned_wsi_id=wsi_id,
                )
                .first()
            )
            if not proc_stat_wsi:
                proc_stat_wsi = ProcessingStatWSI(
                    processing_stat_id=proc_stat.id,
                    ref_wsi_id=ref_wsi_id,
                    aligned_wsi_id=wsi_id,
                )
                self._db.add(proc_stat_wsi)

            proc_stat_wsi.alignment_type = alignment_type
            proc_stat_wsi.dice_coefficient = dice_coefficient

            avg_dice = self._db.query(func.avg(ProcessingStatWSI.dice_coefficient)).filter(
                ProcessingStatWSI.processing_stat_id == proc_stat.id,
                ProcessingStatWSI.dice_coefficient.isnot(None),
            ).scalar()
            proc_stat.avg_dice_coefficient = avg_dice

            self._db.commit()
            log.info("Updated alignment for WSI %s relative to %s", wsi_id, ref_wsi_id)
            return True

        except SQLAlchemyError:
            self._db.rollback()
            log.error("update_wsi_alignment failed for id=%s", wsi_id, exc_info=True)
            return False
