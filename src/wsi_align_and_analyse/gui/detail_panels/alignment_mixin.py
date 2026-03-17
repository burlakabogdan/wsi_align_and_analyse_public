from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtWidgets import QApplication, QMessageBox
from PyQt6.QtCore import Qt

from wsi_align_and_analyse.logic.two_step_align import run_two_step_alignment, calculate_dice_for_transform
from wsi_align_and_analyse.db import crud
from wsi_align_and_analyse.logic.config_loader import get_config

if TYPE_CHECKING:
    pass


class AlignmentMixin:
    """Mixin for DetailPanel: auto/manual alignment handlers."""

    def _on_auto_alignment_clicked(self) -> None:
        if self.current_project_id is None:
            QMessageBox.warning(self, "No Project", "Please load a project first.")
            return

        from ..dialogs.alignment_dialog import AlignmentDialog
        visible_infos = self.wsi_list_panel.get_visible_wsi_ids_and_paths()
        initial_ref_wsi_id = None
        initial_mov_wsi_id = None
        if len(visible_infos) == 2:
            wsi1 = visible_infos[0]["wsi_file"]
            wsi2 = visible_infos[1]["wsi_file"]
            ref_wsi = wsi1
            mov_wsi = wsi2
            if wsi2.is_locked and not wsi1.is_locked:
                ref_wsi = wsi2
                mov_wsi = wsi1
            initial_ref_wsi_id = ref_wsi.id
            initial_mov_wsi_id = mov_wsi.id

        dialog = AlignmentDialog(
            self.project_manager,
            self.current_project_id,
            initial_ref_wsi_id=initial_ref_wsi_id,
            initial_mov_wsi_id=initial_mov_wsi_id,
            viewer=self._viewer,
            parent=self,
        )
        dialog.alignment_saved.connect(self._on_alignment_saved)
        dialog.tps_applied.connect(self._on_tps_applied)
        dialog.exec()

    def _on_alignment_saved(self, wsi_id: int, transform: dict) -> None:
        self.logger.info(f"Reloading project after alignment save for WSI {wsi_id}.")
        if self.current_project_id:
            self.load_project_details(self.current_project_id)

    def _on_manual_align_clicked(self) -> None:
        visible_infos = self.wsi_list_panel.get_visible_wsi_ids_and_paths()
        selected_ids = [info["id"] for info in visible_infos]

        if len(selected_ids) != 2:
            QMessageBox.warning(self, "Selection Error", "Please select (check) exactly two WSI files to align.")
            return

        wsi_files = {w.id: w for w in self.project_manager.get_wsi_files_by_project(self.current_project_id)}
        wsi1 = wsi_files.get(selected_ids[0])
        wsi2 = wsi_files.get(selected_ids[1])

        if not wsi1 or not wsi2:
            return

        ref_wsi = wsi1
        mov_wsi = wsi2

        if wsi2.is_locked and not wsi1.is_locked:
            ref_wsi = wsi2
            mov_wsi = wsi1

        if self._viewer is None:
            return

        t = self._viewer.get_slide_transform(mov_wsi.id)
        if t is None:
            QMessageBox.warning(self, "Error", "Could not retrieve transform from viewer.")
            return

        m00, m01, m02, m10, m11, m12 = t

        pos_x = 0.0
        pos_y = 0.0
        if mov_wsi.id in self._viewer._slides:
            pos = self._viewer._slides[mov_wsi.id].pos()
            pos_x = pos.x()
            pos_y = pos.y()

        turn_deg = self._viewer.get_turn_degree(mov_wsi.id) or 0.0

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.logger.info(f"Calculating Dice for manual alignment: REF={ref_wsi.id}, MOV={mov_wsi.id}")

            m02_with_pos = m02 + pos_x
            m12_with_pos = m12 + pos_y

            import numpy as np
            M_full = np.array([[m00, m01, m02_with_pos], [m10, m11, m12_with_pos]])

            dice = calculate_dice_for_transform(Path(ref_wsi.path), Path(mov_wsi.path), M_full)

            self.logger.info(f"Manual alignment Dice score: {dice:.4f}")
        except Exception as e:
            QApplication.restoreOverrideCursor()
            self.logger.exception("Error calculating Dice")
            QMessageBox.critical(self, "Error", f"Failed to calculate alignment quality: {e}")
            return
        finally:
            QApplication.restoreOverrideCursor()

        reply = QMessageBox.question(
            self,
            "Save Manual Alignment?",
            f"Save current alignment with Dice score of {dice:.4f}?\n\n"
            f"This will lock the moving slide and save the position.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )

        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            self.logger.info(f"Saving manual alignment for WSI {mov_wsi.id}")
            crud.update_wsi_transform(
                self.project_manager.db,
                mov_wsi.id,
                pos_x=pos_x,
                pos_y=pos_y,
                turn_degree=turn_deg,
                m00=m00, m01=m01, m02=m02,
                m10=m10, m11=m11, m12=m12,
            )

            transform_dict = {
                "m00": m00, "m01": m01, "m02": m02,
                "m10": m10, "m11": m11, "m12": m12,
            }
            self.project_manager.update_wsi_alignment(
                wsi_id=mov_wsi.id,
                ref_wsi_id=ref_wsi.id,
                transform_matrix=transform_dict,
                alignment_type="Manual",
                dice_coefficient=dice,
            )

            self.logger.info(f"Manual alignment saved to DB for WSI {mov_wsi.id}")
            QMessageBox.information(self, "Success", f"Manual alignment saved.\nDice coefficient: {dice:.4f}")

            if self.current_project_id:
                self.load_project_details(self.current_project_id)

        except Exception as e:
            self.logger.exception("Error during manual alignment")
            QMessageBox.critical(self, "Error", f"An error occurred: {e}")
        finally:
            QApplication.restoreOverrideCursor()

    def _on_manual_reset_clicked(self) -> None:
        visible_infos = self.wsi_list_panel.get_visible_wsi_ids_and_paths()
        selected_ids = [info["id"] for info in visible_infos]

        if not selected_ids:
            selected_ids = self.wsi_list_panel.get_selected_wsi_ids()

        if not selected_ids:
            QMessageBox.warning(self, "Selection Error", "Please select (check) slides to reset.")
            return

        msg = f"Reset {len(selected_ids)} slide(s)? This will unlock, reset position and clear alignment stats."
        if QMessageBox.question(self, "Confirm Reset", msg) != QMessageBox.StandardButton.Yes:
            return

        for wsi_id in selected_ids:
            self.project_manager.toggle_wsi_lock(wsi_id, False)

            if self._viewer:
                self._viewer.set_slide_transform(wsi_id, 1, 0, 0, 0, 1, 0)
                self._viewer.set_slide_position(wsi_id, 0, 0)
                self._viewer._turn_degrees[wsi_id] = 0.0

            crud.update_wsi_transform(
                self.project_manager.db,
                wsi_id,
                pos_x=0.0, pos_y=0.0, turn_degree=0.0,
                m00=1.0, m01=0.0, m02=0.0,
                m10=0.0, m11=1.0, m12=0.0,
            )

            from wsi_align_and_analyse.db.models import ProcessingStatWSI
            self.project_manager.db.query(ProcessingStatWSI).filter(
                ProcessingStatWSI.aligned_wsi_id == wsi_id
            ).delete()
            self.project_manager.db.commit()

        if self.current_project_id:
            self.load_project_details(self.current_project_id)

    def _on_tps_applied(self, moving_wsi_id: int, ref_wsi_id: int, warp_field) -> None:
        """Called when LandmarkDialog emits tps_applied."""
        checked_ids = [info["id"] for info in self.wsi_list_panel.get_visible_wsi_ids_and_paths()]
        selected_ids = self.wsi_list_panel.get_selected_wsi_ids()

        main_window = self.window()
        if hasattr(main_window, "viewer"):
            if warp_field is None:
                main_window.viewer.remove_tps_warp_field(ref_wsi_id, moving_wsi_id)
            else:
                main_window.viewer.register_tps_warp_field(ref_wsi_id, moving_wsi_id, warp_field)

        if warp_field is not None and not checked_ids:
            checked_ids = [ref_wsi_id, moving_wsi_id]
        if moving_wsi_id not in selected_ids:
            selected_ids = [moving_wsi_id]

        if self.current_project_id:
            self.load_project_details(self.current_project_id)
            self.wsi_list_panel.apply_ui_state(
                checked_ids=checked_ids,
                selected_ids=selected_ids,
            )

    def restore_tps_warp_fields(self) -> None:
        """Reconstruct TPSWarpField objects from DB and push to viewer.

        Called after a project is loaded so that warp fields saved in a
        previous session are available without re-opening LandmarkDialog.
        """
        from wsi_align_and_analyse.db import models as m
        from wsi_align_and_analyse.logic.warp_field import TPSWarpField

        main_window = self.window()
        viewer = getattr(main_window, "viewer", None)
        if viewer is None:
            return

        viewer.clear_tps_warp_fields()

        local_project_id = self.project_manager.get_local_project_id()
        rows = []
        if local_project_id is not None:
            rows = (
                self.project_manager.db.query(m.WsiTpsWarpField)
                .join(m.WsiFile, m.WsiTpsWarpField.moving_wsi_id == m.WsiFile.id)
                .filter(m.WsiFile.project_id == local_project_id)
                .all()
            )

        for row in rows:
            try:
                wf = TPSWarpField.from_dict(row.get_warp_data())
                viewer.register_tps_warp_field(row.ref_wsi_id, row.moving_wsi_id, wf)
                self.logger.info(
                    "Restored TPS warp field for ref_wsi_id=%d moving_wsi_id=%d (%d landmarks)",
                    row.ref_wsi_id, row.moving_wsi_id, row.n_landmarks,
                )
            except Exception as exc:
                self.logger.warning(
                    "Failed to restore TPS warp field for ref_wsi_id=%d moving_wsi_id=%d: %s",
                    row.ref_wsi_id, row.moving_wsi_id, exc,
                )

    def align_selected_slides(self, selected_ids: list[int]) -> None:
        """Callback to align two selected slides (auto alignment)."""
        if len(selected_ids) != 2:
            QMessageBox.warning(self, "Selection Error", "Please select exactly two slides to align.")
            return

        ref_id, mov_id = selected_ids[0], selected_ids[1]
        ref_path = Path(self.project_manager.get_wsi_file_by_id(ref_id).path)
        mov_path = Path(self.project_manager.get_wsi_file_by_id(mov_id).path)

        thumb_size = get_config().thumbnail.max_side_thumb
        M, dice = run_two_step_alignment(ref_path, mov_path, thumbnail_size=thumb_size)

        m00, m01, m02 = float(M[0, 0]), float(M[0, 1]), float(M[0, 2])
        m10, m11, m12 = float(M[1, 0]), float(M[1, 1]), float(M[1, 2])

        crud.update_wsi_transform(
            self.project_manager.db,
            mov_id,
            pos_x=0.0, pos_y=0.0, turn_degree=0.0,
            m00=m00, m01=m01, m02=m02,
            m10=m10, m11=m11, m12=m12,
        )

        self.update_wsi_transform.emit(mov_id, m00, m01, m02, m10, m11, m12)

        QMessageBox.information(self, "Alignment Result", f"Alignment complete.\nDice coefficient: {dice:.4f}")





