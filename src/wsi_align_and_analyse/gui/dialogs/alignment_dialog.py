from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional
import logging
import os

import numpy as np
from PyQt6.QtCore import QThreadPool, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...logic import ProjectManager
from ...logic.aligners import discover_aligners
from ..runnables import AlignmentRunnable

if TYPE_CHECKING:
    from ...db.models import WsiFile

log = logging.getLogger(__name__)


class AlignmentDialog(QDialog):
    """Dialog for configuring and running WSI alignment."""

    alignment_saved = pyqtSignal(int, dict)
    tps_applied = pyqtSignal(int, int, object)

    def __init__(
        self,
        project_manager: ProjectManager,
        project_id: int,
        initial_ref_wsi_id: int | None = None,
        initial_mov_wsi_id: int | None = None,
        viewer=None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.pm = project_manager
        self.project_id = project_id
        self.viewer = viewer
        self._initial_ref_wsi_id = initial_ref_wsi_id
        self._initial_mov_wsi_id = initial_mov_wsi_id
        self.wsi_files: List[WsiFile] = []
        self.aligners = {}
        self.thread_pool = QThreadPool.globalInstance()

        self.setWindowTitle("Auto-Alignment")
        self.setMinimumWidth(450)

        self.status_label = QLabel("")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.ref_wsi_combo = QComboBox()
        self.mov_wsi_combo = QComboBox()
        self.mode_combo = QComboBox()

        self.align_button = QPushButton("Align")
        self.align_button.clicked.connect(self._on_align_clicked)

        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        button_box.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        form_layout = QFormLayout()
        form_layout.addRow("Reference WSI:", self.ref_wsi_combo)
        form_layout.addRow("Moving WSI:", self.mov_wsi_combo)
        form_layout.addRow("Method:", self.mode_combo)

        layout.addLayout(form_layout)
        layout.addWidget(self.status_label)
        layout.addWidget(self.align_button)
        layout.addWidget(button_box)

        self._load_aligners()
        self._load_wsi_files()

    def _load_wsi_files(self) -> None:
        self.wsi_files = self.pm.get_wsi_files_by_project(self.project_id)
        for combo in [self.ref_wsi_combo, self.mov_wsi_combo]:
            combo.clear()
            for wsi in self.wsi_files:
                combo.addItem(os.path.basename(wsi.path), userData=wsi.id)

        if self._initial_ref_wsi_id is not None:
            ref_idx = self.ref_wsi_combo.findData(self._initial_ref_wsi_id)
            if ref_idx >= 0:
                self.ref_wsi_combo.setCurrentIndex(ref_idx)

        if self._initial_mov_wsi_id is not None:
            mov_idx = self.mov_wsi_combo.findData(self._initial_mov_wsi_id)
            if mov_idx >= 0:
                self.mov_wsi_combo.setCurrentIndex(mov_idx)
        elif len(self.wsi_files) > 1:
            self.mov_wsi_combo.setCurrentIndex(1)

    def _load_aligners(self) -> None:
        self.aligners = discover_aligners()
        self.mode_combo.clear()

        for identifier, aligner in self.aligners.items():
            self.mode_combo.addItem(aligner.name, userData=identifier)

        if not self.aligners:
            self.mode_combo.addItem("No aligners available", userData=None)
            self.align_button.setEnabled(False)
            log.warning("No alignment plugins found!")

    def _initial_moving_class_visibility(self, moving_wsi_id: int) -> dict[str, bool]:
        parent = self.parent()
        layer_settings = getattr(parent, "_layer_settings", None)
        if not isinstance(layer_settings, dict):
            return {}
        settings = layer_settings.get(int(moving_wsi_id), {})
        visibility = settings.get("class_visibility", {})
        if not isinstance(visibility, dict):
            return {}
        return {str(name): bool(value) for name, value in visibility.items()}

    def _viewer_affine_fullres(self, moving_wsi_id: int) -> np.ndarray | None:
        if self.viewer is None or not hasattr(self.viewer, "get_slide_transform"):
            return None
        transform = self.viewer.get_slide_transform(moving_wsi_id)
        if transform is None:
            return None
        m00, m01, m02, m10, m11, m12 = transform
        pos_x = 0.0
        pos_y = 0.0
        slides = getattr(self.viewer, "_slides", {})
        if moving_wsi_id in slides:
            pos = slides[moving_wsi_id].pos()
            pos_x = float(pos.x())
            pos_y = float(pos.y())
        return np.array(
            [[float(m00), float(m01), float(m02) + pos_x], [float(m10), float(m11), float(m12) + pos_y]],
            dtype=np.float64,
        )

    @staticmethod
    def _db_affine_fullres(mov_wsi) -> np.ndarray:
        return np.array(
            [
                [float(mov_wsi.m00), float(mov_wsi.m01), float(mov_wsi.m02) + float(mov_wsi.pos_x)],
                [float(mov_wsi.m10), float(mov_wsi.m11), float(mov_wsi.m12) + float(mov_wsi.pos_y)],
            ],
            dtype=np.float64,
        )

    def _initial_landmark_affine(self, mov_wsi, ref_wsi_id: int) -> np.ndarray | None:
        if not self.pm.has_saved_manual_alignment(mov_wsi.id, ref_wsi_id):
            return None
        viewer_affine = self._viewer_affine_fullres(mov_wsi.id)
        if viewer_affine is not None:
            return viewer_affine
        return self._db_affine_fullres(mov_wsi)

    def _forward_tps_applied(self, moving_wsi_id: int, ref_wsi_id: int, warp_field) -> None:
        self.tps_applied.emit(moving_wsi_id, ref_wsi_id, warp_field)

    def _on_align_clicked(self) -> None:
        ref_id = self.ref_wsi_combo.currentData()
        mov_id = self.mov_wsi_combo.currentData()

        if ref_id is None or mov_id is None:
            QMessageBox.warning(self, "Selection Error", "Please select both a reference and a moving WSI.")
            return

        if ref_id == mov_id:
            QMessageBox.warning(self, "Selection Error", "Reference and moving WSI cannot be the same.")
            return

        ref_wsi = self.pm.get_wsi_file_by_id(ref_id)
        mov_wsi = self.pm.get_wsi_file_by_id(mov_id)

        if not ref_wsi or not mov_wsi:
            QMessageBox.critical(self, "Error", "Could not retrieve WSI file data from the database.")
            return

        aligner_id = self.mode_combo.currentData()
        if aligner_id is None or aligner_id not in self.aligners:
            QMessageBox.critical(self, "Error", "No valid alignment method selected.")
            return

        aligner = self.aligners[aligner_id]

        if aligner.requires_landmarks:
            from ..dialogs.landmark_dialog import LandmarkDialog

            dlg = LandmarkDialog(
                project_manager=self.pm,
                moving_wsi_id=mov_id,
                ref_wsi_id=ref_id,
                ref_path=ref_wsi.path,
                mov_path=mov_wsi.path,
                initial_affine_fullres=self._initial_landmark_affine(mov_wsi, ref_id),
                initial_moving_class_visibility=self._initial_moving_class_visibility(mov_id),
                parent=self,
            )
            dlg.tps_applied.connect(self._forward_tps_applied)
            dlg.exec()
            return

        ref_path: Path = Path(ref_wsi.path)
        mov_path: Path = Path(mov_wsi.path)

        ref_cache_dir: Optional[Path] = None
        mov_cache_dir: Optional[Path] = None

        if self.pm.feature_cache_manager:
            ref_cache_dir = self.pm.feature_cache_manager.get_wsi_cache_dir(ref_id)
            mov_cache_dir = self.pm.feature_cache_manager.get_wsi_cache_dir(mov_id)

        self.align_button.setEnabled(False)
        self.status_label.setText(f"Aligning... (using {aligner.name})")

        runnable = AlignmentRunnable(
            aligner=aligner,
            ref_path=ref_path,
            mov_path=mov_path,
            ref_cache_dir=ref_cache_dir,
            mov_cache_dir=mov_cache_dir,
        )

        runnable.signals.result.connect(self._on_alignment_result)
        runnable.signals.error.connect(self._on_alignment_error)
        runnable.signals.finished.connect(self._on_alignment_finished)

        self.thread_pool.start(runnable)

    def _on_alignment_result(self, transform: object, dice: float) -> None:
        from ...logic.warp_field import AffineWarpField

        log.info(f"Async alignment finished. Dice: {dice:.4f}")

        reply = QMessageBox.question(
            self,
            "Alignment Complete",
            f"Alignment finished with a Dice score of {dice:.4f}.\n\n"
            f"Do you want to save this new alignment?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )

        if reply == QMessageBox.StandardButton.Yes:
            if isinstance(transform, AffineWarpField):
                m00, m01, m02, m10, m11, m12 = transform.to_flat()
            elif isinstance(transform, np.ndarray):
                t = np.asarray(transform)
                m00, m01, m02 = float(t[0, 0]), float(t[0, 1]), float(t[0, 2])
                m10, m11, m12 = float(t[1, 0]), float(t[1, 1]), float(t[1, 2])
            else:
                log.error(f"Unexpected transform type: {type(transform)}")
                QMessageBox.critical(self, "Error", "Unexpected transform type returned by aligner.")
                return

            transform_dict = {
                "m00": m00,
                "m01": m01,
                "m02": m02,
                "m10": m10,
                "m11": m11,
                "m12": m12,
            }

            mov_id = self.mov_wsi_combo.currentData()
            ref_id = self.ref_wsi_combo.currentData()
            aligner_id = self.mode_combo.currentData()
            aligner_name = self.aligners[aligner_id].name

            ok = self.pm.update_wsi_alignment(
                wsi_id=mov_id,
                ref_wsi_id=ref_id,
                transform_matrix=transform_dict,
                alignment_type=aligner_name,
                dice_coefficient=dice,
            )

            if ok:
                QMessageBox.information(self, "Success", "Alignment saved successfully.")
                self.alignment_saved.emit(mov_id, transform_dict)
                self.accept()
            else:
                QMessageBox.critical(self, "Database Error", "Failed to save alignment data.")

    def _on_alignment_error(self, error_msg: str) -> None:
        QMessageBox.critical(self, "Alignment Error", f"An error occurred during alignment:\n{error_msg}")
        self.status_label.setText("Alignment failed.")

    def _on_alignment_finished(self) -> None:
        self.align_button.setEnabled(True)
        self.status_label.setText("")





