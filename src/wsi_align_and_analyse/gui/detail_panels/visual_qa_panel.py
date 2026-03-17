"""Visual QA Panel — UI controls for Visual QA modes.

Exposes:
- Mode selector: Normal / RGB Overlay / Checkerboard
- Opacity sliders (Ref + Mov) for Overlay mode
- Cell-size spinbox + grid offset arrows for Checkerboard mode
- Landmark section: load CSV, display TRE
"""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from wsi_align_and_analyse.viewer.view_mode import ViewMode
from wsi_align_and_analyse.logic.visual_qa import describe_jacobian_stats
import logging

log = logging.getLogger(__name__)


class VisualQaPanel(QWidget):
    """Control panel for Visual QA rendering modes."""

    # --- Signals consumed by SlideViewer via DetailPanel wiring ---
    mode_changed = pyqtSignal(object)          # ViewMode enum value
    opacity_ref_changed = pyqtSignal(float)    # 0.0–1.0
    opacity_mov_changed = pyqtSignal(float)    # 0.0–1.0
    cell_size_changed = pyqtSignal(int)        # pixels (64–1024)
    grid_offset_changed = pyqtSignal(int, int) # offset_x, offset_y
    flashlight_radius_changed = pyqtSignal(int)  # spotlight radius in screen pixels
    deform_grid_deformed_changed = pyqtSignal(bool)  # True = deformed, False = regular
    deform_grid_spacing_changed = pyqtSignal(int)  # pixels between deformation-grid lines
    jacobian_requested = pyqtSignal()          # user clicked "Compute Jacobian Map"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        self._grid_offset_x: int = 0
        self._grid_offset_y: int = 0

        # ------------------------------------------------------------------ #
        #  Mode selector                                                       #
        # ------------------------------------------------------------------ #
        mode_layout = QHBoxLayout()
        mode_label = QLabel("Mode:")
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("Normal",           ViewMode.NORMAL)
        self._mode_combo.addItem("RGB Overlay",      ViewMode.OVERLAY)
        self._mode_combo.addItem("Checkerboard",     ViewMode.CHECKERBOARD)
        self._mode_combo.addItem("Jacobian Map",     ViewMode.JACOBIAN)
        self._mode_combo.addItem("TPS Deformation Grid", ViewMode.DEFORM_GRID)
        self._mode_combo.addItem("Flashlight",       ViewMode.FLASHLIGHT)
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_layout.addWidget(mode_label)
        mode_layout.addWidget(self._mode_combo, 1)

        # ------------------------------------------------------------------ #
        #  Overlay controls                                                    #
        # ------------------------------------------------------------------ #
        self._overlay_group = QGroupBox("Overlay settings")
        overlay_grid = QGridLayout()

        ref_opacity_tip = (
            "Opacity of the reference slide in RGB Overlay.\n"
            "100% = full red channel, 0% = reference hidden."
        )
        ref_label = QLabel("Ref opacity:")
        ref_label.setToolTip(ref_opacity_tip)
        overlay_grid.addWidget(ref_label, 0, 0)
        self._slider_ref = QSlider(Qt.Orientation.Horizontal)
        self._slider_ref.setRange(0, 100)
        self._slider_ref.setValue(100)
        self._slider_ref.setToolTip(ref_opacity_tip)
        self._slider_ref.valueChanged.connect(
            lambda v: self.opacity_ref_changed.emit(v / 100.0)
        )
        overlay_grid.addWidget(self._slider_ref, 0, 1)
        self._lbl_ref = QLabel("100%")
        self._lbl_ref.setFixedWidth(36)
        self._lbl_ref.setToolTip(ref_opacity_tip)
        self._slider_ref.valueChanged.connect(
            lambda v: self._lbl_ref.setText(f"{v}%")
        )
        overlay_grid.addWidget(self._lbl_ref, 0, 2)

        mov_opacity_tip = (
            "Opacity of the moving/registered slide in RGB Overlay.\n"
            "100% = full green channel, 0% = moving slide hidden."
        )
        mov_label = QLabel("Mov opacity:")
        mov_label.setToolTip(mov_opacity_tip)
        overlay_grid.addWidget(mov_label, 1, 0)
        self._slider_mov = QSlider(Qt.Orientation.Horizontal)
        self._slider_mov.setRange(0, 100)
        self._slider_mov.setValue(100)
        self._slider_mov.setToolTip(mov_opacity_tip)
        self._slider_mov.valueChanged.connect(
            lambda v: self.opacity_mov_changed.emit(v / 100.0)
        )
        overlay_grid.addWidget(self._slider_mov, 1, 1)
        self._lbl_mov = QLabel("100%")
        self._lbl_mov.setFixedWidth(36)
        self._lbl_mov.setToolTip(mov_opacity_tip)
        self._slider_mov.valueChanged.connect(
            lambda v: self._lbl_mov.setText(f"{v}%")
        )
        overlay_grid.addWidget(self._lbl_mov, 1, 2)

        self._overlay_group.setLayout(overlay_grid)

        # ------------------------------------------------------------------ #
        #  Checkerboard controls                                               #
        # ------------------------------------------------------------------ #
        self._checker_group = QGroupBox("Checkerboard settings")
        checker_layout = QVBoxLayout()

        cell_row = QHBoxLayout()
        cell_row.addWidget(QLabel("Cell size (px):"))
        self._spin_cell = QSpinBox()
        self._spin_cell.setRange(64, 1024)
        self._spin_cell.setValue(256)
        self._spin_cell.setSingleStep(64)
        self._spin_cell.setToolTip("Checkerboard cell size in pixels (64–1024)")
        self._spin_cell.valueChanged.connect(self.cell_size_changed.emit)
        cell_row.addWidget(self._spin_cell)
        cell_row.addStretch()
        checker_layout.addLayout(cell_row)

        # Grid-shift arrows (4-directional)
        shift_grid_tip = (
            "Shift the checkerboard grid over the already aligned slides.\n"
            "This moves only the checkerboard cell boundaries, not the slide positions."
        )
        shift_label = QLabel("Shift grid:")
        shift_label.setToolTip(shift_grid_tip)
        checker_layout.addWidget(shift_label)
        arrow_layout = QGridLayout()
        self._btn_up    = QPushButton("▲")
        self._btn_down  = QPushButton("▼")
        self._btn_left  = QPushButton("◀")
        self._btn_right = QPushButton("▶")
        self._btn_reset = QPushButton("⊙")
        for btn in (self._btn_up, self._btn_down, self._btn_left,
                    self._btn_right, self._btn_reset):
            btn.setFixedSize(28, 28)
            btn.setToolTip(shift_grid_tip)
        arrow_layout.addWidget(self._btn_up,    0, 1)
        arrow_layout.addWidget(self._btn_left,  1, 0)
        arrow_layout.addWidget(self._btn_reset, 1, 1)
        arrow_layout.addWidget(self._btn_right, 1, 2)
        arrow_layout.addWidget(self._btn_down,  2, 1)
        checker_layout.addLayout(arrow_layout)

        self._btn_up.clicked.connect(lambda: self._shift_grid(0, -self._spin_cell.value()))
        self._btn_down.clicked.connect(lambda: self._shift_grid(0, self._spin_cell.value()))
        self._btn_left.clicked.connect(lambda: self._shift_grid(-self._spin_cell.value(), 0))
        self._btn_right.clicked.connect(lambda: self._shift_grid(self._spin_cell.value(), 0))
        self._btn_reset.clicked.connect(lambda: self._shift_grid(
            -self._grid_offset_x, -self._grid_offset_y, reset=True
        ))

        self._checker_group.setLayout(checker_layout)

        # ------------------------------------------------------------------ #
        #  Jacobian Map controls                                               #
        # ------------------------------------------------------------------ #
        self._jacobian_group = QGroupBox("Jacobian Analysis")
        jac_layout = QVBoxLayout()

        jacobian_mode_tip = (
            "Jacobian Map visualizes how the TPS warp locally changes area.\n"
            "The heatmap is overlaid on the tissue preview, with dynamic contrast from the "
            "current ROI.\n"
            "Blue = compression (J < 1), light gray = near-rigid / stable (J ? 1), "
            "red = expansion (J > 1), black = fold / topology inversion (J ? 0).\n"
            "Amber contours mark regions where |J-1| exceeds the local significance threshold."
        )

        self._btn_compute_jacobian = QPushButton("Compute Jacobian Map")
        self._btn_compute_jacobian.setToolTip(
            jacobian_mode_tip
            + "\n\nCompute summary statistics for the current TPS warp field.\n"
            "Requires a TPS alignment to be active."
        )
        self._btn_compute_jacobian.clicked.connect(self._on_compute_jacobian)
        jac_layout.addWidget(self._btn_compute_jacobian)

        self._lbl_jac_info = QLabel("Heatmap overlay over landmark ROI (not the whole slide).")
        self._lbl_jac_info.setStyleSheet("color: gray; font-size: 10px;")
        self._lbl_jac_info.setWordWrap(True)
        self._lbl_jac_info.setToolTip(
            jacobian_mode_tip
            + "\n\nThe map is computed only around the landmark ROI for speed, "
            "so it is a local preview, not a whole-slide analysis.\n"
            "If the map looks uniformly light gray, the warp is almost rigid in that ROI."
        )
        jac_layout.addWidget(self._lbl_jac_info)

        self._lbl_jac_legend = QLabel(
            '<span style="background:#4A6CF7; color:#4A6CF7;">__</span> '
            'Compression (J&lt;1) &nbsp; '
            '<span style="background:#E8E8E8; color:#E8E8E8; border:1px solid #999;">__</span> '
            'Stable (J≈1) &nbsp; '
            '<span style="background:#D94B4B; color:#D94B4B;">__</span> '
            'Expansion (J&gt;1) &nbsp; '
            '<span style="background:#000000; color:#000000;">__</span> '
            'Fold (J≤0)'
        )
        self._lbl_jac_legend.setWordWrap(True)
        self._lbl_jac_legend.setStyleSheet("font-size: 10px; color: #444;")
        self._lbl_jac_legend.setToolTip(
            jacobian_mode_tip
            + "\n\nThe neutral color is intentionally visible so a near-rigid warp does not "
            "look like a blank screen."
        )
        jac_layout.addWidget(self._lbl_jac_legend)

        self._lbl_jac_hint = QLabel(
            "Blue = local squeeze, red = local stretch, gray = near-rigid. "
            "Use Overlay or Checkerboard to judge alignment quality."
        )
        self._lbl_jac_hint.setWordWrap(True)
        self._lbl_jac_hint.setStyleSheet("font-size: 10px; color: #555;")
        self._lbl_jac_hint.setToolTip(
            "Jacobian shows deformation cost, not overlap quality.\n"
            "Read Overlay or Checkerboard for visual alignment quality; read Jacobian for how strongly the warp bends space."
        )
        jac_layout.addWidget(self._lbl_jac_hint)

        self._lbl_jac_summary = QLabel("Summary: Compute Jacobian to inspect local area change.")
        self._lbl_jac_summary.setWordWrap(True)
        self._lbl_jac_summary.setStyleSheet("font-size: 10px; color: #444;")
        self._lbl_jac_summary.setToolTip(
            "Short interpretation of the current Jacobian ROI.\n"
            "Use it as a quick reading aid before inspecting min/max/folds."
        )
        jac_layout.addWidget(self._lbl_jac_summary)

        self._lbl_jac_mean  = QLabel("Mean J: —")
        self._lbl_jac_min   = QLabel("Min J:  —")
        self._lbl_jac_max   = QLabel("Max J:  —")
        self._lbl_jac_folds = QLabel("Folds:  —")
        self._lbl_jac_mean.setToolTip(
            "Average Jacobian over the preview ROI.\n"
            "≈1 means area is preserved on average, <1 means net compression, >1 means net expansion."
        )
        self._lbl_jac_min.setToolTip(
            "Minimum local Jacobian in the preview ROI.\n"
            "This is the worst local compression. J ≤ 0 means a fold / topology inversion."
        )
        self._lbl_jac_max.setToolTip(
            "Maximum local Jacobian in the preview ROI.\n"
            "Higher values indicate stronger local expansion."
        )
        self._lbl_jac_folds.setToolTip(
            "Pixels where J ≤ 0.\n"
            "Any fold means the warp locally inverts topology and is considered critical."
        )
        for lbl in (self._lbl_jac_mean, self._lbl_jac_min,
                    self._lbl_jac_max,  self._lbl_jac_folds):
            jac_layout.addWidget(lbl)

        self._jacobian_group.setLayout(jac_layout)

        # ------------------------------------------------------------------ #
        #  Deformation Grid controls                                           #
        # ------------------------------------------------------------------ #
        self._deform_group = QGroupBox("TPS Deformation Grid settings")
        deform_layout = QVBoxLayout()
        deform_tip = (
            "Shows the moving slide with a grid overlay.\n"
            "Regular grid = baseline straight grid.\n"
            "TPS-warped grid = the same grid bent by the current TPS warp field.\n"
            "Use this mode to inspect where the warp bends space, not to judge image overlap."
        )
        self._deform_group.setToolTip(deform_tip)

        self._lbl_deform_info = QLabel(
            "Visualizes how the TPS warp bends space on the moving slide."
        )
        self._lbl_deform_info.setWordWrap(True)
        self._lbl_deform_info.setStyleSheet("color: gray; font-size: 10px;")
        self._lbl_deform_info.setToolTip(
            deform_tip
            + "\n\nStraight white grid = baseline.\n"
            "Bent yellow grid = TPS deformation field.\n"
            "More curvature means stronger local non-rigid deformation."
        )
        deform_layout.addWidget(self._lbl_deform_info)

        spacing_row = QHBoxLayout()
        spacing_label = QLabel("Grid spacing (px):")
        spacing_tip = (
            "Distance between deformation-grid lines in slide pixels.\n"
            "Smaller values show more detail; larger values show the global trend more clearly."
        )
        spacing_label.setToolTip(spacing_tip)
        spacing_row.addWidget(spacing_label)
        self._spin_deform_spacing = QSpinBox()
        self._spin_deform_spacing.setRange(32, 1024)
        self._spin_deform_spacing.setValue(256)
        self._spin_deform_spacing.setSingleStep(32)
        self._spin_deform_spacing.setToolTip(spacing_tip)
        self._spin_deform_spacing.valueChanged.connect(self.deform_grid_spacing_changed.emit)
        spacing_row.addWidget(self._spin_deform_spacing)
        spacing_row.addStretch()
        deform_layout.addLayout(spacing_row)

        self._radio_regular  = QRadioButton("Regular grid")
        self._radio_deformed = QRadioButton("TPS-warped grid")
        self._radio_regular.setToolTip(
            "Draw a straight reference grid on the moving slide.\n"
            "Use this as a baseline before switching to the TPS-warped grid."
        )
        self._radio_deformed.setToolTip(
            "Bend the grid using the active TPS warp field.\n"
            "Compare against the regular grid to see where the warp compresses, expands, or curves space."
        )
        self._radio_regular.setChecked(True)
        self._deform_btn_group = QButtonGroup(self)
        self._deform_btn_group.addButton(self._radio_regular,  0)
        self._deform_btn_group.addButton(self._radio_deformed, 1)
        self._deform_btn_group.idClicked.connect(
            lambda bid: self.deform_grid_deformed_changed.emit(bid == 1)
        )
        deform_layout.addWidget(self._radio_regular)
        deform_layout.addWidget(self._radio_deformed)
        self._deform_group.setLayout(deform_layout)

        # ------------------------------------------------------------------ #
        #  Flashlight controls                                                 #
        # ------------------------------------------------------------------ #
        self._flashlight_group = QGroupBox("Flashlight settings")
        fl_layout = QHBoxLayout()
        fl_layout.addWidget(QLabel("Radius (px):"))
        self._spin_flashlight_radius = QSpinBox()
        self._spin_flashlight_radius.setRange(32, 1024)
        self._spin_flashlight_radius.setValue(200)
        self._spin_flashlight_radius.setSingleStep(32)
        self._spin_flashlight_radius.setToolTip(
            "Radius of the flashlight spotlight in screen pixels"
        )
        self._spin_flashlight_radius.valueChanged.connect(
            self.flashlight_radius_changed.emit
        )
        fl_layout.addWidget(self._spin_flashlight_radius)
        fl_layout.addStretch()
        self._flashlight_group.setLayout(fl_layout)

        # ------------------------------------------------------------------ #
        #  Main layout                                                         #
        # ------------------------------------------------------------------ #
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addLayout(mode_layout)
        main_layout.addWidget(self._overlay_group)
        main_layout.addWidget(self._checker_group)
        main_layout.addWidget(self._jacobian_group)
        main_layout.addWidget(self._deform_group)
        main_layout.addWidget(self._flashlight_group)
        self.setLayout(main_layout)

        # Apply initial state (Normal mode)
        self._update_visible_controls(ViewMode.NORMAL)

    # ------------------------------------------------------------------ #
    #  Slots                                                               #
    # ------------------------------------------------------------------ #

    def _on_mode_changed(self, index: int) -> None:
        mode: ViewMode = self._mode_combo.itemData(index)
        self._update_visible_controls(mode)
        self.mode_changed.emit(mode)

    def _update_visible_controls(self, mode: ViewMode) -> None:
        self._overlay_group.setVisible(mode == ViewMode.OVERLAY)
        self._checker_group.setVisible(mode == ViewMode.CHECKERBOARD)
        self._jacobian_group.setVisible(mode == ViewMode.JACOBIAN)
        self._deform_group.setVisible(mode == ViewMode.DEFORM_GRID)
        self._flashlight_group.setVisible(mode == ViewMode.FLASHLIGHT)

    def _shift_grid(self, dx: int, dy: int, *, reset: bool = False) -> None:
        if reset:
            self._grid_offset_x = 0
            self._grid_offset_y = 0
        else:
            self._grid_offset_x += dx
            self._grid_offset_y += dy
        self.grid_offset_changed.emit(self._grid_offset_x, self._grid_offset_y)

    # ------------------------------------------------------------------ #
    #  Public setters (called from DetailPanel when viewer state changes)  #
    # ------------------------------------------------------------------ #

    def _on_compute_jacobian(self) -> None:
        """Emit signal so the detail panel can compute & display the Jacobian map."""
        self.jacobian_requested.emit()

    def update_jacobian_stats(self, stats: dict) -> None:
        """Update Jacobian statistics labels from a classify_jacobian() result dict."""
        summary = describe_jacobian_stats(stats)
        self._lbl_jac_summary.setText(f"Summary: {summary}")
        self._lbl_jac_mean.setText(f"Mean J: {stats.get('mean_j', 0):.4f}")
        self._lbl_jac_min.setText(f"Min J:  {stats.get('min_j', 0):.4f}")
        self._lbl_jac_max.setText(f"Max J:  {stats.get('max_j', 0):.4f}")
        n_folds = stats.get('n_fold', 0)
        pct = stats.get('pct_fold', 0.0)
        fold_text = f"Folds:  {n_folds} ({pct:.2f}%)"
        self._lbl_jac_folds.setText(fold_text)
        if stats.get('has_folds', False):
            self._lbl_jac_folds.setStyleSheet("color: red; font-weight: bold;")
        else:
            self._lbl_jac_folds.setStyleSheet("")

        self._lbl_jac_info.setToolTip(
            "Jacobian heatmap of the current TPS warp.\n"
            "Blue = compression (J < 1), light gray = near-rigid / stable (J ≈ 1), "
            "red = expansion (J > 1), black = fold (J ≤ 0).\n\n"
            "If the map looks uniformly light gray, the warp is almost rigid in this ROI.\n\n"
            f"ROI: {stats.get('roi_width', '—')}×{stats.get('roi_height', '—')} px at "
            f"({stats.get('roi_origin_x', '—')}, {stats.get('roi_origin_y', '—')})\n"
            f"Sampling step: {stats.get('roi_step_px', '—')} px"
        )
        self._lbl_jac_mean.setToolTip(
            f"Average Jacobian over the preview ROI: {stats.get('mean_j', 0):.4f}.\n"
            "≈1 means area is preserved on average, <1 means net compression, >1 means net expansion."
        )
        self._lbl_jac_min.setToolTip(
            f"Minimum local Jacobian: {stats.get('min_j', 0):.4f}.\n"
            "This is the worst local compression. J ≤ 0 means a fold / topology inversion."
        )
        self._lbl_jac_max.setToolTip(
            f"Maximum local Jacobian: {stats.get('max_j', 0):.4f}.\n"
            "Higher values indicate stronger local expansion."
        )
        self._lbl_jac_folds.setToolTip(
            f"Fold pixels: {stats.get('n_fold', 0)} ({stats.get('pct_fold', 0.0):.2f}%).\n"
            "Folds are locations where J ≤ 0 and the deformation locally inverts topology."
        )

    def reset_to_normal(self) -> None:
        """Programmatically switch back to Normal mode."""
        self._mode_combo.setCurrentIndex(0)
