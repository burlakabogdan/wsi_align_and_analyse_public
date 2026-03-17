from __future__ import annotations
from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QCheckBox, 
    QDoubleSpinBox, QPushButton, QGridLayout
)
from PyQt6.QtGui import QKeySequence, QShortcut

class AlignmentPanel(QWidget):
    """Panel for manual and auto alignment controls."""
    
    move_slide = pyqtSignal(float, float)  # dx, dy
    rotate_slide = pyqtSignal(float)  # delta_deg
    auto_alignment_requested = pyqtSignal()
    align_manual_requested = pyqtSignal()
    reset_manual_requested = pyqtSignal()
    
    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._setup_ui()
        
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.manual_align_group = QGroupBox("Alignment")
        manual_layout = QVBoxLayout()

        # Add Auto Alignment button at the top
        self.auto_alignment_button = QPushButton("Auto Alignment")
        self.auto_alignment_button.clicked.connect(self.auto_alignment_requested.emit)
        manual_layout.addWidget(self.auto_alignment_button)

        self.use_manual_align_chk = QCheckBox("Use manual alignment")
        self.use_manual_align_chk.setChecked(False)
        manual_layout.addWidget(self.use_manual_align_chk)

        # row 2: spinbox + buttons
        controls_row = QHBoxLayout()

        # Step size spin box (used for both rotation and translation)
        self.step_spin = QDoubleSpinBox()
        self.step_spin.setRange(0.1, 100.0)  # pixels / degrees
        self.step_spin.setSingleStep(0.1)
        self.step_spin.setDecimals(1)
        self.step_spin.setValue(1.0)
        self.step_spin.setPrefix("Step: ")
        # spinbox disabled until manual alignment enabled
        self.step_spin.setEnabled(False)
        controls_row.addWidget(self.step_spin)

        self._rotate_left_btn = QPushButton("⟲")
        self._rotate_right_btn = QPushButton("⟳")
        # disabled by default
        for btn in (self._rotate_left_btn, self._rotate_right_btn):
            btn.setEnabled(False)
            controls_row.addWidget(btn)

        manual_layout.addLayout(controls_row)

        # ---------------- Movement buttons ----------------
        # Grid layout:   ↑
        #              ← ↓ →
        move_grid = QGridLayout()

        self._move_up_btn = QPushButton("↑")
        self._move_right_btn = QPushButton("→")
        self._move_down_btn = QPushButton("↓")
        self._move_left_btn = QPushButton("←")

        # Position buttons
        move_grid.addWidget(self._move_up_btn, 0, 1)
        move_grid.addWidget(self._move_left_btn, 1, 0)
        move_grid.addWidget(self._move_down_btn, 1, 1)
        move_grid.addWidget(self._move_right_btn, 1, 2)

        for btn in (self._move_up_btn, self._move_right_btn, self._move_down_btn, self._move_left_btn):
            btn.setEnabled(False)

        # Enable/disable with checkbox
        self.use_manual_align_chk.toggled.connect(self._move_up_btn.setEnabled)
        self.use_manual_align_chk.toggled.connect(self._move_right_btn.setEnabled)
        self.use_manual_align_chk.toggled.connect(self._move_down_btn.setEnabled)
        self.use_manual_align_chk.toggled.connect(self._move_left_btn.setEnabled)

        # Connect movement handlers
        self._move_up_btn.clicked.connect(lambda: self._move_active_slide(0, -self.step_spin.value()))
        self._move_down_btn.clicked.connect(lambda: self._move_active_slide(0, +self.step_spin.value()))
        self._move_left_btn.clicked.connect(lambda: self._move_active_slide(-self.step_spin.value(), 0))
        self._move_right_btn.clicked.connect(lambda: self._move_active_slide(+self.step_spin.value(), 0))

        manual_layout.addLayout(move_grid)

        # Enable/disable buttons with checkbox
        self.use_manual_align_chk.toggled.connect(self._rotate_left_btn.setEnabled)
        self.use_manual_align_chk.toggled.connect(self._rotate_right_btn.setEnabled)
        self.use_manual_align_chk.toggled.connect(self.step_spin.setEnabled)

        # Handlers for rotation buttons
        self._rotate_left_btn.clicked.connect(lambda: self._rotate_active_slide(-self.step_spin.value()))
        self._rotate_right_btn.clicked.connect(lambda: self._rotate_active_slide(+self.step_spin.value()))

        # ---------------- Keyboard shortcuts (arrow keys) ----------------
        # Trigger the same move logic when checkbox enabled
        def _make_shortcut(key, dx, dy):
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(lambda: self._on_key_move(dx, dy))
            return sc

        self._sc_up = _make_shortcut(Qt.Key.Key_Up, 0, -1)
        self._sc_down = _make_shortcut(Qt.Key.Key_Down, 0, 1)
        self._sc_left = _make_shortcut(Qt.Key.Key_Left, -1, 0)
        self._sc_right = _make_shortcut(Qt.Key.Key_Right, 1, 0)

        # Store to prevent garbage-collection
        self._arrow_shortcuts = [
            self._sc_up,
            self._sc_down,
            self._sc_left,
            self._sc_right,
        ]

        # Add Align and Reset buttons
        action_buttons_layout = QHBoxLayout()
        self.align_btn = QPushButton("Align")
        self.reset_btn = QPushButton("Reset")
        
        self.align_btn.setEnabled(False)
        self.reset_btn.setEnabled(True) # Reset should be available if we want to reset position even without manual mode? 
        # Requirement says: "align - button active because use manual alignment active". 
        # "reset - reverse action". 
        # Let's follow the pattern: disable align if manual not active. 
        # Reset might be useful always, but let's stick to the group logic or user request.
        # User said: "align (button active because active use manual alignment)".
        # For reset, it says "reverse action".
        # I will enable them when manual alignment is checked, similar to other controls.
        self.reset_btn.setEnabled(False)

        self.use_manual_align_chk.toggled.connect(self.align_btn.setEnabled)
        self.use_manual_align_chk.toggled.connect(self.reset_btn.setEnabled)

        self.align_btn.clicked.connect(self.align_manual_requested.emit)
        self.reset_btn.clicked.connect(self.reset_manual_requested.emit)

        action_buttons_layout.addWidget(self.align_btn)
        action_buttons_layout.addWidget(self.reset_btn)
        manual_layout.addLayout(action_buttons_layout)

        self.manual_align_group.setLayout(manual_layout)
        layout.addWidget(self.manual_align_group)

    def _move_active_slide(self, dx: float, dy: float):
        self.move_slide.emit(dx, dy)

    def _rotate_active_slide(self, delta_deg: float):
        self.rotate_slide.emit(delta_deg)

    def _on_key_move(self, dx_sign: int, dy_sign: int):
        """Handle arrow key shortcuts to move active slide by step_spin."""
        if not self.use_manual_align_chk.isChecked():
            return  # only when manual alignment enabled

        step = self.step_spin.value()
        self._move_active_slide(dx_sign * step, dy_sign * step)
