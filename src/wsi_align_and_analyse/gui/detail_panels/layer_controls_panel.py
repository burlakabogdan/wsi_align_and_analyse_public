from __future__ import annotations
from typing import Optional, List, Dict, Any
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal, QPoint
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QCheckBox, 
    QSlider, QLabel, QListWidget, QListWidgetItem, QMenu, 
    QAbstractItemView, QPushButton, QFrame, QProgressBar
)
from PyQt6.QtGui import QIcon, QColor, QPixmap, QPainter

# from wsi_align_and_analyse.utils.profiler_decorator import profile_function

class LayerControlsPanel(QWidget):
    """Panel for controlling layer properties like opacity, gamma, and classes."""
    
    opacity_changed = pyqtSignal(int)  # value 0-100
    gamma_changed = pyqtSignal(int)  # value 10-300
    show_features_toggled = pyqtSignal(bool)
    highlight_class_requested = pyqtSignal(str)  # class_name or None
    edit_class_requested = pyqtSignal(str)  # class_name
    remove_class_requested = pyqtSignal(str)  # class_name
    class_clicked = pyqtSignal(str)  # class_name
    
    class_visibility_changed = pyqtSignal(str, bool)  # class_name, visible
    all_classes_visibility_changed = pyqtSignal(bool)  # visible (True=all, False=none)

    def __init__(self, parent: Optional[QWidget] = None, *, classes_only: bool = False):
        super().__init__(parent)
        self._classes_only = bool(classes_only)
        self._setup_ui()
        
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.controls_group = QGroupBox("Feature Classes" if self._classes_only else "Layer Controls")
        layer_controls_layout = QVBoxLayout()

        # --- Opacity Slider ---
        self.opacity_group = QGroupBox("Opacity")
        
        # Opacity Slider
        opacity_slider_layout = QHBoxLayout()
        opacity_slider_layout.addWidget(QLabel("Opacity"))
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(100)
        self.opacity_slider.setTickInterval(10)
        self.opacity_slider.valueChanged.connect(self.opacity_changed.emit)
        opacity_slider_layout.addWidget(self.opacity_slider)

        # --- Feature controls (separate row below sliders) ---
        feature_layout = QHBoxLayout()
        # TODO remove
        # self.show_features_checkbox = QCheckBox("Show features")
        # self.show_features_checkbox.setChecked(True)
        # self.show_features_checkbox.toggled.connect(self.show_features_toggled.emit)
        # feature_layout.addWidget(self.show_features_checkbox)

        # Add rows to inner layout
        opacity_inner_layout = QVBoxLayout()
        opacity_inner_layout.addLayout(opacity_slider_layout)
        opacity_inner_layout.addLayout(feature_layout)

        self.opacity_group.setLayout(opacity_inner_layout)
        layer_controls_layout.addWidget(self.opacity_group)

        # --- Gamma Slider ---
        self.gamma_group = QGroupBox("Gamma")
        gamma_layout = QVBoxLayout()
        
        # Label to display current gamma value
        self.gamma_label = QLabel("Gamma: 1.00")
        self.gamma_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        gamma_layout.addWidget(self.gamma_label)
        
        self.gamma_slider = QSlider(Qt.Orientation.Horizontal)
        self.gamma_slider.setRange(10, 300)
        self.gamma_slider.setValue(100)
        self.gamma_slider.setTickInterval(10)
        self.gamma_slider.valueChanged.connect(self._on_gamma_slider_changed)
        gamma_layout.addWidget(self.gamma_slider)
        self.gamma_group.setLayout(gamma_layout)

        layer_controls_layout.addWidget(self.gamma_group)

        # --- Classes List ---
        self.classes_group = QGroupBox("Classes")
        classes_layout = QVBoxLayout()
        
        # Selection buttons
        btn_layout = QHBoxLayout()
        self.btn_select_all = QPushButton("Select All")
        self.btn_select_all.clicked.connect(self._on_select_all_clicked)
        self.btn_deselect_all = QPushButton("Deselect All")
        self.btn_deselect_all.clicked.connect(self._on_deselect_all_clicked)
        btn_layout.addWidget(self.btn_select_all)
        btn_layout.addWidget(self.btn_deselect_all)
        classes_layout.addLayout(btn_layout)

        self.class_objects_label = QLabel("Objects: -")
        self.class_objects_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        classes_layout.addWidget(self.class_objects_label)

        # Container for classes list with loading overlay
        self._classes_container = QWidget()
        classes_container_layout = QVBoxLayout(self._classes_container)
        classes_container_layout.setContentsMargins(0, 0, 0, 0)
        classes_container_layout.setSpacing(0)
        
        self.classes_list = QListWidget()
        self.classes_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.classes_list.itemClicked.connect(self._on_class_clicked)
        self.classes_list.itemChanged.connect(self._on_item_changed)
        # Enable context menu for right-click
        self.classes_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.classes_list.customContextMenuRequested.connect(self._show_class_context_menu)
        classes_container_layout.addWidget(self.classes_list)
        
        # Loading overlay (hidden by default)
        self._loading_overlay = QFrame(self._classes_container)
        self._loading_overlay.setStyleSheet("""
            QFrame {
                background-color: rgba(240, 240, 240, 200);
                border-radius: 4px;
            }
        """)
        overlay_layout = QVBoxLayout(self._loading_overlay)
        overlay_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self._loading_label = QLabel("Loading features...")
        self._loading_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._loading_label.setStyleSheet("font-weight: bold; color: #333;")
        overlay_layout.addWidget(self._loading_label)
        
        self._loading_progress = QProgressBar()
        self._loading_progress.setRange(0, 0)  # Indeterminate mode
        self._loading_progress.setTextVisible(False)
        self._loading_progress.setMaximumWidth(150)
        overlay_layout.addWidget(self._loading_progress)
        
        self._loading_overlay.hide()
        
        classes_layout.addWidget(self._classes_container)
        self.classes_group.setLayout(classes_layout)
        layer_controls_layout.addWidget(self.classes_group)

        self.controls_group.setLayout(layer_controls_layout)
        layout.addWidget(self.controls_group)

        if self._classes_only:
            self.opacity_group.hide()
            self.gamma_group.hide()

        # Initial state
        self.controls_group.setEnabled(False)

    def set_enabled(self, enabled: bool):
        self.controls_group.setEnabled(enabled)

    def set_classes_list_enabled(self, enabled: bool):
        """Enable or disable the classes list and related buttons."""
        self.classes_list.setEnabled(enabled)
        self.btn_select_all.setEnabled(enabled)
        self.btn_deselect_all.setEnabled(enabled)
    
    def show_loading_overlay(self, message: str = "Loading features..."):
        """Show loading overlay over classes list."""
        self._loading_label.setText(message)
        self._loading_overlay.setGeometry(self.classes_list.geometry())
        self._loading_overlay.raise_()
        self._loading_overlay.show()
        self.set_classes_list_enabled(False)
    
    def hide_loading_overlay(self):
        """Hide loading overlay."""
        self._loading_overlay.hide()
        self.set_classes_list_enabled(True)
    
    def resizeEvent(self, event):
        """Update overlay position on resize."""
        super().resizeEvent(event)
        if hasattr(self, '_loading_overlay') and self._loading_overlay.isVisible():
            self._loading_overlay.setGeometry(self.classes_list.geometry())

    def set_opacity(self, value: int):
        self.opacity_slider.blockSignals(True)
        self.opacity_slider.setValue(value)
        self.opacity_slider.blockSignals(False)

    def set_gamma(self, value: int):
        self.gamma_slider.blockSignals(True)
        self.gamma_slider.setValue(value)
        self.gamma_label.setText(f"Gamma: {value / 100.0:.2f}")
        self.gamma_slider.blockSignals(False)

    def set_show_features(self, checked: bool):
        pass
        # TODO remove
        # self.show_features_checkbox.blockSignals(True)
        # self.show_features_checkbox.setChecked(checked)
        # self.show_features_checkbox.blockSignals(False)

    def update_classes(self, classes: List[Dict[str, Any]]):
        """Populate the classes list.
        
        classes: List of dicts with keys: 'name', 'color', 'visible' (optional, default False)
        """
        self.classes_list.blockSignals(True)
        self.classes_list.clear()
        # Emit clear highlight signal
        self.highlight_class_requested.emit(None)
        
        for cls in classes:
            name = cls["name"]
            color = cls["color"]
            visible = cls.get("visible", False)
            
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if visible else Qt.CheckState.Unchecked)
            
            pix = QPixmap(16, 16)
            pix.fill(QColor(*color))
            
            item.setIcon(QIcon(pix))
            self.classes_list.addItem(item)
        
        self.classes_list.blockSignals(False)
        self.clear_class_objects_count()

    def set_class_objects_count(self, count: int | None) -> None:
        if count is None:
            self.class_objects_label.setText("Objects: -")
            return
        self.class_objects_label.setText(f"Objects: {count:,}")

    def clear_class_objects_count(self) -> None:
        self.set_class_objects_count(None)

    def _on_gamma_slider_changed(self, value: int):
        self.gamma_label.setText(f"Gamma: {value / 100.0:.2f}")
        self.gamma_changed.emit(value)

    def _on_class_clicked(self, item: QListWidgetItem):
        # Delay processing to check if this is a toggle event
        from PyQt6.QtCore import QTimer
        self._pending_click_item = item
        QTimer.singleShot(100, self._process_pending_click)

    def _process_pending_click(self):
        # If we are toggling, ignore the click
        if getattr(self, "_is_toggling", False):
            return
            
        if hasattr(self, "_pending_click_item") and self._pending_click_item:
            self.class_clicked.emit(self._pending_click_item.text())
            self._pending_click_item = None

    def _on_item_changed(self, item: QListWidgetItem):
        """Handle checkbox toggle."""
        # Set flag to ignore click event
        self._is_toggling = True
        # Reset flag after a short delay
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(200, lambda: setattr(self, "_is_toggling", False))
        
        class_name = item.text()
        visible = item.checkState() == Qt.CheckState.Checked
        self.class_visibility_changed.emit(class_name, visible)

    #@profile_function
    def _on_select_all_clicked(self, checked: bool = False):
        """Handle Select All button click."""
        self._set_all_classes_checked(True)

    #@profile_function
    def _on_deselect_all_clicked(self, checked: bool = False):
        """Handle Deselect All button click."""
        self._set_all_classes_checked(False)

    def _set_all_classes_checked(self, checked: bool):
        """Check or uncheck all items."""
        self.classes_list.blockSignals(True)
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for i in range(self.classes_list.count()):
            item = self.classes_list.item(i)
            item.setCheckState(state)
        self.classes_list.blockSignals(False)
        
        self.all_classes_visibility_changed.emit(checked)

    def _show_class_context_menu(self, pos: QPoint):
        item = self.classes_list.itemAt(pos)
        if not item:
            return

        class_name = item.text()
        menu = QMenu()
        
        highlight_action = menu.addAction("Highlight")
        unhighlight_action = menu.addAction("Unhighlight")
        menu.addSeparator()
        
        edit_action = menu.addAction("Edit class")
        menu.addSeparator()
        remove_action = menu.addAction("Remove class and objects")
        
        action = menu.exec(self.classes_list.mapToGlobal(pos))
        
        if action == highlight_action:
            self.highlight_class_requested.emit(class_name)
        elif action == unhighlight_action:
            self.highlight_class_requested.emit(None)
        elif action == edit_action:
            self.edit_class_requested.emit(class_name)
        elif action == remove_action:
            self.remove_class_requested.emit(class_name)

