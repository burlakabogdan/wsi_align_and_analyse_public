from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QDialogButtonBox, QFormLayout, QColorDialog
)
from PyQt6.QtGui import QColor, QPixmap, QIcon
from PyQt6.QtCore import Qt


class EditClassDialog(QDialog):
    """Dialog for editing class name and color."""
    
    def __init__(self, class_name: str, color: list[int], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Edit Class")
        self.resize(400, 150)
        
        # Store original and current values
        self._original_class_name = class_name
        self._current_color = color.copy() if color else [128, 128, 128]
        
        self._setup_ui()
        
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Form layout for inputs
        form_layout = QFormLayout()
        
        # Class name field
        self.name_edit = QLineEdit()
        self.name_edit.setText(self._original_class_name)
        self.name_edit.setPlaceholderText("Enter class name")
        self.name_edit.textChanged.connect(self._validate_input)
        form_layout.addRow("Class Name:", self.name_edit)
        
        # Color picker
        color_layout = QHBoxLayout()
        
        # Color preview
        self.color_label = QLabel()
        self.color_label.setFixedSize(40, 25)
        self.color_label.setFrameStyle(1)  # Box frame
        self._update_color_preview()
        color_layout.addWidget(self.color_label)
        
        # Color picker button
        self.color_button = QPushButton("Choose Color...")
        self.color_button.clicked.connect(self._pick_color)
        color_layout.addWidget(self.color_button)
        color_layout.addStretch()
        
        form_layout.addRow("Class Color:", color_layout)
        
        layout.addLayout(form_layout)
        
        # Dialog buttons
        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)
        
        # Initial validation
        self._validate_input()
        
    def _validate_input(self):
        """Enable/disable OK button based on input validation."""
        is_valid = bool(self.name_edit.text().strip())
        self.button_box.button(QDialogButtonBox.StandardButton.Ok).setEnabled(is_valid)
        
    def _update_color_preview(self):
        """Update the color preview label."""
        pixmap = QPixmap(40, 25)
        pixmap.fill(QColor(*self._current_color))
        self.color_label.setPixmap(pixmap)
        
    def _pick_color(self):
        """Open color picker dialog."""
        initial_color = QColor(*self._current_color)
        color = QColorDialog.getColor(initial_color, self, "Select Class Color")
        
        if color.isValid():
            self._current_color = [color.red(), color.green(), color.blue()]
            self._update_color_preview()
            
    def get_class_name(self) -> str:
        """Return the edited class name."""
        return self.name_edit.text().strip()
        
    def get_color(self) -> list[int]:
        """Return the selected color as [R, G, B]."""
        return self._current_color.copy()
