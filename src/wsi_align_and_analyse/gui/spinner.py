from __future__ import annotations
from PyQt6.QtCore import Qt, QTimer, QRectF
from typing import Union, Optional
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QWidget


class WaitingSpinner(QWidget):
    """A highly configurable, animating spinner widget."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        is_modal: bool = True,
        is_centered: bool = True,
        disable_parent: bool = True,
    ) -> None:
        super().__init__(parent)
        self._is_centered = is_centered
        self._disable_parent = disable_parent

        # Set up timer for animation
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.rotate)
        self._angle = 0

        # Set visual properties
        self._color = QColor(0, 0, 0)
        self._trail_fade_percent = 80
        self._trail_color = QColor(0, 0, 0, 0)
        self._line_count = 12
        self._line_length = 10
        self._line_width = 2
        self._inner_radius = 10
        self._revolutions_per_second = 1.5707963267948966

        if parent and is_modal:
            self.setParent(parent)
        self.setWindowModality(Qt.WindowModality.ApplicationModal if is_modal else Qt.WindowModality.NonModal)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.hide()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.translate(self.width() / 2, self.height() / 2)

            for i in range(self._line_count):
                painter.rotate(360 / self._line_count)
                painter.setPen(self._get_color(i))
                painter.drawLine(self._inner_radius, 0, self._inner_radius + self._line_length, 0)
        finally:
            painter.end()

    def start(self) -> None:
        self.show()
        if self.parentWidget() and self._disable_parent:
            self.parentWidget().setEnabled(False)
        if not self._timer.isActive():
            self._timer.start(int(1000 / (self._line_count * self._revolutions_per_second)))

    def stop(self) -> None:
        self.hide()
        if self.parentWidget() and self._disable_parent:
            self.parentWidget().setEnabled(True)
        if self._timer.isActive():
            self._timer.stop()

    def rotate(self) -> None:
        self._angle = (self._angle + 1) % self._line_count
        self.update()

    def _get_color(self, i: int) -> QColor:
        alpha = max(0, 255 - (255 * (self._line_count - i) / self._line_count))
        color = QColor(self._color)
        color.setAlpha(int(alpha))
        return color
