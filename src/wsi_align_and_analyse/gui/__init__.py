"""GUI components for WSI Align and Analyse application."""

from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec
from typing import TYPE_CHECKING



if TYPE_CHECKING:  # pragma: no cover
    # Avoid hard PyQt6 dependency at import time for headless environments
    from PyQt6.QtWidgets import QMainWindow  # noqa: PLC0414

# Check for PyQt6 availability before attempting to import GUI modules.
if find_spec("PyQt6") is not None:
    _dragdrop = import_module("wsi_align_and_analyse.gui.dragdrop_window")
    MainWindow = _dragdrop.MainWindow
    run_app = _dragdrop.run_app
else:  # pragma: no cover – optional dependency
    # Provide dummies so that non-GUI code can still import the package
    def run_app() -> None:  # noqa: D401, ANN001 – simple placeholder
        """Placeholder when PyQt6 is not installed."""
        raise RuntimeError("PyQt6 is not installed; GUI unavailable.")

    class MainWindow:  # type: ignore[override]
        """Placeholder MainWindow when PyQt6 is missing."""

        def __init__(self) -> None:  # noqa: D401, ANN001 – simple stub
            raise RuntimeError("PyQt6 is not installed; GUI unavailable.")
