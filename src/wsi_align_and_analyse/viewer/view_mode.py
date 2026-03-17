"""ViewMode enum for the SlideViewer Visual QA modes."""
from __future__ import annotations

from enum import Enum


class ViewMode(Enum):
    """Rendering mode for the SlideViewer."""

    NORMAL = "normal"
    """Default: each slide displayed independently with opacity/gamma controls."""

    OVERLAY = "overlay"
    """RGB False-Color Overlay: ref → R channel, mov → G channel."""

    CHECKERBOARD = "checkerboard"
    """Dynamic Checkerboard: alternating N×N cells from ref and registered mov."""

    JACOBIAN = "jacobian"
    """Jacobian determinant heatmap of the TPS deformation field."""

    DEFORM_GRID = "deform_grid"
    """Dynamic deformation grid overlaid on the moving slide."""

    FLASHLIGHT = "flashlight"
    """Flashlight spotlight: reveals the reference slide within a circular radius around the cursor."""
