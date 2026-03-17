from __future__ import annotations

"""Common abstract interface for Whole-Slide Image backend drivers.

All concrete drivers (e.g. OpenSlide, tifffile, Bio-Formats) must inherit from
:class:`BaseWSIDriver` and implement the abstract methods described below.
The interface is intentionally minimal and mirrors the subset of functionality
required by the rest of the application (viewer, importer, alignment tools).
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence, Tuple

import numpy as np

__all__ = [
    "WSIMetadata",
    "BaseWSIDriver",
]


class WSIMetadata:  # noqa: D101 – simple data container
    def __init__(
        self,
        *,
        width: int,
        height: int,
        pixel_size_x: float | None = None,
        pixel_size_y: float | None = None,
        level_downsamples: Sequence[float] | None = None,
        magnification_levels: Sequence[int] | None = None,
        format_type: str | None = None,
        vendor: str | None = None,
        extras: dict[str, Any] | None = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.pixel_size_x = pixel_size_x
        self.pixel_size_y = pixel_size_y
        self.level_downsamples = list(level_downsamples or [1.0])
        self.magnification_levels = list(magnification_levels or [])
        self.format_type = format_type or "unknown"
        self.vendor = vendor
        self.extras = extras or {}

    def __repr__(self) -> str:  # pragma: no cover – debugging helper
        return (
            "WSIMetadata("  # noqa: E501
            f"{self.width}x{self.height}, pixel_size=({self.pixel_size_x}, {self.pixel_size_y}), "
            f"levels={len(self.level_downsamples)}, format={self.format_type})"
        )


class BaseWSIDriver(ABC):
    """Abstract base-class that defines the contract for slide drivers."""

    #: Canonical format string handled by this driver (e.g. "svs", "vsi", "ome-tiff")
    format_type: str = "unknown"

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._is_open: bool = False
        self._metadata: WSIMetadata | None = None

    # ---------------------------------------------------------------------
    # Lifecycle helpers
    # ---------------------------------------------------------------------
    def open(self) -> None:
        """Open underlying file/handle if not yet opened."""
        if not self._is_open:
            self._open_impl()
            self._is_open = True

    def close(self) -> None:
        """Explicitly release resources (optional for GC)."""
        if self._is_open:
            self._close_impl()
            self._is_open = False

    # ------------------------------------------------------------------
    # Required interface for subclasses
    # ------------------------------------------------------------------

    @abstractmethod
    def _open_impl(self) -> None:  # noqa: D401 – internal helper
        """Open underlying resource. Must populate metadata."""

    @abstractmethod
    def _close_impl(self) -> None:
        """Release any resources (file handles, native pointers, etc.)."""

    @abstractmethod
    def read_region(
        self,
        location: Tuple[int, int],
        level: int,
        size: Tuple[int, int],
    ) -> np.ndarray:
        """Return *RGB* numpy array for the requested region.

        Parameters
        ----------
        location
            *(x, y)* top-left coordinate at the **level 0** reference frame.
        level
            Pyramid level (0 = highest resolution).
        size
            *(width, height)* of region in pixels **at requested level**.
        """

    # ------------------------------------------------------------------
    # Convenience wrappers
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def level_count(self) -> int:
        """Number of pyramid levels available."""

    @property
    @abstractmethod
    def level_dimensions(self) -> list[tuple[int, int]]:
        """Dimensions (width, height) for each level."""

    @property
    def metadata(self) -> WSIMetadata:
        if self._metadata is None:
            raise RuntimeError("Slide not opened or metadata not initialised")
        return self._metadata

    # ------------------------------------------------------------------
    # Context manager helpers (with statement)
    # ------------------------------------------------------------------

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False  # propagate exceptions
