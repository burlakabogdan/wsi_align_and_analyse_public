from __future__ import annotations

from pathlib import Path
from typing import Tuple, List
import os
import sys
from contextlib import contextmanager

import logging
import numpy as np

from .base_driver import BaseWSIDriver, WSIMetadata


@contextmanager
def suppress_stderr():
    """Context manager to suppress stderr output from C libraries like libtiff.
    
    This is used to prevent performance-degrading warning spam from libtiff
    when reading TIFF files with proprietary tags (e.g., tag 33560).
    """
    if sys.platform == 'win32':
        # Windows-specific suppression
        stderr_fd = sys.stderr.fileno()
        with open(os.devnull, 'w') as devnull:
            old_stderr = os.dup(stderr_fd)
            os.dup2(devnull.fileno(), stderr_fd)
            try:
                yield
            finally:
                os.dup2(old_stderr, stderr_fd)
                os.close(old_stderr)
    else:
        # Unix-like systems
        stderr_fd = sys.stderr.fileno()
        old_stderr = os.dup(stderr_fd)
        with open(os.devnull, 'w') as devnull:
            os.dup2(devnull.fileno(), stderr_fd)
            try:
                yield
            finally:
                os.dup2(old_stderr, stderr_fd)
                os.close(old_stderr)

# ------------------------------------------------------------------
# Module-level logger (avoid NameError in read_region)
# ------------------------------------------------------------------
log = logging.getLogger(__name__)

try:
    import openslide  # type: ignore
except ModuleNotFoundError as exc:  # pragma: no cover – optional dependency
    openslide = None  # type: ignore
    _IMPORT_ERROR: Exception | None = exc
else:
    _IMPORT_ERROR = None


class OpenSlideDriver(BaseWSIDriver):
    """WSI driver that delegates to the *OpenSlide* C library via `openslide`.

    Supports SVS, SCN, NDPI, TIFF (where OpenSlide is able), and other formats
    recognised by OpenSlide.  It exposes the minimal interface required by the
    application and obeys the :class:`BaseWSIDriver` contract.
    """

    format_type = "openslide"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _open_impl(self) -> None:  # noqa: D401
        try:
            if openslide is None:
                raise RuntimeError("openslide not available")
            # Suppress stderr to prevent libtiff warnings (tag 33560, etc.)
            with suppress_stderr():
                self._slide = openslide.OpenSlide(str(self.path))
            log.debug("OpenSlideDriver opening %s", self.path)

        except Exception as e:
            log.debug("OpenSlideDriver failed to open %s: %s", self.path, e)
            raise

        # Note: slide already opened above with stderr suppression
        # self._slide = openslide.OpenSlide(str(self.path))  # type: ignore[attr-defined]
        level_downsamples = [float(ds) for ds in self._slide.level_downsamples]
        level_dimensions = [self._slide.level_dimensions[i] for i in range(self._slide.level_count)]

        # Physical pixel size (may be missing)
        mpp_x = self._slide.properties.get("openslide.mpp-x")
        mpp_y = self._slide.properties.get("openslide.mpp-y")
        try:
            mpp_x = float(mpp_x) if mpp_x else None
        except ValueError:
            mpp_x = None
        try:
            mpp_y = float(mpp_y) if mpp_y else None
        except ValueError:
            mpp_y = None

        self._metadata = WSIMetadata(
            width=level_dimensions[0][0],
            height=level_dimensions[0][1],
            pixel_size_x=mpp_x,
            pixel_size_y=mpp_y,
            level_downsamples=level_downsamples,
            format_type=self.format_type,
            vendor=self._slide.properties.get("openslide.vendor"),
            extras=dict(self._slide.properties),
        )

        # Now that metadata is available, output debug info
        log.debug("Slide type: %s; metadata=%s", type(self._slide), self._metadata)

        self._level_dims: List[Tuple[int, int]] = level_dimensions

    # ------------------------------------------------------------------
    # Required API implementation
    # ------------------------------------------------------------------

    def _close_impl(self) -> None:  # noqa: D401
        slide = getattr(self, "_slide", None)
        if slide is not None:
            slide.close()

    def read_region(
        self,
        location: Tuple[int, int],
        level: int,
        size: Tuple[int, int],
    ) -> np.ndarray:  # noqa: D401
        self.open()
        x, y = map(int, location)
        width, height = map(int, size)
        if width <= 0 or height <= 0:
            return np.empty((0, 0, 3), dtype=np.uint8)

        # Suppress stderr to prevent libtiff warnings during tile reading
        with suppress_stderr():
            rgba = self._slide.read_region((x, y), level, (width, height))  # type: ignore[attr-defined]
        # Convert PIL Image RGBA -> numpy RGB
        arr = np.asarray(rgba)[:, :, :3]
        log.debug("read_region level=%s size=%s -> shape=%s", level, size, arr.shape)
        return arr

    # Properties --------------------------------------------------------

    @property
    def level_count(self) -> int:  # noqa: D401
        self.open()
        return self._slide.level_count  # type: ignore[attr-defined]

    @property
    def level_dimensions(self) -> list[tuple[int, int]]:  # noqa: D401
        self.open()
        return self._level_dims
