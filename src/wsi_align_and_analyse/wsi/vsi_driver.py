from __future__ import annotations

import logging
import threading
import numpy as np
import slideio
from pathlib import Path
from typing import Tuple, Union
import time
import os
import sys
from contextlib import contextmanager

from .metadata import WSIMetadata
from ..utils.profiler_decorator import profile_function, profile_section

log = logging.getLogger(__name__)

# slideio is NOT thread-safe at all — concurrent open_slide or read_block calls
# (even on different files) corrupt internal state and produce EBADF.
# Solution: one global lock serialises every slideio call.
# This limits throughput to one tile at a time but guarantees correctness.
_slideio_lock = threading.Lock()
_slides: dict = {}  # path_str -> slideio.Slide (kept alive to prevent GC)


@contextmanager
def suppress_libtiff_warnings():
    """Suppress libtiff C-runtime warnings by redirecting CRT fd 2 to NUL.

    Safety: we keep NUL open as fd 2 for the entire duration so that
    slideio cannot receive fd 2 for its internal ETS file handles.
    slideio's ETS fds will be allocated starting at 3+.
    Only called under _slideio_lock so no concurrent access.
    """
    if sys.platform != 'win32':
        yield
        return
    try:
        nul_fd = os.open(os.devnull, os.O_WRONLY)
        saved_fd = os.dup(2)        # save real stderr
        os.dup2(nul_fd, 2)          # fd 2 -> NUL (kept open; slideio gets fd>=3)
        os.close(nul_fd)            # close the extra copy
        try:
            yield
        finally:
            os.dup2(saved_fd, 2)    # restore real stderr
            os.close(saved_fd)
    except Exception:
        yield


class VsiDriver:
    """Active driver used for `.vsi` files.

    `backend_factory.create_driver()` currently selects this class as the
    primary runtime backend for Olympus VSI slides whenever SlideIO is
    available. In other words, the viewer's `.vsi` path is currently based on
    `slideio.open_slide(..., "VSI")`, not on OpenSlide.
    """

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self._slide: slideio.Slide | None = None
        self.metadata: WSIMetadata | None = None

    @profile_function(min_ms=5.0, tag="vsi")
    def open(self) -> None:
        """Opens the VSI file and initializes the primary scene."""
        if self._slide:
            return
        with profile_section("VsiDriver.open.open_slide", min_ms=5.0, tag="vsi"):
            with suppress_libtiff_warnings():
                self._slide = slideio.open_slide(str(self.path), "VSI")
        with profile_section("VsiDriver.open.metadata", min_ms=2.0, tag="vsi"):
            self.metadata = self._get_metadata()

    def close(self) -> None:
        """Closes the slide."""
        self._slide = None

    @profile_function(min_ms=2.0, tag="vsi")
    def _get_metadata(self) -> WSIMetadata:
        """Extracts metadata from the primary scene."""
        if not self._slide:
            raise RuntimeError("Slide not opened. Call open() first.")

        # Assume the first scene is the primary one with the highest resolution
        scene = self._slide.get_scene(0)
        width, height = scene.size
        try:
            res = scene.resolution
            px_size = float(res[0]) if res and res[0] > 0 else 0.25
        except Exception:
            px_size = 0.25  # Default pixel size

        # Get downsample factors for all available levels (scenes)
        level_downsamples = []
        for i in range(self._slide.num_scenes):
            s = self._slide.get_scene(i)
            downsample = width / s.size[0]
            level_downsamples.append(downsample)

        level_downsamples.sort()
        num_real = len(level_downsamples)

        # If only one level is present, generate a default pyramid
        if len(level_downsamples) == 1 and level_downsamples[0] == 1.0:
            max_dim = max(width, height)
            factor = 2.0
            current_dim = max_dim / factor
            while current_dim > 512:
                level_downsamples.append(factor)
                factor *= 2
                current_dim = max_dim / factor

        return WSIMetadata(
            width=width,
            height=height,
            pixel_size_x=px_size,
            pixel_size_y=px_size,
            magnification_levels=[],
            format_type="vsi",
            level_downsamples=level_downsamples,
            additional_metadata={"num_real_levels": num_real},
        )

    @property
    def level_count(self) -> int:
        """Returns the number of available pyramid levels."""
        if not self._slide:
            return 0
        return self._slide.num_scenes


    @profile_function(min_ms=5.0, tag="vsi.read")
    def read_region(
        self, location: Tuple[int, int], level: int, size: Tuple[int, int]
    ) -> np.ndarray:
        """Reads a region from the slide.

        Args:
            location: (x, y) coordinates of the top-left corner of the region.
            level: The pyramid level to read from.
            size: (width, height) of the region to read.
        """
        if not self.metadata:
            raise RuntimeError("Metadata not available. Call open() first.")

        blank_tile = np.zeros((size[1], size[0], 3), dtype=np.uint8)

        try:
            downsample = self.metadata.level_downsamples[level]
        except IndexError:
            log.warning("Invalid level %d requested (max=%d)", level, len(self.metadata.level_downsamples) - 1)
            return blank_tile

        # Check if the requested region is entirely outside the slide dimensions
        if location[0] >= self.metadata.width or location[1] >= self.metadata.height:
            return blank_tile

        level0_read_width = int(size[0] * downsample)
        level0_read_height = int(size[1] * downsample)

        # Clamp to slide bounds — requests beyond the edge cause Bad file descriptor
        x0 = max(0, location[0])
        y0 = max(0, location[1])
        clamped_w = min(level0_read_width, self.metadata.width - x0)
        clamped_h = min(level0_read_height, self.metadata.height - y0)
        if clamped_w <= 0 or clamped_h <= 0:
            return blank_tile
        read_rect = (x0, y0, clamped_w, clamped_h)

        # Output size proportional to what we actually read
        out_w = max(1, int(size[0] * clamped_w / level0_read_width))
        out_h = max(1, int(size[1] * clamped_h / level0_read_height))

        # Determine if this level is synthetic (beyond real slideio scenes).
        # Real levels come from actual slideio scenes; synthetic are generated
        # in _get_metadata via the while-loop. Both are read via scene 0 +
        # read_block with explicit output size — slideio handles the resize.
        try:
            with profile_section("VsiDriver.read_region.locked_read_block", min_ms=5.0, tag="vsi.read"):
                with _slideio_lock:
                    p = str(self.path)
                    if p not in _slides:
                        with profile_section("VsiDriver.read_region.open_slide_cached", min_ms=5.0, tag="vsi.read"):
                            with suppress_libtiff_warnings():
                                _slides[p] = slideio.open_slide(p, "VSI")
                    scene = _slides[p].get_scene(0)
                    arr = scene.read_block(read_rect, size=(out_w, out_h))
        except Exception as e:
            log.error("Error reading block at %s level %d (rect %s): %s", location, level, read_rect, e)
            with _slideio_lock:
                _slides.pop(str(self.path), None)
            return blank_tile

        # Ensure the output is always 3-channel RGB
        if arr.ndim == 2:
            arr = np.stack((arr,) * 3, axis=-1)
        elif arr.shape[2] == 1:
            arr = np.concatenate([arr] * 3, axis=-1)
        elif arr.shape[2] > 3:
            arr = arr[:, :, :3]

        arr = arr.astype(np.uint8)

        # If we read a partial tile (edge of slide), embed into a full blank tile
        if arr.shape[1] != size[0] or arr.shape[0] != size[1]:
            result = blank_tile.copy()
            result[: arr.shape[0], : arr.shape[1]] = arr
            return result
        return arr
