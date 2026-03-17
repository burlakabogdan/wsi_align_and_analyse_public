from __future__ import annotations

"""SlideIO driver layer for VSI and OME-TIFF support.

Provides *SlideDriver* base-class plus concrete `VSIDriver` and `OMETIFFDriver`
that adapt the `slideio` API to the common interface expected by the rest of
*WSI Align & Analyse*.
"""

from abc import ABC, abstractmethod
import logging
from pathlib import Path
from typing import Tuple, Optional, Union

import numpy as np
from .metadata import WSIMetadata
import warnings

try:
    import slideio  # type: ignore
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ImportError(
        "slideio library is required for VSI / OME-TIFF support. Install via "
        "`pip install slideio` and ensure native dependencies are available."
    ) from exc

__all__ = [
    "SlideDriver",
    "VSIDriver",
    "OMETIFFDriver",
]

log = logging.getLogger(__name__)


class SlideDriver(ABC):
    """Common interface for *slideio*-based WSI drivers."""

    #: Canonical format string handled by this driver
    format_type: str

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self._slide: Optional["slideio.Slide"] = None  # type: ignore[attr-defined]
        # Stores computed WSIMetadata after opening
        self.metadata: Optional[WSIMetadata] = None
        # List of down-sample factors for available resolutions (level 0 == 1.0)
        self._level_downsamples: list[float] = [1.0]
        # Olympus *.vsi* may store each pyramid level in its own *scene*.
        # When detected, we flag this so read_region() can pick the right scene.
        self._multi_scene: bool = False
        # Cache for scene indices corresponding to pyramid levels
        self._scene_indices: Optional[list[int]] = None

    # ---------------------------------------------------------------------
    # Life-cycle helpers
    # ---------------------------------------------------------------------
    def open(self) -> None:
        if self._slide is not None:
            return  # already open
        self._slide = self._open_impl()
        self._init_pyramid()
        # Cache metadata so callers (Importer) can access quickly
        try:
            self.metadata = self.get_metadata()
        except Exception as exc:
            warnings.warn(f"Failed to extract metadata for {self.path}: {exc}")
        log.debug(
            "[SlideIO] %s driver opened; levels=%s downsamples=%s",
            self.format_type,
            len(self._level_downsamples),
            self._level_downsamples,
        )

    def close(self) -> None:  # noqa: D401 – keep symmetry
        """Release any native resources (no-op for current slideio)."""
        self._slide = None

    # ---------------------------------------------------------------------
    # Abstract API
    # ---------------------------------------------------------------------
    @abstractmethod
    def _open_impl(self):  # -> slideio.Slide
        """Return an opened *slideio* slide instance."""

    @abstractmethod
    def read_region(
        self,
        location: Tuple[int, int],
        level: int,
        size: Tuple[int, int],
    ) -> np.ndarray:
        """Return **RGB uint8** tile of shape ``H×W×3``."""

    @abstractmethod
    def get_metadata(self) -> WSIMetadata:
        """Extract basic slide metadata."""

    # New: optional helper to read the entire image at a given level ----------
    def read_entire_image(self, level: int = 0) -> np.ndarray:  # noqa: D401
        """Return full image for *level* as **RGB uint8** ndarray.

        Convenience wrapper that requests a single *read_region* covering the
        whole scene.  Be careful with memory usage for large slides.
        """
        self.open()
        scene = self._scene_for_level(level)
        width, height = scene.size
        return self.read_region((0, 0), level, (width, height))

    # ---------------------------------------------------------------------
    # Pyramid helpers
    # ---------------------------------------------------------------------
    def _init_pyramid(self) -> None:
        """Query SlideIO scene for available resolutions & store down-samples."""
        if self._slide is None:
            return

        num_scenes = self._slide.num_scenes
        if num_scenes == 0:
            return

        scene0 = self._slide.get_scene(0)
        if num_scenes > 1 and "resolution" not in scene0.name.lower():
            self._multi_scene = True
            scenes = [self._slide.get_scene(i) for i in range(num_scenes)]
            
            # Safely get sizes to avoid recursion during sort
            scene_info = [(i, s.size[0]) for i, s in enumerate(scenes)]
            
            # Sort by width, descending
            sorted_scene_info = sorted(scene_info, key=lambda item: item[1], reverse=True)
            
            # Cache the sorted indices
            self._scene_indices = [index for index, _ in sorted_scene_info]

            base_width = sorted_scene_info[0][1]
            if base_width > 0:
                self._level_downsamples = [
                    base_width / width for _, width in sorted_scene_info
                ]
        else:
            self._multi_scene = False
            self._scene_indices = [0] * len(getattr(scene0, "resolutions", [1]))
            resolutions = getattr(scene0, "resolutions", [])
            if resolutions:
                base_width = scene0.size[0]
                if base_width > 0:
                    self._level_downsamples = [base_width / r.size[0] for r in resolutions]

        if not self._level_downsamples:
            self._level_downsamples = [1.0]
            if self._scene_indices is None:
                self._scene_indices = [0]

    # ------------------------------------------------------------------
    # Scene helper
    # ------------------------------------------------------------------

    def _scene_for_level(self, lvl: int) -> "slideio.Scene":  # type: ignore[name-defined]
        """Return the *slideio* scene that matches requested level."""
        if self._slide is None:
            raise RuntimeError("Driver not opened")
        if self._scene_indices is None:
            # Ensure pyramid is initialized if it hasn't been
            self._init_pyramid()
        
        scene_index = self._scene_indices[lvl] if self._scene_indices and lvl < len(self._scene_indices) else 0
        return self._slide.get_scene(scene_index)

    def _map_level(self, requested: int) -> int:
        """Clamp requested level to valid index within pyramid."""
        if requested < 0:
            return 0
        if requested >= len(self._level_downsamples):
            return len(self._level_downsamples) - 1
        return requested

    # ---------------------------------------------------------------------
    # Helpers shared by subclasses
    # ---------------------------------------------------------------------
    @staticmethod
    def _postprocess_tile(arr: np.ndarray) -> np.ndarray:
        """Normalize dtype, channel order, grayscale → RGB, ensure C-contiguous."""
        # print(f"[VSIDriver] request loc={location} lvl={level} size={size}")
        # print(f"[postproc] in shape={arr.shape} dtype={arr.dtype}")
        # ---- dtype normalisation ----
        if arr.dtype == np.uint16:
            arr = (arr / 256).astype(np.uint8)
        elif np.issubdtype(arr.dtype, np.floating):
            maxv = arr.max() or 1.0
            scale = 255.0 if maxv <= 1.0 else 255.0 / maxv
            arr = (arr * scale).clip(0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = arr.astype(np.uint8, copy=False)
            
        log.debug(
            "[SlideIO] tile postproc shape=%s dtype=%s min=%s max=%s",
            arr.shape,
            arr.dtype,
            arr.min() if arr.size else "n/a",
            arr.max() if arr.size else "n/a",
        )
        # ---- planar → interleaved ----
        if arr.ndim == 3 and arr.shape[0] in {1, 3} and arr.shape[2] != 3:
            # slideio returns (C,H,W) when C is small; transpose to (H,W,C)
            arr = arr.transpose(1, 2, 0)

        # ---- grayscale → RGB ----
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        elif arr.shape[2] > 3:
            arr = arr[..., :3]

        # ---- BGR → RGB ----
        if arr.ndim == 3 and arr.shape[2] == 3:
            arr = arr[..., ::-1]
        log.debug(
            "[SlideIO] out tile shape=%s min=%s max=%s",
            arr.shape,
            arr.min() if arr.size else "n/a",
            arr.max() if arr.size else "n/a",
        )
        return np.ascontiguousarray(arr)

    # ------------------------------------------------------------------
    # Public helpers for pyramid info (used by TileLoader)
    # ------------------------------------------------------------------
    @property
    def level_count(self) -> int:  # noqa: D401
        """Return number of pyramid levels available (read-only)."""
        return len(self._level_downsamples)


# =====================================================================
# Concrete drivers
# =====================================================================

class VSIDriver(SlideDriver):
    """Alternative SlideIO VSI driver implementation.

    Note: this class is currently *not* the backend selected by
    `backend_factory.create_driver()` for `.vsi` files. The active runtime VSI
    path is `wsi.vsi_driver.VsiDriver`.
    """

    format_type = "vsi"

    def _open_impl(self):  # type: ignore[override]
        return slideio.open_slide(str(self.path), "VSI")

    def read_region(self, location, level, size):  # type: ignore[override]
        """Overrides base implementation to handle VSI specifics."""
        if self._slide is None:
            raise RuntimeError("Driver not opened")

        # Use the robust level mapping and scene selection from the base class
        lvl = self._map_level(level)
        scene = self._scene_for_level(lvl)

        # Base class calculates downsample; here we just need coordinates
        x, y = location
        w, h = size

        # Read the block from the correct scene and resolution
        # The base class's _init_pyramid has already figured out the levels
        try:
            # Let slideio handle the resolution mapping if possible
            arr = scene.read_block((x, y, w, h), size=(w, h), channel_indices=[0, 1, 2])
        except Exception:
            # Fallback for older slideio versions or different VSI formats
            ds = self._level_downsamples[lvl]
            x_ds, y_ds = int(x / ds), int(y / ds)
            w_ds, h_ds = int(w / ds), int(h / ds)
            arr = scene.read_block((x_ds, y_ds, w_ds, h_ds))

        # Post-process to ensure correct format (RGB, uint8)
        return self._postprocess_tile(arr)

    def get_metadata(self) -> WSIMetadata:  # type: ignore[override]
        if self._slide is None:
            raise RuntimeError("Driver not opened")

        # Use the first scene to extract metadata
        scene = self._scene_for_level(0)
        width, height = scene.size
        try:
            # Attempt to get resolution; default if unavailable
            res = scene.resolution
            ps = float(res[0]) if res[0] > 0 else 0.25
        except Exception:
            ps = 0.25  # Default pixel size

        # Extract channel and z-slice info
        channels = []
        z_slices = 1
        try:
            num_ch_attr = getattr(scene, "num_channels", 0)
            ch_count = num_ch_attr() if callable(num_ch_attr) else int(num_ch_attr or 0)
            for i in range(ch_count):
                try:
                    chan_name_func = getattr(scene, "channel_name", None)
                    name = chan_name_func(i) if callable(chan_name_func) else None
                    channels.append(name or f"Ch{i}")
                except Exception:
                    channels.append(f"Ch{i}")
        except Exception:
            pass

        try:
            num_z_attr = getattr(scene, "num_slices", None)
            z_slices = num_z_attr() if callable(num_z_attr) else int(num_z_attr or 1)
        except Exception:
            pass

        meta = WSIMetadata(
            width=width,
            height=height,
            pixel_size_x=ps,
            pixel_size_y=ps,
            magnification_levels=[],
            format_type=self.format_type,
            level_downsamples=self._level_downsamples,
            additional_metadata={
                "channels": channels,
                "z_slices": z_slices,
            },
        )
        return meta


class OMETIFFDriver(SlideDriver):
    """Driver for OME-TIFF slides via *slideio*."""

    format_type = "ome.tif"

    def _open_impl(self):  # type: ignore[override]
        return slideio.open_slide(str(self.path), "OME-TIFF")

    def read_region(self, location, level, size):  # type: ignore[override]
        if self._slide is None:
            raise RuntimeError("Driver not opened")

        if location == (0, 0):
            log.debug("[SlideIO] read_region called location=%s level=%s size=%s", location, level, size)

        lvl = self._map_level(level)
        ds = self._level_downsamples[lvl]

        scene = self._scene_for_level(lvl)

        # OME-TIFF always uses sub-resolution levels within the same scene
        x = int(location[0] * ds)
        y = int(location[1] * ds)
        w = int(size[0] * ds)
        h = int(size[1] * ds)
        rl = lvl

        sw, sh = scene.get_resolution(lvl).size if hasattr(scene, "get_resolution") else scene.size  # type: ignore[attr-defined]
        if x >= sw or y >= sh:
            return np.zeros((size[1], size[0], 3), dtype=np.uint8)

        w = min(w, sw - x)
        h = min(h, sh - y)

        try:
            arr = scene.read_block((x, y, w, h), resolution_level=rl)  # type: ignore[arg-type]
        except TypeError:
            try:
                arr = scene.read_block((x, y, w, h), resolution=rl)  # type: ignore[arg-type]
            except TypeError:
                try:
                    arr = scene.read_block((x, y, w, h), (w, h))  # type: ignore[arg-type]
                except TypeError:
                    arr = np.zeros((h, w, 3), dtype=np.uint8)
        except Exception as exc:
            log.warning("[SlideIO] read_block error: %s", exc)
            arr = np.zeros((h, w, 3), dtype=np.uint8)
        log.debug(
            "[SlideIO] lvl=%s arr.shape=%s dtype=%s min=%s max=%s",
            lvl,
            arr.shape,
            arr.dtype,
            arr.min() if arr.size else "n/a",
            arr.max() if arr.size else "n/a",
        )
        arr = self._postprocess_tile(arr)

        out = np.zeros((size[1], size[0], 3), dtype=arr.dtype)
        out[: arr.shape[0], : arr.shape[1]] = arr
        return out

    def get_metadata(self) -> WSIMetadata:  # type: ignore[override]
        if self._slide is None:
            raise RuntimeError("Driver not opened")

        scene = self._scene_for_level(0)
        width, height = scene.size
        try:
            res = scene.resolution  # type: ignore[attr-defined]
            ps = float(res[0]) or 0.25
        except Exception:
            ps = 0.25

        return WSIMetadata(
            width=width,
            height=height,
            pixel_size_x=ps,
            pixel_size_y=ps,
            magnification_levels=[],
            format_type=self.format_type,
            level_downsamples=self._level_downsamples,
        )
