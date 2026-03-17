from __future__ import annotations

"""OME-TIFF / TIFF pyramid backend based on the *tifffile* library.

This simple driver is aimed primarily at OME-TIFF slides exported from QuPath,
Aperio, or Visiopharm.  It supports reading any TIFF file that *tifffile* can
open.  For speed and low memory footprint we rely on built-in sub-resolutions
("IFD pages").  When a requested pyramid level does not exist we downscale
from the closest higher-resolution level using OpenCV (if available) or
`skimage.transform.resize` as a fallback.

NOTE: This first iteration keeps the full pyramid pages cached in memory once
read, which is acceptable for moderate-sized OME-TIFFs.  For production use a
more sophisticated tile cache backed by Dask or Zarr is recommended.
"""

from pathlib import Path
from typing import Tuple, List

import numpy as np

from .base_driver import BaseWSIDriver, WSIMetadata

try:
    import tifffile  # type: ignore
except ModuleNotFoundError as exc:  # pragma: no cover – optional dependency
    raise ImportError("TifffileDriver requires the 'tifffile' package") from exc

try:
    import cv2  # type: ignore
    _has_cv2 = True
except ModuleNotFoundError:  # pragma: no cover
    _has_cv2 = False

if not _has_cv2:
    from skimage.transform import resize  # type: ignore


class TifffileDriver(BaseWSIDriver):
    """Backend driver for OME-TIFF slides using *tifffile*."""

    format_type = "ome-tiff"

    def _open_impl(self) -> None:  # noqa: D401 – internal helper
        self._tif = tifffile.TiffFile(str(self.path))  # pylint: disable=attribute-defined-outside-init
        series = self._tif.series[0]
        # Use `series.levels` – each is a sub-resolution page (level 0 is highest)
        self._levels: List[tifffile.TiffPage] = list(series.levels)

        # tifffile returns arrays as (rows, cols[, channels])
        height, width = series.levels[0].shape[:2]
        # Compute downsample as ratio of width between level 0 and each level
        # Downsample for physical levels (level 0 = 1.0)
        level_downsamples = [width / self._levels[idx].shape[1] if idx else 1.0 for idx in range(len(self._levels))]

        # Dynamically append synthetic levels until the smallest dimension
        # at that level fits within *tile_size* (256 px by convention).
        tile_size = 256
        last_ds = level_downsamples[-1]
        while max(width / last_ds, height / last_ds) > tile_size:
            last_ds *= 2.0
            level_downsamples.append(last_ds)

        # Remember how many virtual levels we added for level_dimensions()
        self._extra_virtual_levels = len(level_downsamples) - len(self._levels)
        self._metadata = WSIMetadata(
            width=width,
            height=height,
            pixel_size_x=series.axesx if hasattr(series, "axesx") else None,
            pixel_size_y=series.axesy if hasattr(series, "axesy") else None,
            level_downsamples=level_downsamples,
            format_type="ome-tiff",
            vendor="OME-TIFF",
        )

    # ------------------------------------------------------------------
    # Required abstract methods
    # ------------------------------------------------------------------
    def _close_impl(self) -> None:  # noqa: D401 – internal helper
        self._tif.close()  # type: ignore[attr-defined]

    # pylint: disable=duplicate-code – similar to other drivers
    def read_region(
        self,
        location: Tuple[int, int],
        level: int,
        size: Tuple[int, int],
    ) -> np.ndarray:  # noqa: D401 – core API
        self.open()
        level = int(level)

        # ------------------------------------------------------------------
        # Case 1: native level exists – fast path
        # ------------------------------------------------------------------
        phys_levels = len(self._levels)

        if level < phys_levels:
            page = self._levels[level]
            y0, x0 = location[1], location[0]
            w, h = size
            arr = page.asarray()[y0 : y0 + h, x0 : x0 + w]
        # ------------------------------------------------------------------
        # Case 2: requested level is deeper than available → synth-downsample
        # ------------------------------------------------------------------
        else:
            # Use the lowest available resolution as base
            base_level = phys_levels - 1
            page = self._levels[base_level]

            # Compute true scale factor between *base_level* and requested *level*
            # using the precalculated downsample list instead of assuming 2×
            # steps. This handles TIFF pyramids where the last physical level
            # may already be "zoomed out" by e.g. 4× or 8×.
            ds_req = self._metadata.level_downsamples[level]
            ds_base = self._metadata.level_downsamples[base_level]
            # Fallback to power-of-two if for some reason the metadata list
            # is shorter than expected (should not happen).
            if ds_base == 0 or level >= len(self._metadata.level_downsamples):
                scale = 2 ** (level - base_level)
            else:
                scale = ds_req / ds_base

            # Map requested coords/size from the virtual level (lower-res) to the
            # source page (higher-res): multiply by the downsample factor.
            src_x0 = int(round(location[0] * scale))
            src_y0 = int(round(location[1] * scale))
            src_w = max(1, int(round(size[0] * scale)))
            src_h = max(1, int(round(size[1] * scale)))

            # Clamp to page bounds to avoid empty slices
            page_h, page_w = page.shape[:2]
            if src_x0 >= page_w or src_y0 >= page_h:
                arr = np.zeros((size[1], size[0], 3), dtype=page.dtype)
                return arr.astype(np.uint8)

            src_x1 = min(src_x0 + src_w, page_w)
            src_y1 = min(src_y0 + src_h, page_h)
            src_w_clamped = src_x1 - src_x0
            src_h_clamped = src_y1 - src_y0

            arr = page.asarray()[src_y0:src_y1, src_x0:src_x1]

            if arr.size == 0:
                arr = np.zeros((1,1,3), dtype=page.dtype)

            if (arr.shape[1], arr.shape[0]) != size:
                if _has_cv2:
                    arr = cv2.resize(arr, size, interpolation=cv2.INTER_AREA)
                else:  # skimage fallback
                    arr = resize(arr, size[::-1], preserve_range=True).astype(arr.dtype)

            # Guarantee exact output size (crop or pad)
            h_cur, w_cur = arr.shape[:2]
            if (w_cur, h_cur) != size:
                out = np.zeros((size[1], size[0], arr.shape[2]), dtype=arr.dtype)
                out[:h_cur, :w_cur] = arr[: size[1], : size[0]]
                arr = out

        # ------------------------------------------------------------------
        # Post-processing: channel fix & dtype
        # ------------------------------------------------------------------
        if arr.ndim == 2:  # grayscale → RGB
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.shape[-1] == 4:  # RGBA → RGB
            arr = arr[..., :3]

        return arr.astype(np.uint8)

    # ------------------------------------------------------------------
    # Convenience wrappers
    # ------------------------------------------------------------------
    @property
    def level_count(self) -> int:  # noqa: D401 – public API
        # Expose physical + virtual synthetic levels so GUI does not stop zooming
        return len(self._levels) + getattr(self, "_extra_virtual_levels", 0)

    @property
    def level_dimensions(self) -> list[tuple[int, int]]:  # noqa: D401
        dims = [(p.shape[1], p.shape[0]) for p in self._levels]
        # Append virtual levels using the count decided in _open_impl
        last_w, last_h = dims[-1]
        for _ in range(getattr(self, "_extra_virtual_levels", 0)):
            last_w = max(1, (last_w + 1) // 2)  # ceil division
            last_h = max(1, (last_h + 1) // 2)
            dims.append((last_w, last_h))
        return dims
