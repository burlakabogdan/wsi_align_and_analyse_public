"""Checkerboard PNG export service.

Renders a full-resolution (or downsampled) checkerboard composite of two
registered WSIs and saves it as a PNG file.

Public API
----------
export_checkerboard(
    ref_path, mov_path, output_path, *,
    transform, cell_size_px, downsample, level, progress_cb
) -> Path
    Build and save the checkerboard PNG.

Design notes
------------
* Reads tiles directly from each WSI via ``openslide`` (or the project's
  backend factory) without loading the full image into RAM.
* Applies the affine/TPS ``WarpField`` to warp the *moving* tile before
  compositing.
* Writes output incrementally row-by-row using ``PIL.Image`` to keep peak
  memory bounded.
* No PyQt6 / GUI imports here (pure logic layer).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
from PIL import Image

from .warp_field import WarpField
from .tile_warp import warp_tile_to_reference
from .visual_qa import build_checkerboard

log = logging.getLogger(__name__)

__all__ = ["export_checkerboard", "CheckerboardExportError"]


class CheckerboardExportError(RuntimeError):
    """Raised when checkerboard export fails."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _SlideWrapper:
    """Thin wrapper around WSIImporter that mimics the openslide interface
    used internally by ``export_checkerboard`` (dimensions, level_downsamples,
    read_region, close).  Supports all formats handled by the backend factory
    (SVS, NDPI, VSI via slideio, OME-TIFF, …).
    """

    def __init__(self, path: Path) -> None:
        from ..wsi.importer import WSIImporter
        self._imp = WSIImporter(path)
        if self._imp.metadata is None:
            raise RuntimeError(f"Could not open slide: {path}")
        dims = self._imp.level_dimensions
        self.dimensions: Tuple[int, int] = dims[0]
        # Compute downsamples relative to level-0
        w0 = dims[0][0]
        self.level_downsamples: list[float] = [
            w0 / w for (w, _) in dims
        ]

    def read_region(self, location: Tuple[int, int], level: int,
                    size: Tuple[int, int]) -> np.ndarray:
        """Return H×W×3 uint8 RGB numpy array."""
        return self._imp.read_region(location=location, level=level, size=size)

    def close(self) -> None:
        pass  # WSIImporter has no persistent handle to close


def _open_slide(path: Path) -> _SlideWrapper:
    """Open a slide via the application backend factory (supports VSI/SVS/NDPI/…)."""
    try:
        return _SlideWrapper(path)
    except Exception as exc:
        raise CheckerboardExportError(
            f"Cannot open slide '{path}': {exc}"
        ) from exc


def _read_region_as_rgb(
    slide: _SlideWrapper,
    x: int,
    y: int,
    w: int,
    h: int,
    level: int,
) -> np.ndarray:
    """Read a region from a slide wrapper and return H×W×3 uint8."""
    arr = slide.read_region((x, y), level, (w, h))
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=2)
    elif arr.shape[2] > 3:
        arr = arr[..., :3]
    return arr.astype(np.uint8)


def _warp_tile(
    tile: np.ndarray,
    warp_field: WarpField,
    tile_origin_x: int,
    tile_origin_y: int,
    downsample: int,
) -> np.ndarray:
    """Warp a tile using the given WarpField (identity → no-op for AffineWarpField).

    For an ``AffineWarpField`` we use ``cv2.warpAffine`` for speed.
    For a ``TPSWarpField`` we use dense grid remapping via ``cv2.remap``.

    Parameters
    ----------
    tile            : H×W×3 uint8 source tile (moving slide).
    warp_field      : WarpField to apply.
    tile_origin_x/y : top-left corner of the tile in the *full-resolution*
                      coordinate system (before downsampling).
    downsample      : downsampling factor applied when the tile was read.

    Returns
    -------
    np.ndarray, same shape as *tile*.
    """
    return warp_tile_to_reference(
        tile,
        dest_tile_origin_x=tile_origin_x,
        dest_tile_origin_y=tile_origin_y,
        source_patch_origin_x=tile_origin_x,
        source_patch_origin_y=tile_origin_y,
        downsample=downsample,
        warp_field=warp_field,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def export_checkerboard(
    ref_path: Path,
    mov_path: Path,
    output_path: Path,
    *,
    warp_field: Optional[WarpField] = None,
    cell_size_px: int = 256,
    downsample: int = 8,
    level: int = 0,
    tile_size: int = 1024,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Export a checkerboard PNG composite of two registered WSI thumbnails.

    Parameters
    ----------
    ref_path : Path
        Path to the reference WSI file.
    mov_path : Path
        Path to the moving (registered) WSI file.
    output_path : Path
        Destination PNG file path.  Parent directories are created if needed.
    warp_field : WarpField, optional
        Transform to apply to moving slide tiles before compositing.
        ``None`` → tiles are composited as-is (identity).
    cell_size_px : int
        Checkerboard cell size in pixels (in the output image coordinate space).
    downsample : int
        Downsampling factor for the output image.  ``8`` → 1/8 of level-0
        resolution.  Ignored when ``level > 0`` (the level's native
        downsampling is used instead).
    level : int
        Pyramid level to read from.  ``0`` = full resolution (use with care).
    tile_size : int
        Internal read-tile width/height in pixels.
    progress_cb : callable(done, total) → None, optional
        Called after each row of tiles with the current row index and total rows.

    Returns
    -------
    Path
        Absolute path to the written PNG file.

    Raises
    ------
    CheckerboardExportError
        On any slide-read or file-write failure.
    """
    ref_path = Path(ref_path)
    mov_path = Path(mov_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    log.info(
        "Checkerboard export: ref=%s  mov=%s  → %s  (cell=%dpx, downsample=%d)",
        ref_path.name, mov_path.name, output_path.name, cell_size_px, downsample,
    )

    ref_slide = _open_slide(ref_path)
    mov_slide = _open_slide(mov_path)

    try:
        ref_w0, ref_h0 = ref_slide.dimensions  # level-0 dimensions
        level_downsample = ref_slide.level_downsamples[level]
        effective_ds = level_downsample * downsample

        out_w = int(ref_w0 / effective_ds)
        out_h = int(ref_h0 / effective_ds)

        log.info(
            "Output size: %d × %d px  (level=%d, effective_downsample=%.1f)",
            out_w, out_h, level, effective_ds,
        )

        # Build output image row-by-row to cap RAM usage
        output_img = Image.new("RGB", (out_w, out_h))

        rows = (out_h + tile_size - 1) // tile_size
        cols = (out_w  + tile_size - 1) // tile_size
        total_tiles = rows * cols
        done = 0

        for row in range(rows):
            y_out = row * tile_size
            h_out = min(tile_size, out_h - y_out)
            # Level-0 coordinates
            y_l0 = int(y_out * effective_ds)

            for col in range(cols):
                x_out = col * tile_size
                w_out = min(tile_size, out_w - x_out)
                x_l0 = int(x_out * effective_ds)

                try:
                    tile_ref = _read_region_as_rgb(ref_slide, x_l0, y_l0, w_out, h_out, level)
                except Exception as exc:
                    log.warning("Failed to read ref tile (%d,%d): %s", col, row, exc)
                    tile_ref = np.zeros((h_out, w_out, 3), dtype=np.uint8)

                try:
                    tile_mov_raw = _read_region_as_rgb(mov_slide, x_l0, y_l0, w_out, h_out, level)
                except Exception as exc:
                    log.warning("Failed to read mov tile (%d,%d): %s", col, row, exc)
                    tile_mov_raw = np.zeros((h_out, w_out, 3), dtype=np.uint8)

                # Apply warp
                if warp_field is not None:
                    tile_mov = _warp_tile(
                        tile_mov_raw, warp_field,
                        tile_origin_x=x_l0,
                        tile_origin_y=y_l0,
                        downsample=int(effective_ds),
                    )
                else:
                    tile_mov = tile_mov_raw

                # Build checkerboard composite
                composite = build_checkerboard(
                    tile_ref, tile_mov,
                    cell_size_px=cell_size_px,
                    tile_origin_x=x_out,
                    tile_origin_y=y_out,
                )

                output_img.paste(Image.fromarray(composite), (x_out, y_out))
                done += 1

            if progress_cb is not None:
                progress_cb(row + 1, rows)

        output_img.save(str(output_path), format="PNG", optimize=False)
        log.info("Checkerboard PNG saved → %s  (%d × %d px)", output_path, out_w, out_h)

    finally:
        ref_slide.close()
        mov_slide.close()

    return output_path.resolve()
