from __future__ import annotations
"""WSIImporter — multi-format whole-slide image reader.

Current implementation supports:
* SVS / NDPI mainly via *OpenSlide*
* VSI via the dedicated SlideIO-based ``VsiDriver`` selected by
  :func:`wsi_align_and_analyse.wsi.backend_factory.create_driver`
* OME-TIFF via dedicated TIFF backends
* QuPath project (``.qpproj``) — metadata-only placeholder

The class aims to provide a unified API for accessing WSI data while
handling large files efficiently through tiled reads.
"""
import json
import logging
import os
import threading
import warnings
from pathlib import Path
from typing import Any, Optional, Tuple, Union, cast

import numpy as np

from .format_detection import detect_format, FormatDetectionError
from .metadata import WSIMetadata
from .backend_factory import create_driver  # NEW
from .base_driver import BaseWSIDriver  # NEW
from ..utils.profiler_decorator import profile_function, profile_section

try:
    import openslide  # type: ignore
except ModuleNotFoundError:  # pragma: no cover – optional dependency
    openslide = None  # type: ignore

try:
    import pyvips  # type: ignore
except ModuleNotFoundError:  # pragma: no cover – optional dependency
    pyvips = None  # type: ignore

__all__ = ["WSIImporter", "UnsupportedFormatError"]

log = logging.getLogger(__name__)


class UnsupportedFormatError(RuntimeError):
    """Raised when the importer encounters an unsupported file format."""


class WSIImporter:
    """Multi-format WSI reader with a *minimal* common API.

    The importer intentionally hides backend-specific details from callers,
    but `.vsi` currently uses a dedicated SlideIO-backed driver rather than
    the generic OpenSlide path. This matters for performance work in the
    viewer, because the effective read behavior for `.vsi` is governed by
    ``wsi.vsi_driver.VsiDriver``.

    Parameters
    ----------
    path
        Path to the WSI file on disk.
    lazy
        If *True*, postpone opening until first access. Defaults to *False*.
    """

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def __init__(self, path: Union[os.PathLike, str], *, lazy: bool = False):
        self.path = Path(path)
        # Do not store the live driver object to prevent threading issues.
        self._slide = None  # This will remain None.
        self._backend: Optional[str] = None
        self.metadata: Optional[WSIMetadata] = None
        self.preview_thumbnail: Optional[np.ndarray] = None
        self._persistent_read_driver: Any | None = None
        self._persistent_read_driver_backend: Optional[str] = None
        self._persistent_read_driver_lock = threading.RLock()

        if not lazy:
            self.open()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @profile_function(min_ms=5.0, tag="wsi.importer")
    def open(self) -> None:
        """Open the WSI, extract metadata, and immediately close the driver."""
        if self.metadata is not None:
            return

        driver: Any = None
        try:
            with profile_section("WSIImporter.open.create_driver", min_ms=1.0, tag="wsi.importer"):
                driver = cast(Any, create_driver(self.path))
            with profile_section("WSIImporter.open.driver_open", min_ms=2.0, tag="wsi.importer"):
                driver.open()
            self.metadata = cast(Optional[WSIMetadata], getattr(driver, "metadata", None))  # type: ignore[assignment]
            # Store the backend identifier from the driver if it exists
            self._backend = getattr(driver, 'format_type', self.path.suffix.lower().lstrip('.'))
        except Exception as exc:
            raise UnsupportedFormatError(str(exc)) from exc
        finally:
            if driver and hasattr(driver, 'close'):
                driver.close()

    def close(self) -> None:
        """Release any persistent read driver held by this importer."""
        with self._persistent_read_driver_lock:
            driver = self._persistent_read_driver
            self._persistent_read_driver = None
            self._persistent_read_driver_backend = None

        if driver and hasattr(driver, "close"):
            driver.close()

    def _preferred_read_backend(self) -> Optional[str]:
        if self._backend:
            return self._backend

        try:
            return detect_format(self.path)
        except Exception:
            return None

    def _should_persist_read_driver(self) -> bool:
        return self._preferred_read_backend() == "vsi"

    def _get_persistent_read_driver(self) -> Any:
        backend_name = self._preferred_read_backend()

        with self._persistent_read_driver_lock:
            driver: Any = self._persistent_read_driver
            if driver is not None and self._persistent_read_driver_backend == backend_name:
                return driver

            if driver is not None and hasattr(driver, "close"):
                driver.close()

            with profile_section("WSIImporter.read_region.create_driver", min_ms=1.0, tag="wsi.read"):
                driver = cast(Any, create_driver(self.path))
            with profile_section("WSIImporter.read_region.driver_open", min_ms=2.0, tag="wsi.read"):
                driver.open()

            self._persistent_read_driver = driver
            self._persistent_read_driver_backend = getattr(
                driver,
                "format_type",
                backend_name or self.path.suffix.lower().lstrip('.'),
            )
            if self._backend is None:
                self._backend = self._persistent_read_driver_backend
            if self.metadata is None:
                self.metadata = cast(Optional[WSIMetadata], getattr(driver, "metadata", None))  # type: ignore[assignment]
            return driver

        raise RuntimeError("Persistent read driver could not be initialized")

    @profile_function(min_ms=5.0, tag="wsi.read")
    def read_region(
        self,
        location: Tuple[int, int],
        level: int,
        size: Tuple[int, int],
    ) -> np.ndarray:
        """Read a *region* from the slide and return as **RGB uint8** array."""
        if self._should_persist_read_driver():
            try:
                driver = self._get_persistent_read_driver()
                with profile_section("WSIImporter.read_region.backend_read", min_ms=5.0, tag="wsi.read"):
                    return driver.read_region(location, level, size)
            except Exception as e:
                log.warning("Failed to read region at %s level %s: %s", location, level, e)
                return np.zeros((size[1], size[0], 3), dtype=np.uint8)

        driver: Any = None
        try:
            # Create a new, temporary driver for each read operation.
            with profile_section("WSIImporter.read_region.create_driver", min_ms=1.0, tag="wsi.read"):
                driver = cast(Any, create_driver(self.path))
            with profile_section("WSIImporter.read_region.driver_open", min_ms=2.0, tag="wsi.read"):
                driver.open()
            with profile_section("WSIImporter.read_region.backend_read", min_ms=5.0, tag="wsi.read"):
                return driver.read_region(location, level, size)
        except Exception as e:
            log.warning("Failed to read region at %s level %s: %s", location, level, e)
            return np.zeros((size[1], size[0], 3), dtype=np.uint8)
        finally:
            if driver and hasattr(driver, 'close'):
                driver.close()

        return np.zeros((size[1], size[0], 3), dtype=np.uint8)

    def get_thumbnail(self, *, max_size: int = 2048) -> np.ndarray:
        """Return an RGB ``numpy`` thumbnail of the whole slide."""
        if not self.metadata:
            self.open()
            if not self.metadata:
                raise RuntimeError("Could not open slide or extract metadata.")

        if not self.level_dimensions:
            raise ValueError("level_dimensions not available in metadata")

        if max_size <= 0:
            raise ValueError("max_size must be positive")

        # Choose the coarsest level that still meets the target size, then
        # downscale to the exact thumbnail size. This avoids large detail jumps
        # when two slides expose different pyramid layouts around the same
        # max_size threshold.
        best_level = 0
        for i, (w, h) in enumerate(self.level_dimensions):
            if max(w, h) >= max_size:
                best_level = i
            else:
                break

        level_size = self.level_dimensions[best_level]

        # Read the whole image at the selected level.
        # Note: This might be memory-intensive for some backends/levels.
        thumb = self.read_region(location=(0, 0), level=best_level, size=level_size)

        level_max_dim = max(level_size)
        if level_max_dim <= max_size:
            return thumb

        scale = max_size / float(level_max_dim)
        out_w = max(1, int(round(level_size[0] * scale)))
        out_h = max(1, int(round(level_size[1] * scale)))
        if (out_w, out_h) == (thumb.shape[1], thumb.shape[0]):
            return thumb

        try:
            import cv2  # type: ignore

            return cv2.resize(thumb, (out_w, out_h), interpolation=cv2.INTER_AREA)
        except Exception:
            try:
                from PIL import Image  # type: ignore

                return np.asarray(
                    Image.fromarray(thumb).resize((out_w, out_h), Image.Resampling.LANCZOS)
                )
            except Exception:
                return thumb

    # ------------------------------------------------------------------
    # Pyramid helpers – passthrough to underlying driver/openslide
    # ------------------------------------------------------------------
    @property
    def level_count(self) -> Optional[int]:
        """Number of pyramid levels or *None* if unknown."""
        if self.metadata is not None:
            return len(self.metadata.level_downsamples)
        return None

    @property
    def level_dimensions(self) -> list[tuple[int, int]] | None:
        """Dimensions for each pyramid level if available."""
        if self.metadata is not None:
            return [
                (int(self.metadata.width / downsample), int(self.metadata.height / downsample))
                for downsample in self.metadata.level_downsamples
            ]
        return None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    # _detect_format removed – replaced by shared utility

    # ----------------------- metadata extractors ----------------------
    def _extract_openslide_metadata(self, slide: Any, fmt: str) -> WSIMetadata:
        level_downsamples = list(map(float, slide.level_downsamples))  # type: ignore[arg-type]
        mpp_x = float(slide.properties.get("openslide.mpp-x", 0)) or 0.25
        mpp_y = float(slide.properties.get("openslide.mpp-y", 0)) or 0.25
        magnifications = []
        mag = slide.properties.get("aperio.AppMag") or slide.properties.get("openslide.objective-power")
        if mag is not None:
            try:
                magnifications.append(int(float(mag)))
            except ValueError:
                pass
        additional = dict(slide.properties)
        return WSIMetadata(
            width=slide.dimensions[0],
            height=slide.dimensions[1],
            pixel_size_x=mpp_x,
            pixel_size_y=mpp_y,
            magnification_levels=magnifications,
            format_type=fmt,
            level_downsamples=level_downsamples,
            additional_metadata=additional,
        )

    def _extract_ome_metadata(self, img: Any) -> WSIMetadata:  # pyvips.Image
        width, height = img.width, img.height
        # OME-TIFF pixel size may be stored in resolution unit tags; omitted here
        return WSIMetadata(
            width=width,
            height=height,
            pixel_size_x=0.25,  # placeholder
            pixel_size_y=0.25,
            magnification_levels=[],
            format_type="ome.tif",
            level_downsamples=[1.0],
        )

    def _extract_qpproj_metadata(self, project_json: dict[str, Any]) -> WSIMetadata:
        images = project_json.get("images", [])
        if not images:
            raise UnsupportedFormatError("QuPath project file contains no image entries.")

        ref = images[0]
        server_builder = ref.get("serverBuilder") or {}
        meta = server_builder.get("metadata") or {}
        pixel_calibration = meta.get("pixelCalibration") or {}
        pixel_width = pixel_calibration.get("pixelWidth") or {}
        pixel_height = pixel_calibration.get("pixelHeight") or {}

        width = int(meta.get("width", 0) or 0)
        height = int(meta.get("height", 0) or 0)

        if width <= 0 or height <= 0:
            raise UnsupportedFormatError(
                f"First image entry in QuPath project has invalid dimensions (width={width}, height={height})."
            )

        level_downsamples: list[float] = []
        for level in meta.get("levels", []):
            if not isinstance(level, dict):
                continue
            try:
                downsample = float(level.get("downsample", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if downsample > 0:
                level_downsamples.append(downsample)
        if not level_downsamples:
            level_downsamples = [1.0]

        pixel_size_x = float(pixel_width.get("value", 0.0) or 0.0)
        pixel_size_y = float(pixel_height.get("value", 0.0) or 0.0)
        if pixel_size_x <= 0 or pixel_size_y <= 0:
            raise UnsupportedFormatError("QuPath project metadata is missing pixel calibration values.")

        magnification_levels: list[int] = []
        try:
            magnification = float(meta.get("magnification", 0.0) or 0.0)
        except (TypeError, ValueError):
            magnification = 0.0
        if magnification > 0:
            magnification_levels.append(int(round(magnification)))

        return WSIMetadata(
            width=width,
            height=height,
            pixel_size_x=pixel_size_x,
            pixel_size_y=pixel_size_y,
            magnification_levels=magnification_levels,
            format_type="qpproj",
            level_downsamples=level_downsamples,
            additional_metadata={
                "images": images,
                "preferred_tile_width": meta.get("preferredTileWidth"),
                "preferred_tile_height": meta.get("preferredTileHeight"),
            },
        )


    # BIOFORMATS SUPPORT COMMENTED OUT - Refactoring 2025-11-28
    # def _extract_bioformats_metadata(self, driver: "BioformatsDriver") -> WSIMetadata:
    #     """Parse basic metadata from a :class:`BioformatsDriver`."""
    # 
    #     # --- Dimensions ---
    #     rdr = driver._reader  # pylint: disable=protected-access
    # 
    #     try:
    #         width = rdr.rdr.getSizeX()
    #         height = rdr.rdr.getSizeY()
    #     except Exception:
    #         width = height = 0
    # 
    #     # --- Pixel size ---
    #     px = py = 0.25  # sensible default when absent (units µm)
    #     if driver.ome_xml:
    #         import xml.etree.ElementTree as _ET
    # 
    #         try:
    #             root = _ET.fromstring(driver.ome_xml)
    #             # Handle both namespaced and non-namespaced OME
    #             pixels_el = root.find(".//{http://www.openmicroscopy.org/Schemas/OME/2016-06}Pixels")
    #             if pixels_el is None:
    #                 pixels_el = root.find(".//Pixels")
    #             if pixels_el is not None:
    #                 px_attr = pixels_el.attrib.get("PhysicalSizeX")
    #                 py_attr = pixels_el.attrib.get("PhysicalSizeY")
    #                 if px_attr:
    #                     px = float(px_attr)
    #                 if py_attr:
    #                     py = float(py_attr)
    #         except Exception:
    #             # XML malformed or attrs missing – keep defaults
    #             pass
    # 
    #     # --- Pyramid level downsamples ---
    #     level_downsamples = [1.0]
    #     try:
    #         series_cnt = rdr.rdr.getSeriesCount()
    #         if series_cnt > 1:
    #             base_w = width or 1
    #             current_series = rdr.rdr.getSeries()
    #             for s in range(1, series_cnt):
    #                 rdr.rdr.setSeries(s)
    #                 w_s = rdr.rdr.getSizeX()
    #                 level_downsamples.append(base_w / w_s)
    #             rdr.rdr.setSeries(current_series)  # restore
    #     except Exception:
    #         pass
    # 
    #     # --- Format type via detection helper ---
    #     try:
    #         fmt = detect_format(driver._path)
    #     except Exception:
    #         fmt = "bioformats"
    # 
    #     return WSIMetadata(
    #         width=width,
    #         height=height,
    #         pixel_size_x=px,
    #         pixel_size_y=py,
    #         magnification_levels=[],
    #         format_type=fmt,
    #         level_downsamples=level_downsamples,
    #     )


    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------
    def __enter__(self) -> "WSIImporter":  # pragma: no cover
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb):  # pragma: no cover
        self.close()
        return False  # propagate exceptions
