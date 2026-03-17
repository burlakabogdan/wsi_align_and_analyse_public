"""Driver factory selecting optimal backend for a WSI file.

Encapsulates the logic that used to sit in :pymeth:`WSIImporter.open` so it can
be reused from tests or CLI utilities.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Tuple, Type, Union, List
import sys
import logging

from .format_detection import detect_format
from .slideio_drivers import OMETIFFDriver  # type: ignore
from .openslide_driver import OpenSlideDriver  # type: ignore
from .qpproj_driver import QPProjectDriver
from ..utils.profiler_decorator import profile_function, profile_section

# New lightweight OME-TIFF backend based on *tifffile*
try:
    from .tifffile_driver import TifffileDriver  # type: ignore
except ModuleNotFoundError as exc:  # pragma: no cover – optional dependency
    TifffileDriver = None  # type: ignore
    _TIFF_IMPORT_ERROR = exc

# Safely import optional Bio-Formats helpers
# try:
#     from .bioformats_handlers import OMETiffBioformatsDriver  # type: ignore
# except ModuleNotFoundError:  # pragma: no cover – optional dependency
#     OMETiffBioformatsDriver = None  # type: ignore

# try:
#     from .bioformats_driver import BioformatsDriver  # type: ignore
# except ModuleNotFoundError:  # pragma: no cover – optional dependency
#     BioformatsDriver = None  # type: ignore

# Import Java libraries safely
# try:
#     import jnius
#     import jnius_config
#     from jnius import autoclass, cast, JavaException, java
#     has_java = True
# except ImportError:
    # has_java = False 
 
try:
    import openslide  # type: ignore
except ModuleNotFoundError:  # pragma: no cover – optional dependency
    openslide = None  # type: ignore

try:
    import slideio  # type: ignore
    has_slideio = True
except ModuleNotFoundError:  # pragma: no cover – optional dependency
    slideio = None  # type: ignore
    has_slideio = False

from .vsi_driver import VsiDriver  # type: ignore

__all__ = ["create_driver", "BackendSelectionError"]

log = logging.getLogger(__name__)


class BackendSelectionError(RuntimeError):
    """Raised when no backend can open a slide."""


@profile_function(min_ms=2.0, tag="wsi.backend")
def create_driver(p: Union[str, Path]):
    """Return a WSI driver suitable for the given path.

    May return None if no suitable driver is available.

    Important for `.vsi` files: the current active runtime path is
    `backend_factory -> wsi.vsi_driver.VsiDriver -> slideio` whenever
    SlideIO is installed. This is the backend path the viewer currently uses
    for Olympus VSI slides.
    """
    fmt = None

    # --- SlideIO backend (HIGHEST PRIORITY) --------------------------------
    if has_slideio:
        with profile_section("create_driver.detect_format", min_ms=1.0, tag="wsi.backend"):
            fmt = detect_format(p)
        if fmt == "vsi":
            # Active `.vsi` backend selection.
            #
            # Even if other backends are available in the environment (for
            # example OpenSlide), the application currently routes VSI files to
            # `wsi.vsi_driver.VsiDriver`, which wraps `slideio.open_slide(...,
            # "VSI")`. Keep this comment in sync with the actual selection
            # logic because the project is designed to support multiple
            # backends and it is easy to assume `.vsi` follows the generic
            # OpenSlide path when it does not.
            driver = VsiDriver(p)
            log.debug("Selected .vsi backend: %s", type(driver).__name__)
            return driver
        # Keep OME-TIFF handling here if needed, or move to its own section
        # if fmt == "ome.tif":
        #     return get_tiff_driver(p)

    p = Path(p)
    str_path = str(p).lower()
    
    log.debug(f"Creating driver for path: {p}")

    fmt = None
    candidates = []
    
    # Detect the file format
    if p.suffix.lower() == ".qpproj":
        fmt = "qupath"
        log.debug(f"Detected QuPath project format")
        return QPProjectDriver(p)
        
    # ------------------------------------------------------------------
    # Legacy logic for other formats (SVS / NDPI / OME-TIFF, etc.) remains
    # ------------------------------------------------------------------

    # Existing Bio-Formats/JVM handling kept below (unreachable for VSI)
    is_vsi_dummy, associated_files = False, []  # placeholders to preserve existing vars

    # --------- original lengthy block retained for non-VSI formats ---------
    if p.name.lower().endswith(".ome.tif"):
        fmt = "ome.tif"
        log.debug("Detected OME-TIFF by file name")
        # BIOFORMATS SUPPORT COMMENTED OUT - Refactoring 2025-11-28
        # candidates = (
        #     [TifffileDriver, OMETiffBioformatsDriver, OMETIFFDriver] if has_java
        #     else [TifffileDriver, OMETIFFDriver]
        # )
        candidates = [TifffileDriver, OMETIFFDriver]
        # Try candidates in order and return first that succeeds
        driver = _select_candidate(candidates, str(p))
        log.debug("create_driver chose: %s", driver.__class__.__name__)
        return driver
                    
    if p.suffix.lower() == ".ndpi":
        log.debug(f"Detected NDPI format")
        log.debug("create_driver chose: OpenSlideDriver")
        if openslide is None:
            raise BackendSelectionError("openslide library not available for NDPI format")

        try:
            return OpenSlideDriver(str(p))
        except Exception as exc:  # pragma: no cover – handled similarly
            raise BackendSelectionError(f"OpenSlideDriver failed: {exc}") from exc
    
    if p.suffix.lower() in (".tif", ".tiff"):
        log.debug(f"Detected standard TIFF format, trying OpenSlide")
        if openslide is not None:
            try:
                return OpenSlideDriver(str(p))
            except Exception as exc:
                log.warning(f"OpenSlideDriver failed for TIFF: {exc}")
                # BIOFORMATS SUPPORT COMMENTED OUT - Refactoring 2025-11-28
                # Try Bio-Formats next if available
                # if has_java:
                #     log.info(f"Trying BioformatsDriver for TIFF")
                #     try:
                #         driver = BioformatsDriver(str(p))
                #         log.info(f"Successfully opened TIFF with BioformatsDriver")
                #         return driver
                #     except Exception as bioformats_exc:
                #         log.warning(f"BioformatsDriver failed for TIFF: {bioformats_exc}")
                # If we get here, continue to format detection below
        else:
            log.warning("OpenSlide not available for TIFF format")
            # BIOFORMATS SUPPORT COMMENTED OUT - Refactoring 2025-11-28
            # Try Bio-Formats if available
            # if has_java:
            #     log.info(f"Trying BioformatsDriver for TIFF (OpenSlide not available)")
            #     try:
            #         driver = BioformatsDriver(str(p))
            #         log.info(f"Successfully opened TIFF with BioformatsDriver")
            #         return driver
            #     except Exception as bioformats_exc:
            #         log.warning(f"BioformatsDriver failed for TIFF: {bioformats_exc}")
            # Continue to next detection methods
            
    # Try to detect format for other types
    try:
        fmt = detect_format(p)
        log.info(f"Format detection suggests: {fmt}")
    except Exception as e:
        log.warning(f"Format detection failed: {e}")
        fmt = p.suffix.lower()
            
    # For unknown formats, try openslide first if available
    if openslide is not None:
        try:
            return OpenSlideDriver(str(p))
        except Exception:
            pass
        
        # BIOFORMATS SUPPORT COMMENTED OUT - Refactoring 2025-11-28
        # Then try Bio-Formats as a fallback for unknown formats
        # if has_java:
        #     candidates.append(BioformatsDriver)
            
        if not candidates:
            raise BackendSelectionError(f"Unsupported format: {fmt}")

    # --- Fallback to OpenSlide --------------------------------------------
    debug_mode = os.environ.get("WSI_DEBUG", "0").lower() in ("1", "true", "yes")
    last_exc: Exception | None = None
    for cls in candidates:
        res = _try(cls, p)
        if not isinstance(res, Exception):
            log.info(f"Successfully opened {p} with {cls.__name__}")
            log.debug("create_driver chose: %s", cls.__name__)
            return res
        
        # Avoid referencing Java in the warning message if it's not available
        if "java" in str(res) and not has_java:
            message = f"Java dependency error: {type(res).__name__}"
        else:
            message = str(res)
            
        warnings.warn(message, RuntimeWarning)
        if debug_mode:
            log.debug("Failed with %s: %s", cls.__name__, message)
        
        log.warning(f"Failed to open {p} with {cls.__name__}: {res}")
        last_exc = res
        

    raise BackendSelectionError(str(last_exc) if last_exc else "No backend available")


def _try(cls, path):
    """Try to instantiate *cls* with *path*.

    On success, return an instance of *cls*. On failure, return the exception.
    """
    try:
        log.debug("Trying %s for %s", cls.__name__, path)
        return cls(path)
    except Exception as exc:
        log.debug("%s failed for %s: %s", cls.__name__, path, exc, exc_info=True)
        return exc


def _select_candidate(candidates, path):
    """Try candidates in order and return first that succeeds."""
    for cls in candidates:
        try:
            return cls(path)
        except Exception as exc:
            log.debug("%s failed for %s: %s", cls.__name__, path, exc)
    raise BackendSelectionError("No backend available")


# ------------------------------------------------------------------
# Convenience helpers expected by legacy code
# ------------------------------------------------------------------

def get_tiff_driver(path: Union[str, Path]):  # noqa: D401 – simple wrapper
    """Return a driver for *OME-TIFF* slides (``*.ome.tif[f]``).  Back-end
    selection logic mirrors :pyfunc:`get_vsi_driver` but uses the
    ``WSI_BACKEND_TIFF`` environment variable and TIFF-capable drivers.
    """
    backend_pref = os.environ.get("WSI_BACKEND_TIFF", "").lower()

    if backend_pref == "tifffile" and TifffileDriver is not None:
        return TifffileDriver(path)
    if backend_pref == "slideio":
        return OMETIFFDriver(path)
    # BIOFORMATS SUPPORT COMMENTED OUT - Refactoring 2025-11-28
    # if (
    #     backend_pref == "bioformats"
    #     and OMETiffBioformatsDriver is not None
    #     and BioformatsDriver is not None
    # ):
    #     return OMETiffBioformatsDriver(path)
    
    if TifffileDriver is None:
        log.debug("TifffileDriver import failed: %s", _TIFF_IMPORT_ERROR)

    # Auto-select – prefer Tifffile when available
    if TifffileDriver is not None:
        try:
            return TifffileDriver(path)
        except Exception:  # pragma: no cover – fall back
            pass
    # Default to SlideIO if available, otherwise use Bio-Formats
    if has_slideio:
        try:
            return OMETIFFDriver(path)
        except Exception:  # pragma: no cover – fall back
            pass
    # BIOFORMATS SUPPORT COMMENTED OUT - Refactoring 2025-11-28
    # if OMETiffBioformatsDriver is not None and BioformatsDriver is not None:
    #     return OMETiffBioformatsDriver(path)
    return OMETIFFDriver(path)
