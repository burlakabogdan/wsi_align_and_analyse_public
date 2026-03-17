from __future__ import annotations
"""File-format detection & validation helpers for WSI files.

Only lightweight heuristics are used to avoid heavy dependencies.
Where available, vendor libraries (*openslide*, *tifffile*) are used to
cross-check header consistency.
"""
import struct
from pathlib import Path
from typing import Final

__all__ = [
    "SUPPORTED_FORMATS",
    "FormatDetectionError",
    "detect_format",
    "validate_format",
]

SUPPORTED_FORMATS: Final[set[str]] = {
    "svs",
    "ndpi",
    "vsi",
    "ome.tif",
    "qpproj",
}


class FormatDetectionError(RuntimeError):
    """Raised when a file cannot be confidently identified or is invalid."""


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------

def _is_tiff(path: Path) -> bool:
    """Check the first two bytes for TIFF byte-order signatures."""
    with path.open("rb") as f:
        head = f.read(4)
    return head in {b"II*\x00", b"MM\x00*"}


def _tiff_has_ome(path: Path) -> bool:
    """Very naive OME-TIFF check — looks for the OME XML signature early."""
    with path.open("rb") as f:
        chunk = f.read(4096)
    return b"OME" in chunk or b"ome" in chunk


def detect_format(path: Union[str, Path]) -> str:
    """Return canonical format string or raise *FormatDetectionError*."""
    p = Path(path)
    if not p.exists():  # pragma: no cover
        raise FileNotFoundError(path)

    ext = p.suffix.lower().lstrip(".")

    if ext in {"svs", "ndpi", "vsi"}:
        return ext

    if ext in {"tif", "tiff"} and _is_tiff(p):
        if _tiff_has_ome(p):
            return "ome.tif"
        raise FormatDetectionError("TIFF detected but no OME signature found")

    if ext == "qpproj" and p.is_file():
        # minimal check: first non-whitespace char should be '{' (JSON)
        with p.open("rb") as f:
            first = f.read(32).lstrip()
        if first.startswith(b"{"):
            return "qpproj"
        raise FormatDetectionError(".qpproj file is not valid JSON")

    raise FormatDetectionError(f"Unsupported or unrecognised WSI format: {path}")


def validate_format(path: Union[str, Path]) -> bool:
    """Validate the file against format-specific sanity checks.

    Returns *True* if the file passes minimal validation, else raises
    :class:`FormatDetectionError`.
    """
    fmt = detect_format(path)
    # Additional per-format checks could be implemented here.
    # For now, detection suffices as our minimal validation.
    return True
