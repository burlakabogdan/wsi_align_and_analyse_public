from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

__all__ = [
    "WSIMetadata",
]


@dataclass
class WSIMetadata:
    """Container class for whole-slide image metadata.

    Parameters
    ----------
    width, height
        Full-resolution image dimensions in **pixels**.
    pixel_size_x, pixel_size_y
        Physical size of a pixel along *x* and *y* axes (**µm / pixel**).
    magnification_levels
        List of magnification levels available in the slide pyramid
        (e.g. ``[40, 20, 10]``). Empty list if unknown.
    format_type
        Detected file format (``svs``, ``vsi``, ``ome.tif`` …).
    level_downsamples
        Down-sample factors for pyramid levels where
        ``level_downsamples[i]`` corresponds to the factor required to obtain
        level *i* from the base level (1.0 for level-0).
    additional_metadata
        Arbitrary key–value pairs with format-specific information.
    """

    width: int
    height: int
    pixel_size_x: float
    pixel_size_y: float
    magnification_levels: List[int] = field(default_factory=list)
    format_type: str = ""
    level_downsamples: List[float] = field(default_factory=list)
    additional_metadata: Dict[str, Any] = field(default_factory=dict)

    # ---------------------------------------------------------------------
    # Dataclass hooks
    # ---------------------------------------------------------------------
    def __post_init__(self) -> None:  # noqa: D401 – imperative mood fine
        """Run basic validation after initialisation."""
        self._validate()

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """Return a plain-Python dictionary representation."""
        return asdict(self)

    def to_json(self, *, indent: Optional[int] = None) -> str:  # noqa: D401
        """Serialise the metadata to a JSON **string**."""
        return json.dumps(self.to_dict(), indent=indent)

    # ------------------------------------------------------------------
    # Class helpers
    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WSIMetadata":
        """Construct :class:`WSIMetadata` from a mapping object."""
        return cls(**data)

    @classmethod
    def from_json(cls, data: str) -> "WSIMetadata":
        """Construct :class:`WSIMetadata` from a JSON **string**."""
        return cls.from_dict(json.loads(data))

    # ------------------------------------------------------------------
    # Comparisons / representation
    # ------------------------------------------------------------------
    def __eq__(self, other: object) -> bool:  # noqa: D401, Dunder, DW002
        if not isinstance(other, WSIMetadata):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __repr__(self) -> str:  # noqa: D401 – simple representation OK
        return (
            "WSIMetadata("  # pragma: no cover – trivial
            f"{self.width}×{self.height}px, {self.format_type!s})"
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _validate(self) -> None:
        """Validate field values and raise :class:`ValueError` on problems."""
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Image width and height must be positive integers")
        if self.pixel_size_x <= 0 or self.pixel_size_y <= 0:
            raise ValueError("Pixel size must be a positive real value")
        if not isinstance(self.magnification_levels, list):
            raise TypeError("magnification_levels must be a list")
        if self.format_type == "":
            raise ValueError("format_type may not be empty")
