from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Tuple

import numpy as np

from .base_driver import BaseWSIDriver
from .metadata import WSIMetadata


class QPProjectDriver(BaseWSIDriver):
    """Metadata-only driver for QuPath project files."""

    format_type = "qpproj"

    def _open_impl(self) -> None:
        project_json = json.loads(Path(self.path).read_text(encoding="utf-8"))
        images = project_json.get("images", [])
        if not images:
            raise RuntimeError("QuPath project file contains no image entries.")

        image_entry = images[0]
        server_builder = image_entry.get("serverBuilder") or {}
        meta = server_builder.get("metadata") or {}
        pixel_calibration = meta.get("pixelCalibration") or {}
        pixel_width = pixel_calibration.get("pixelWidth") or {}
        pixel_height = pixel_calibration.get("pixelHeight") or {}

        width = int(meta.get("width", 0) or 0)
        height = int(meta.get("height", 0) or 0)
        if width <= 0 or height <= 0:
            raise RuntimeError(
                f"First image entry in QuPath project has invalid dimensions (width={width}, height={height})."
            )

        pixel_size_x = float(pixel_width.get("value", 0.0) or 0.0)
        pixel_size_y = float(pixel_height.get("value", 0.0) or 0.0)
        if pixel_size_x <= 0 or pixel_size_y <= 0:
            raise RuntimeError("QuPath project metadata is missing pixel calibration values.")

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

        magnification_levels: list[int] = []
        try:
            magnification = float(meta.get("magnification", 0.0) or 0.0)
        except (TypeError, ValueError):
            magnification = 0.0
        if magnification > 0:
            magnification_levels.append(int(round(magnification)))

        self._metadata = WSIMetadata(
            width=width,
            height=height,
            pixel_size_x=pixel_size_x,
            pixel_size_y=pixel_size_y,
            magnification_levels=magnification_levels,
            format_type=self.format_type,
            level_downsamples=level_downsamples,
            additional_metadata={
                "images": images,
                "metadata_source": self.format_type,
                "preferred_tile_width": meta.get("preferredTileWidth"),
                "preferred_tile_height": meta.get("preferredTileHeight"),
            },
        )

    def _close_impl(self) -> None:
        return None

    def read_region(
        self,
        location: Tuple[int, int],
        level: int,
        size: Tuple[int, int],
    ) -> np.ndarray:
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)

    @property
    def level_count(self) -> int:
        return len(self.metadata.level_downsamples)

    @property
    def level_dimensions(self) -> list[tuple[int, int]]:
        return [
            (
                int(round(self.metadata.width / downsample)),
                int(round(self.metadata.height / downsample)),
            )
            for downsample in self.metadata.level_downsamples
        ]
