from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

from PyQt6.QtWidgets import QLabel

from wsi_align_and_analyse.viewer.slide_viewer import SlideViewer
from wsi_align_and_analyse.wsi.metadata import WSIMetadata


def test_metadata_tooltip_shows_magnification_and_source(qtbot) -> None:
    class _ViewerStub:
        def __init__(self) -> None:
            self._metadata_storage = {
                1: WSIMetadata(
                    width=63414,
                    height=64215,
                    pixel_size_x=0.2736,
                    pixel_size_y=0.2736,
                    magnification_levels=[20],
                    format_type="vsi",
                    level_downsamples=[1.0, 2.0, 4.0],
                    additional_metadata={"metadata_source": "qpproj"},
                )
            }
            self._slides = {1: SimpleNamespace(importer=SimpleNamespace(path="slide_20x.vsi"))}
            self.metadata_icon = QLabel()
            self._moved = False

        def _update_metadata_icon_position(self) -> None:
            self._moved = True

    viewer = _ViewerStub()
    qtbot.addWidget(viewer.metadata_icon)

    SlideViewer._update_metadata_tooltip(cast(Any, viewer))

    tooltip = viewer.metadata_icon.toolTip()
    assert "Pixel size: 0.2736 × 0.2736 µm" in tooltip


def test_metadata_tooltip_uses_explicit_additional_pixel_sizes(qtbot) -> None:
    class _ViewerStub:
        def __init__(self) -> None:
            self._metadata_storage = {
                1: SimpleNamespace(
                    width=63414,
                    height=64215,
                    pixel_size_x=0.0,
                    pixel_size_y=0.0,
                    magnification_levels=[20],
                    format_type="vsi",
                    level_downsamples=[1.0, 2.0, 4.0],
                    additional_metadata={
                        "metadata_source": "qpproj",
                        "pixel_size_x": 0.273629605377999,
                        "pixel_size_y": 0.27362779392964287,
                    },
                )
            }
            self._slides = {1: SimpleNamespace(importer=SimpleNamespace(path="slide_20x.vsi"))}
            self.metadata_icon = QLabel()

        def _update_metadata_icon_position(self) -> None:
            return None

    viewer = _ViewerStub()
    qtbot.addWidget(viewer.metadata_icon)

    SlideViewer._update_metadata_tooltip(cast(Any, viewer))

    tooltip = viewer.metadata_icon.toolTip()
    assert "Pixel size: 0.2736 × 0.2736 µm" in tooltip


def test_metadata_tooltip_converts_meter_scale_pixel_sizes(qtbot) -> None:
    class _ViewerStub:
        def __init__(self) -> None:
            self._metadata_storage = {
                1: SimpleNamespace(
                    width=63414,
                    height=64215,
                    pixel_size_x=2.7363e-07,
                    pixel_size_y=2.7363e-07,
                    magnification_levels=[20],
                    format_type="vsi",
                    level_downsamples=[1.0, 2.0, 4.0],
                    additional_metadata={"metadata_source": "qpproj"},
                )
            }
            self._slides = {1: SimpleNamespace(importer=SimpleNamespace(path="slide_20x.vsi"))}
            self.metadata_icon = QLabel()

        def _update_metadata_icon_position(self) -> None:
            return None

    viewer = _ViewerStub()
    qtbot.addWidget(viewer.metadata_icon)

    SlideViewer._update_metadata_tooltip(cast(Any, viewer))

    tooltip = viewer.metadata_icon.toolTip()
    assert "Pixel size: 0.2736 × 0.2736 µm" in tooltip
    assert "Magnification: 20x" in tooltip
    assert "Metadata source: qpproj" in tooltip
    assert viewer.metadata_icon.isVisible()


def test_metadata_tooltip_formats_channel_dicts(qtbot) -> None:
    class _ViewerStub:
        def __init__(self) -> None:
            self._metadata_storage = {
                1: WSIMetadata(
                    width=63414,
                    height=64215,
                    pixel_size_x=0.2736,
                    pixel_size_y=0.2736,
                    magnification_levels=[20],
                    format_type="vsi",
                    level_downsamples=[1.0, 2.0, 4.0],
                    additional_metadata={
                        "metadata_source": "qpproj",
                        "channels": [
                            {"name": "Red", "color": -65536},
                            {"name": "Green", "color": -16711936},
                            {"name": "Blue", "color": -16776961},
                        ],
                    },
                )
            }
            self._slides = {1: SimpleNamespace(importer=SimpleNamespace(path="slide_20x.vsi"))}
            self.metadata_icon = QLabel()

        def _update_metadata_icon_position(self) -> None:
            return None

    viewer = _ViewerStub()
    qtbot.addWidget(viewer.metadata_icon)

    SlideViewer._update_metadata_tooltip(cast(Any, viewer))

    tooltip = viewer.metadata_icon.toolTip()
    assert "Channels: Red, Green, Blue" in tooltip


def test_metadata_tooltip_uses_pixel_calibration_when_pixel_size_is_zero(qtbot) -> None:
    class _ViewerStub:
        def __init__(self) -> None:
            self._metadata_storage = {
                1: SimpleNamespace(
                    width=63414,
                    height=64215,
                    pixel_size_x=0.0,
                    pixel_size_y=0.0,
                    magnification_levels=[20],
                    format_type="vsi",
                    level_downsamples=[1.0, 2.0, 4.0],
                    additional_metadata={
                        "metadata_source": "qpproj",
                        "pixelCalibration": {
                            "pixelWidth": {"value": 0.273629605377999, "unit": "µm"},
                            "pixelHeight": {"value": 0.27362779392964287, "unit": "µm"},
                        },
                    },
                )
            }
            self._slides = {1: SimpleNamespace(importer=SimpleNamespace(path="slide_20x.vsi"))}
            self.metadata_icon = QLabel()

        def _update_metadata_icon_position(self) -> None:
            return None

    viewer = _ViewerStub()
    qtbot.addWidget(viewer.metadata_icon)

    SlideViewer._update_metadata_tooltip(cast(Any, viewer))

    tooltip = viewer.metadata_icon.toolTip()
    assert "Pixel size: 0.2736 × 0.2736 µm" in tooltip
