from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wsi_align_and_analyse.wsi.importer import WSIImporter
from wsi_align_and_analyse.wsi.metadata import WSIMetadata


@dataclass
class _DriverCounters:
    created: int = 0
    opened: int = 0
    closed: int = 0
    reads: int = 0


class _FakeDriver:
    def __init__(self, counters: _DriverCounters, format_type: str) -> None:
        self._counters = counters
        self.format_type = format_type
        self.metadata = WSIMetadata(
            width=512,
            height=512,
            pixel_size_x=0.25,
            pixel_size_y=0.25,
            level_downsamples=[1.0, 2.0],
            format_type=format_type,
        )
        self._counters.created += 1

    def open(self) -> None:
        self._counters.opened += 1

    def close(self) -> None:
        self._counters.closed += 1

    def read_region(self, location, level, size):
        self._counters.reads += 1
        return np.full((size[1], size[0], 3), fill_value=level + 1, dtype=np.uint8)


def test_vsi_read_region_reuses_persistent_driver(monkeypatch):
    counters = _DriverCounters()

    monkeypatch.setattr(
        "wsi_align_and_analyse.wsi.importer.detect_format",
        lambda _path: "vsi",
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.wsi.importer.create_driver",
        lambda _path: _FakeDriver(counters, "vsi"),
    )

    importer = WSIImporter("fake.vsi", lazy=True)

    arr1 = importer.read_region((0, 0), 0, (32, 32))
    arr2 = importer.read_region((64, 64), 1, (16, 16))

    assert arr1.shape == (32, 32, 3)
    assert arr2.shape == (16, 16, 3)
    assert counters.created == 1
    assert counters.opened == 1
    assert counters.reads == 2
    assert importer.metadata is not None
    assert importer._backend == "vsi"

    importer.close()
    assert counters.closed == 1


def test_non_vsi_read_region_keeps_ephemeral_driver(monkeypatch):
    counters = _DriverCounters()

    monkeypatch.setattr(
        "wsi_align_and_analyse.wsi.importer.detect_format",
        lambda _path: "ndpi",
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.wsi.importer.create_driver",
        lambda _path: _FakeDriver(counters, "openslide"),
    )

    importer = WSIImporter("fake.ndpi", lazy=True)

    importer.read_region((0, 0), 0, (32, 32))
    importer.read_region((64, 64), 0, (32, 32))

    assert counters.created == 2
    assert counters.opened == 2
    assert counters.closed == 2
    assert counters.reads == 2
