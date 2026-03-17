from __future__ import annotations

from PyQt6.QtCore import QItemSelectionModel

from wsi_align_and_analyse.gui.dialogs.feature_info_dialog import FeatureInfoDialog


def _sample_info() -> dict:
    return {
        "image": "target.svs",
        "object_id": "guid-123",
        "name": "PathAnnotationObject",
        "class": "Tumor",
        "parent": "Image",
        "roi": "Polygon",
        "centroid_x": 123.5,
        "centroid_y": 456.75,
        "centroid_x_um": 30.875,
        "centroid_y_um": 114.1875,
        "exported_class_name": "TumorTransferred",
        "transferred_from_wsi_filename": "donor.svs",
        "class_name": "Tumor",
        "guid_qupath": "guid-123",
        "measurements": [
            {"name": "Area", "value": 12.5},
            {"name": "Perimeter", "value": 8.25},
        ],
    }


def test_feature_info_dialog_hides_duplicate_rows_and_measurement_prefix(qtbot) -> None:
    dialog = FeatureInfoDialog(_sample_info())
    qtbot.addWidget(dialog)

    fields = [dialog._table.item(row, 0).text() for row in range(dialog._table.rowCount())]

    assert "Object ID" not in fields
    assert "Class" not in fields
    assert "Exported class name" in fields
    assert "Transferred from wsi(filename)" in fields
    assert "Guid qupath" in fields
    assert "Centroid X" in fields
    assert "Centroid Y" in fields
    assert "Centroid X µm" in fields
    assert "Centroid Y µm" in fields
    assert "Area" in fields
    assert "Perimeter" in fields
    assert all(not field.startswith("feature_measurements") for field in fields)


def test_feature_info_dialog_can_copy_selected_rows_and_all_rows(qtbot) -> None:
    dialog = FeatureInfoDialog(_sample_info())
    qtbot.addWidget(dialog)

    selection_model = dialog._table.selectionModel()
    assert selection_model is not None

    flags = (
        QItemSelectionModel.SelectionFlag.Select
        | QItemSelectionModel.SelectionFlag.Rows
    )
    selection_model.select(dialog._table.model().index(0, 0), flags)
    selection_model.select(dialog._table.model().index(1, 0), flags)

    selected_text = dialog._copy_selected_rows_to_clipboard()
    assert selected_text == "Image\ttarget.svs\nName\tPathAnnotationObject"

    all_text = dialog._copy_all_rows_to_clipboard()

    assert "Image\ttarget.svs" in all_text
    assert "Area\t12.5" in all_text
    assert "Perimeter\t8.25" in all_text
