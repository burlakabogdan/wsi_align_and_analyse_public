from __future__ import annotations

from wsi_align_and_analyse.db.models import Project, WsiFile, WsiImportedMetadata, WsiSelectedLandmarkSetMetric
from wsi_align_and_analyse.gui.dialogs.landmark_set_stats_dialog import LandmarkSetStatsDialog


def test_landmark_set_stats_dialog_shows_px_and_um(qtbot, db_session) -> None:
    project = Project(name="proj", status="active")
    db_session.add(project)
    db_session.flush()

    ref = WsiFile(path="ref.vsi", project_id=project.id)
    mov = WsiFile(path="mov.vsi", project_id=project.id)
    db_session.add_all([ref, mov])
    db_session.flush()

    db_session.add(
        WsiImportedMetadata(
            wsi_id=ref.id,
            source_type="qpproj",
            width=1000,
            height=1000,
            pixel_size_x=0.5,
            pixel_size_y=0.5,
            objective_magnification=20.0,
            level_downsamples_json="[1.0, 2.0]",
        )
    )
    db_session.add(
        WsiSelectedLandmarkSetMetric(
            moving_wsi_id=mov.id,
            ref_wsi_id=ref.id,
            set_name="auto-grid",
            points_count=12,
            tre_loo_mean=2.0,
            tre_loo_p90=4.0,
            mean_ncc=0.82,
            inliers=10,
            detector_name="GridNCC",
            thumb_size=8192,
            stats_source="selection",
        )
    )
    db_session.commit()

    dialog = LandmarkSetStatsDialog(db_session)
    qtbot.addWidget(dialog)

    assert dialog.table.rowCount() == 1
    assert dialog.table.item(0, 4).text() == "2.00 px / 1.00 µm"
    assert dialog.table.item(0, 5).text() == "4.00 px / 2.00 µm"
