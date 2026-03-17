from __future__ import annotations

import json

import numpy as np

from wsi_align_and_analyse.db import models as m
from wsi_align_and_analyse.logic.transfer_service import TransferService
from wsi_align_and_analyse.logic.warp_field import TPSWarpField


def _polygon() -> str:
    return json.dumps(
        {
            "type": "Polygon",
            "coordinates": [
                [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 0.0]],
            ],
        }
    )


def _seed_pair_with_cell(db_session):
    project = m.Project(name="P", status="active", version=1, is_deleted=False)
    db_session.add(project)
    db_session.flush()

    donor = m.WsiFile(path="donor.svs", project_id=project.id)
    target = m.WsiFile(path="target.svs", project_id=project.id)
    db_session.add_all([donor, target])
    db_session.flush()

    feat = m.Feature(
        wsi_id=donor.id,
        object_type="cell",
        class_name="Positive",
        classification_color=[255, 0, 0],
        geometry_json=_polygon(),
        nucleus_json=None,
        guid_qupath="g-1",
    )
    db_session.add(feat)
    db_session.flush()

    db_session.add_all(
        [
            m.FeaturePoint(
                feature_id=feat.id,
                seq=0,
                is_nucleus=False,
                x_orig=0.0,
                y_orig=0.0,
                x_aligned=None,
                y_aligned=None,
            ),
            m.FeaturePoint(
                feature_id=feat.id,
                seq=1,
                is_nucleus=False,
                x_orig=10.0,
                y_orig=0.0,
                x_aligned=None,
                y_aligned=None,
            ),
            m.FeaturePoint(
                feature_id=feat.id,
                seq=2,
                is_nucleus=False,
                x_orig=10.0,
                y_orig=10.0,
                x_aligned=None,
                y_aligned=None,
            ),
        ]
    )
    db_session.add(
        m.FeatureMeasurement(
            feature_id=feat.id,
            name="Area",
            value=123.0,
        )
    )
    db_session.commit()
    return donor, target, feat


def _add_tps_row(db_session, *, moving_wsi_id: int, ref_wsi_id: int) -> None:
    src = np.array(
        [[0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [100.0, 100.0]],
        dtype=np.float64,
    )
    dst = src + np.array([3.0, 5.0], dtype=np.float64)
    wf = TPSWarpField(src_pts=src, dst_pts=dst)
    row = m.WsiTpsWarpField(
        moving_wsi_id=moving_wsi_id,
        ref_wsi_id=ref_wsi_id,
        n_landmarks=wf.n_landmarks,
        regularization=wf.regularization,
    )
    row.set_warp_data(wf.to_dict())
    db_session.add(row)
    db_session.commit()


def test_transfer_same_method_is_idempotent_and_refreshes_points(db_session) -> None:
    donor, target, src_feat = _seed_pair_with_cell(db_session)
    service = TransferService(db_session)

    service.transfer(
        source_wsi_ids=[donor.id],
        target_wsi_id=target.id,
        skip_overlapping_cells=False,
        use_tps=False,
        transfer_method="affine",
        copy_slide_transform=False,
    )

    first = (
        db_session.query(m.Feature)
        .filter(
            m.Feature.wsi_id == target.id,
            m.Feature.guid_qupath == src_feat.guid_qupath,
            m.Feature.transfer_method == "affine",
            m.Feature.transferred_from_wsi_id == donor.id,
        )
        .one()
    )
    first_transfer_id = int(first.transfer_id or 0)
    first_points = (
        db_session.query(m.FeaturePoint)
        .filter(m.FeaturePoint.feature_id == first.id)
        .order_by(m.FeaturePoint.seq)
        .all()
    )
    first_aligned = [(float(p.x_aligned), float(p.y_aligned)) for p in first_points]
    first_meas_count = (
        db_session.query(m.FeatureMeasurement)
        .filter(m.FeatureMeasurement.feature_id == first.id)
        .count()
    )

    donor.m02 = 3.0
    donor.m12 = 4.0
    db_session.commit()

    service.transfer(
        source_wsi_ids=[donor.id],
        target_wsi_id=target.id,
        skip_overlapping_cells=False,
        use_tps=False,
        transfer_method="affine",
        copy_slide_transform=False,
    )

    rows = (
        db_session.query(m.Feature)
        .filter(
            m.Feature.wsi_id == target.id,
            m.Feature.guid_qupath == src_feat.guid_qupath,
            m.Feature.transfer_method == "affine",
            m.Feature.transferred_from_wsi_id == donor.id,
        )
        .all()
    )
    assert len(rows) == 1
    updated = rows[0]
    assert updated.id == first.id
    assert int(updated.transfer_id or 0) > first_transfer_id

    updated_points = (
        db_session.query(m.FeaturePoint)
        .filter(m.FeaturePoint.feature_id == updated.id)
        .order_by(m.FeaturePoint.seq)
        .all()
    )
    updated_aligned = [(float(p.x_aligned), float(p.y_aligned)) for p in updated_points]
    assert updated_aligned != first_aligned

    updated_meas_count = (
        db_session.query(m.FeatureMeasurement)
        .filter(m.FeatureMeasurement.feature_id == updated.id)
        .count()
    )
    assert updated_meas_count == first_meas_count == 1


def test_transfer_different_methods_create_separate_sets(db_session) -> None:
    donor, target, src_feat = _seed_pair_with_cell(db_session)
    _add_tps_row(db_session, moving_wsi_id=donor.id, ref_wsi_id=target.id)
    service = TransferService(db_session)

    service.transfer(
        source_wsi_ids=[donor.id],
        target_wsi_id=target.id,
        skip_overlapping_cells=False,
        use_tps=False,
        transfer_method="affine",
        copy_slide_transform=False,
    )
    service.transfer(
        source_wsi_ids=[donor.id],
        target_wsi_id=target.id,
        skip_overlapping_cells=False,
        use_tps=True,
        transfer_method="tps",
        copy_slide_transform=False,
    )

    rows = (
        db_session.query(m.Feature)
        .filter(
            m.Feature.wsi_id == target.id,
            m.Feature.guid_qupath == src_feat.guid_qupath,
            m.Feature.transferred_from_wsi_id == donor.id,
            m.Feature.is_transferred.is_(True),
        )
        .all()
    )
    assert len(rows) == 2
    assert {r.transfer_method for r in rows} == {"affine", "tps"}


def test_transfer_preserves_source_guid_qupath(db_session) -> None:
    donor, target, src_feat = _seed_pair_with_cell(db_session)
    service = TransferService(db_session)

    service.transfer(
        source_wsi_ids=[donor.id],
        target_wsi_id=target.id,
        skip_overlapping_cells=False,
        use_tps=False,
        transfer_method="affine",
        copy_slide_transform=False,
    )

    transferred = (
        db_session.query(m.Feature)
        .filter(
            m.Feature.wsi_id == target.id,
            m.Feature.transferred_from_wsi_id == donor.id,
            m.Feature.transfer_method == "affine",
            m.Feature.is_transferred.is_(True),
        )
        .all()
    )
    assert len(transferred) == 1
    assert transferred[0].guid_qupath == src_feat.guid_qupath
