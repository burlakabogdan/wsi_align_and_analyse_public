from __future__ import annotations

import numpy as np
import pytest

from wsi_align_and_analyse.db import models as m
from wsi_align_and_analyse.logic.project_manager import ProjectManager
from wsi_align_and_analyse.logic.transfer_service import TransferService
from wsi_align_and_analyse.logic.warp_field import TPSWarpField


def _seed_project_with_slides(session):
    project = m.Project(name="Pairwise", status="active", version=1, is_deleted=False)
    session.add(project)
    session.flush()

    ref1 = m.WsiFile(path="ref1.svs", project_id=project.id)
    ref2 = m.WsiFile(path="ref2.svs", project_id=project.id)
    mov = m.WsiFile(path="mov.svs", project_id=project.id)
    session.add_all([ref1, ref2, mov])
    session.commit()
    return project, ref1, ref2, mov


def _add_pairwise_tps(session, *, moving_wsi_id: int, ref_wsi_id: int) -> TPSWarpField:
    src = np.array(
        [[0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [100.0, 100.0]],
        dtype=np.float64,
    )
    dst = src + np.array([float(ref_wsi_id), float(ref_wsi_id)], dtype=np.float64)
    wf = TPSWarpField(src_pts=src, dst_pts=dst)
    row = m.WsiTpsWarpField(
        moving_wsi_id=moving_wsi_id,
        ref_wsi_id=ref_wsi_id,
        n_landmarks=wf.n_landmarks,
        regularization=wf.regularization,
    )
    row.set_warp_data(wf.to_dict())
    session.add(row)
    session.commit()
    return wf


def test_project_manager_lists_multiple_pairs_for_one_moving(db_session) -> None:
    _, ref1, ref2, mov = _seed_project_with_slides(db_session)
    _add_pairwise_tps(db_session, moving_wsi_id=mov.id, ref_wsi_id=ref1.id)
    _add_pairwise_tps(db_session, moving_wsi_id=mov.id, ref_wsi_id=ref2.id)

    pm = ProjectManager(db_session)

    assert pm.has_tps_warp_field_for_pair(mov.id, ref1.id) is True
    assert pm.has_tps_warp_field_for_pair(mov.id, ref2.id) is True
    assert pm.get_tps_warp_field_for_pair(mov.id, ref1.id) is not None
    assert pm.get_tps_warp_field_for_pair(mov.id, ref2.id) is not None
    assert {ref_id for ref_id, _ in pm.list_tps_pairs_for_moving(mov.id)} == {ref1.id, ref2.id}


def test_transfer_raises_when_only_wrong_pair_tps_exists(db_session) -> None:
    _, ref1, ref2, mov = _seed_project_with_slides(db_session)
    _add_pairwise_tps(db_session, moving_wsi_id=mov.id, ref_wsi_id=ref1.id)

    service = TransferService(db_session)

    with pytest.raises(ValueError, match="No saved pairwise TPS warp exists"):
        service.transfer(
            source_wsi_ids=[mov.id],
            target_wsi_id=ref2.id,
            use_tps=True,
            skip_overlapping_cells=False,
        )
