from __future__ import annotations

import numpy as np
import pytest
from PyQt6.QtWidgets import QMessageBox

from wsi_align_and_analyse.db.models import Project, WsiFile
from wsi_align_and_analyse.gui.dialogs.alignment_dialog import AlignmentDialog


class _DummySignal:
    def __init__(self) -> None:
        self._callbacks = []

    def connect(self, callback, *args, **kwargs):
        self._callbacks.append(callback)
        return None

    def emit(self, *args):
        for callback in list(self._callbacks):
            callback(*args)


class _DummyLandmarkDialog:
    last_kwargs = None
    exec_emit_args = None

    def __init__(self, **kwargs):
        _DummyLandmarkDialog.last_kwargs = kwargs
        self.tps_applied = _DummySignal()

    def exec(self):
        if self.exec_emit_args is not None:
            self.tps_applied.emit(*self.exec_emit_args)
        return 0


class _DummyAligner:
    requires_landmarks = True
    name = "Landmark TPS"


class _DummyPos:
    def __init__(self, x: float, y: float) -> None:
        self._x = x
        self._y = y

    def x(self) -> float:
        return self._x

    def y(self) -> float:
        return self._y


class _DummySlide:
    def __init__(self, x: float, y: float) -> None:
        self._pos = _DummyPos(x, y)

    def pos(self):
        return self._pos


class _DummyViewer:
    def __init__(self, transform, pos_x: float, pos_y: float) -> None:
        self._transform = transform
        self._slides = {2: _DummySlide(pos_x, pos_y)}

    def get_slide_transform(self, wsi_id: int):
        return self._transform if wsi_id == 2 else None


@pytest.fixture

def alignment_pair(project_manager, db_session):
    project = Project(name="proj", status="active")
    db_session.add(project)
    db_session.flush()
    ref = WsiFile(path="ref.svs", project_id=project.id)
    mov = WsiFile(path="mov.svs", project_id=project.id, pos_x=40.0, pos_y=50.0, m02=2.0, m12=3.0)
    db_session.add_all([ref, mov])
    db_session.commit()
    project_manager.update_wsi_alignment(
        wsi_id=mov.id,
        ref_wsi_id=ref.id,
        transform_matrix={"m00": 1.0, "m01": 0.0, "m02": 2.0, "m10": 0.0, "m11": 1.0, "m12": 3.0},
        alignment_type="Manual",
        dice_coefficient=0.9,
    )
    db_session.refresh(mov)
    return ref, mov



def _prepare_dialog(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, alignment_pair, viewer=None, initial_ref_wsi_id=None, initial_mov_wsi_id=None):
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Ok))
    import wsi_align_and_analyse.gui.dialogs.landmark_dialog as landmark_module

    monkeypatch.setattr(landmark_module, "LandmarkDialog", _DummyLandmarkDialog)
    dialog = AlignmentDialog(project_manager, 1, initial_ref_wsi_id=initial_ref_wsi_id, initial_mov_wsi_id=initial_mov_wsi_id, viewer=viewer)
    qtbot.addWidget(dialog)
    dialog.aligners = {"dummy": _DummyAligner()}
    dialog.mode_combo.clear()
    dialog.mode_combo.addItem("Landmark TPS", userData="dummy")
    ref, mov = alignment_pair
    dialog.ref_wsi_combo.setCurrentIndex(dialog.ref_wsi_combo.findData(ref.id))
    dialog.mov_wsi_combo.setCurrentIndex(dialog.mov_wsi_combo.findData(mov.id))
    return dialog



def test_alignment_dialog_prefers_current_viewer_transform_for_landmark_prior(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, alignment_pair) -> None:
    viewer = _DummyViewer((1.0, 0.0, 10.0, 0.0, 1.0, 20.0), 100.0, 200.0)
    dialog = _prepare_dialog(qtbot, monkeypatch, project_manager, alignment_pair, viewer=viewer)

    dialog._on_align_clicked()

    affine = _DummyLandmarkDialog.last_kwargs["initial_affine_fullres"]
    assert np.allclose(affine, np.array([[1.0, 0.0, 110.0], [0.0, 1.0, 220.0]]))



def test_alignment_dialog_falls_back_to_db_transform_for_landmark_prior(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, alignment_pair) -> None:
    dialog = _prepare_dialog(qtbot, monkeypatch, project_manager, alignment_pair, viewer=None)

    dialog._on_align_clicked()

    affine = _DummyLandmarkDialog.last_kwargs["initial_affine_fullres"]
    assert np.allclose(affine, np.array([[1.0, 0.0, 42.0], [0.0, 1.0, 53.0]]))


def test_alignment_dialog_uses_saved_manual_alignment_even_if_slide_unlocked(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
    alignment_pair,
    db_session,
) -> None:
    _, mov = alignment_pair
    mov.is_locked = False
    db_session.commit()

    dialog = _prepare_dialog(qtbot, monkeypatch, project_manager, alignment_pair, viewer=None)

    dialog._on_align_clicked()

    affine = _DummyLandmarkDialog.last_kwargs["initial_affine_fullres"]
    assert np.allclose(affine, np.array([[1.0, 0.0, 42.0], [0.0, 1.0, 53.0]]))


def test_alignment_dialog_forwards_landmark_tps_signal(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, alignment_pair) -> None:
    dialog = _prepare_dialog(qtbot, monkeypatch, project_manager, alignment_pair, viewer=None)
    warp_field = object()
    ref, mov = alignment_pair
    _DummyLandmarkDialog.exec_emit_args = (mov.id, ref.id, warp_field)

    try:
        with qtbot.waitSignal(dialog.tps_applied, timeout=1000) as blocker:
            dialog._on_align_clicked()
    finally:
        _DummyLandmarkDialog.exec_emit_args = None

    assert blocker.args == [mov.id, ref.id, warp_field]


def test_alignment_dialog_uses_provided_initial_pair_selection(qtbot, monkeypatch: pytest.MonkeyPatch, project_manager, alignment_pair) -> None:
    ref, mov = alignment_pair
    dialog = _prepare_dialog(
        qtbot,
        monkeypatch,
        project_manager,
        alignment_pair,
        viewer=None,
        initial_ref_wsi_id=ref.id,
        initial_mov_wsi_id=mov.id,
    )

    assert dialog.ref_wsi_combo.currentData() == ref.id
    assert dialog.mov_wsi_combo.currentData() == mov.id


