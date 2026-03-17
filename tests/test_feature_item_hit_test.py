from __future__ import annotations

from PyQt6.QtCore import QPointF

from wsi_align_and_analyse.viewer.feature_item import ClassFeatureGroup


def test_class_feature_group_hit_test_inside_and_outside() -> None:
    group = ClassFeatureGroup(class_name="Tumor", color=(255, 0, 0))
    group.add_feature(
        coords=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
        feature_id=101,
    )
    group.finalize()

    assert group.find_feature_at_scene_pos(QPointF(5.0, 5.0)) == 101
    assert group.find_feature_at_scene_pos(QPointF(25.0, 25.0)) is None


def test_class_feature_group_hit_test_with_tolerance_for_small_shapes() -> None:
    group = ClassFeatureGroup(class_name="Cell", color=(0, 255, 0))
    group.add_feature(
        coords=[(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)],
        feature_id=202,
    )
    group.finalize()

    assert group.find_feature_at_scene_pos(QPointF(4.0, 1.0)) is None
    assert group.find_feature_at_scene_pos(QPointF(4.0, 1.0), tolerance=2.5) == 202
