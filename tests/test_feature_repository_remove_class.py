from __future__ import annotations

from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from unittest.mock import Mock

from wsi_align_and_analyse.db.alembic_utils import upgrade_database
from wsi_align_and_analyse.db.models import Feature, FeatureMeasurement, FeaturePoint, Project, WsiFile
from wsi_align_and_analyse.logic.feature_repository import FeatureRepository


def _make_session() -> Session:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    upgrade_database("sqlite://", connectable=engine)
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal()


def _seed_wsi(session: Session) -> int:
    project = Project(name="p", status="active", version=1, is_deleted=False)
    session.add(project)
    session.flush()
    wsi = WsiFile(path="a.svs", project_id=project.id)
    session.add(wsi)
    session.commit()
    return wsi.id


def _add_feature(
    session: Session,
    *,
    wsi_id: int,
    class_name=None,
    exported_class_name=None,
    is_transferred=False,
    with_measurement=True,
) -> int:
    feature = Feature(
        wsi_id=wsi_id,
        object_type="cell",
        class_name=class_name,
        exported_class_name=exported_class_name,
        classification_color=[1, 2, 3],
        geometry_json='{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,0]]]}',
        is_transferred=is_transferred,
    )
    session.add(feature)
    session.flush()
    session.add(
        FeaturePoint(
            feature_id=feature.id,
            seq=0,
            is_nucleus=False,
            x_orig=0.0,
            y_orig=0.0,
        )
    )
    if with_measurement:
        session.add(FeatureMeasurement(feature_id=feature.id, name="m", value=1.0))
    session.commit()
    return feature.id


def test_remove_features_by_regular_class_deletes_children() -> None:
    session = _make_session()
    wsi_id = _seed_wsi(session)
    keep_id = _add_feature(session, wsi_id=wsi_id, class_name="Keep")
    _add_feature(session, wsi_id=wsi_id, class_name="Tumor")

    repo = FeatureRepository(session)
    deleted = repo.remove_features_by_class(wsi_id, "Tumor")

    assert deleted == 1
    assert session.query(Feature).filter(Feature.id == keep_id).count() == 1
    assert session.query(Feature).filter(Feature.class_name == "Tumor").count() == 0
    assert session.query(FeaturePoint).join(Feature).filter(Feature.class_name == "Tumor").count() == 0
    assert session.query(FeatureMeasurement).join(Feature).filter(Feature.class_name == "Tumor").count() == 0


def test_remove_features_by_class_invalidates_cache() -> None:
    session = _make_session()
    wsi_id = _seed_wsi(session)
    _add_feature(session, wsi_id=wsi_id, class_name="Tumor")
    cache_manager = Mock()

    repo = FeatureRepository(session, feature_cache_manager=cache_manager)
    deleted = repo.remove_features_by_class(wsi_id, "Tumor")

    assert deleted == 1
    cache_manager.invalidate_wsi.assert_called_once_with(wsi_id)


def test_remove_features_by_exported_class_deletes_transferred_rows() -> None:
    session = _make_session()
    wsi_id = _seed_wsi(session)
    _add_feature(session, wsi_id=wsi_id, class_name="Base", exported_class_name="Transferred", is_transferred=True)

    repo = FeatureRepository(session)
    deleted = repo.remove_features_by_class(wsi_id, "Transferred")

    assert deleted == 1
    assert session.query(Feature).count() == 0


def test_update_class_for_wsi_invalidates_cache() -> None:
    session = _make_session()
    wsi_id = _seed_wsi(session)
    _add_feature(session, wsi_id=wsi_id, class_name="Tumor")
    cache_manager = Mock()

    repo = FeatureRepository(session, feature_cache_manager=cache_manager)
    updated = repo.update_class_for_wsi(wsi_id, "Tumor", "Positive", [128, 64, 32])

    assert updated == 1
    cache_manager.invalidate_wsi.assert_called_once_with(wsi_id)


def test_remove_unknown_class_matches_null_class_columns() -> None:
    session = _make_session()
    wsi_id = _seed_wsi(session)
    _add_feature(session, wsi_id=wsi_id, class_name=None, is_transferred=False)
    _add_feature(session, wsi_id=wsi_id, class_name="Keep")

    repo = FeatureRepository(session)
    deleted = repo.remove_features_by_class(wsi_id, "Unknown")

    assert deleted == 1
    remaining = session.query(Feature).all()
    assert len(remaining) == 1
    assert remaining[0].class_name == "Keep"


def test_feature_indexes_exist_in_model_metadata() -> None:
    session = _make_session()
    inspector = inspect(session.bind)
    feature_indexes = {index["name"] for index in inspector.get_indexes("features")}

    assert "ix_features_wsi_id_class_name" in feature_indexes
    assert "ix_features_wsi_id_exported_class_name" in feature_indexes


def test_temp_table_delete_path_removes_all_child_rows() -> None:
    session = _make_session()
    wsi_id = _seed_wsi(session)
    feature_id = _add_feature(session, wsi_id=wsi_id, class_name="TempClass")
    session.add(FeatureMeasurement(feature_id=feature_id, name="m2", value=2.0))
    session.commit()

    repo = FeatureRepository(session)
    feature_ids = repo._get_feature_ids_for_class(wsi_id, "TempClass")
    repo._populate_temp_feature_ids(feature_ids)
    try:
        assert repo._count_temp_child_rows("feature_points") == 1
        assert repo._count_temp_child_rows("feature_measurements") == 2
        repo._delete_feature_children_via_temp_table(
            "feature_points",
            pct_start=0,
            pct_end=0,
            label="points",
        )
        repo._delete_feature_children_via_temp_table(
            "feature_measurements",
            pct_start=0,
            pct_end=0,
            label="measurements",
        )
    finally:
        repo._drop_temp_feature_ids()

    assert session.query(FeaturePoint).filter_by(feature_id=feature_id).count() == 0
    assert session.query(FeatureMeasurement).filter_by(feature_id=feature_id).count() == 0
