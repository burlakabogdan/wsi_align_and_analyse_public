from __future__ import annotations

import json
from pathlib import Path

from wsi_align_and_analyse.db.models import Project, WsiFile
from wsi_align_and_analyse.gui.detail_panel import DetailPanel


def _write_qupath_project(project_dir: Path, slide_paths: list[Path]) -> Path:
    project_path = project_dir / "project.qpproj"
    project_path.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "imageName": slide_path.name,
                        "imageUri": slide_path.as_uri(),
                    }
                    for slide_path in slide_paths
                ]
            }
        ),
        encoding="utf-8",
    )
    return project_path


def test_add_wsi_files_to_project_preserves_input_order(project_manager, db_session, tmp_path: Path) -> None:
    project = Project(name="ordered", status="active")
    db_session.add(project)
    db_session.flush()

    paths = []
    for name in ["b.svs", "a.svs", "c.svs"]:
        path = tmp_path / name
        path.write_text(name, encoding="utf-8")
        paths.append(str(path))

    added = project_manager.add_wsi_files_to_project(project.id, paths)
    ordered = project_manager.get_wsi_files_by_project(project.id)

    assert [Path(wsi.path).name for wsi in added] == ["b.svs", "a.svs", "c.svs"]
    assert [Path(wsi.path).name for wsi in ordered] == ["b.svs", "a.svs", "c.svs"]
    assert [wsi.sort_index for wsi in ordered] == [0, 1, 2]


def test_detail_panel_move_buttons_persist_project_wsi_order(
    qtbot,
    project_manager,
    db_session,
    tmp_path: Path,
    monkeypatch,
) -> None:
    project = Project(name="reorder", status="active")
    db_session.add(project)
    db_session.flush()

    wsis: list[WsiFile] = []
    for idx, name in enumerate(["one.svs", "two.svs", "three.svs"]):
        path = tmp_path / name
        path.write_text(name, encoding="utf-8")
        wsi = WsiFile(path=str(path), project_id=project.id, sort_index=idx)
        wsis.append(wsi)
    db_session.add_all(wsis)
    db_session.commit()

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)
    monkeypatch.setattr(panel, "_update_classes_list", lambda _wsi_id: None)
    monkeypatch.setattr(
        project_manager,
        "get_project_by_id",
        lambda project_id: project if project_id == project.id else None,
    )

    panel.load_project_details(project.id)
    panel.wsi_list_panel.set_current_wsi_id(wsis[1].id)

    panel.wsi_list_panel.move_up_button.click()

    ordered_after_up = project_manager.get_wsi_files_by_project(project.id)
    assert [Path(wsi.path).name for wsi in ordered_after_up] == ["two.svs", "one.svs", "three.svs"]
    assert panel.wsi_list_panel.get_current_wsi_id() == wsis[1].id

    panel.wsi_list_panel.move_down_button.click()

    ordered_after_down = project_manager.get_wsi_files_by_project(project.id)
    assert [Path(wsi.path).name for wsi in ordered_after_down] == ["one.svs", "two.svs", "three.svs"]
    assert panel.wsi_list_panel.get_current_wsi_id() == wsis[1].id


def test_qupath_import_preserves_image_order_in_sort_index(tmp_path: Path) -> None:
    from wsi_align_and_analyse.db.database_manager import DatabaseManager
    from wsi_align_and_analyse.logic.project_manager import ProjectManager

    slide_paths = []
    for name in ["slide_02.svs", "slide_01.svs", "slide_03.svs"]:
        slide_path = tmp_path / name
        slide_path.write_text("dummy slide", encoding="utf-8")
        slide_paths.append(slide_path)

    project_dir = tmp_path / "qupath"
    project_dir.mkdir()
    project_path = _write_qupath_project(project_dir, slide_paths)

    db_manager = DatabaseManager(tmp_path / "data")
    try:
        project_manager = ProjectManager(db_manager)
        project = project_manager.import_qupath_project(
            project_path,
            import_features=False,
        )

        assert project is not None
        ordered = project_manager.get_wsi_files_by_project(project.id)
        assert [Path(wsi.path).name for wsi in ordered] == [
            "slide_02.svs",
            "slide_01.svs",
            "slide_03.svs",
        ]
        assert [wsi.sort_index for wsi in ordered] == [0, 1, 2]
    finally:
        db_manager.close_all()
