from __future__ import annotations

from pathlib import Path

import pytest

from wsi_align_and_analyse.db.models import Project, WsiFile
from wsi_align_and_analyse.gui.dialogs.wsi_relink_dialog import WsiRelinkDialog


def _make_project_with_missing_wsi(db_session, tmp_path: Path, name: str = "slide.svs") -> tuple[Project, WsiFile, Path]:
    project_root = tmp_path / "qupath"
    project_root.mkdir()
    project_file = project_root / "project.qpproj"
    project_file.write_text("{}", encoding="utf-8")

    project = Project(name="proj", status="active", qupath_project_link=str(project_file))
    db_session.add(project)
    db_session.flush()

    stored_path = tmp_path / name
    wsi = WsiFile(path=str(stored_path), project_id=project.id)
    db_session.add(wsi)
    db_session.commit()
    return project, wsi, project_root


def test_auto_match_finds_unique_match_in_project_root(qtbot, project_manager, db_session, tmp_path) -> None:
    _project, wsi, project_root = _make_project_with_missing_wsi(db_session, tmp_path)
    replacement = project_root / Path(wsi.path).name
    replacement.write_text("replacement", encoding="utf-8")

    dialog = WsiRelinkDialog(project_manager, [wsi])
    qtbot.addWidget(dialog)

    dialog._auto_match()

    assert dialog.selected_mapping() == {wsi.id: str(replacement.resolve())}
    assert dialog._table.item(0, 3).text() == "matched"


def test_auto_match_marks_multiple_matches_without_choosing(qtbot, project_manager, db_session, tmp_path) -> None:
    _project, wsi, project_root = _make_project_with_missing_wsi(db_session, tmp_path)
    first = project_root / "a" / Path(wsi.path).name
    second = project_root / "b" / Path(wsi.path).name
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_text("one", encoding="utf-8")
    second.write_text("two", encoding="utf-8")

    dialog = WsiRelinkDialog(project_manager, [wsi])
    qtbot.addWidget(dialog)

    dialog._auto_match()

    assert dialog.selected_mapping() == {}
    assert dialog._table.item(0, 3).text() == "multiple matches"


def test_manual_browse_updates_selected_mapping(
    qtbot,
    project_manager,
    db_session,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _project, wsi, _project_root = _make_project_with_missing_wsi(db_session, tmp_path)
    replacement = tmp_path / "manual.svs"
    replacement.write_text("manual", encoding="utf-8")

    dialog = WsiRelinkDialog(project_manager, [wsi])
    qtbot.addWidget(dialog)

    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dialogs.wsi_relink_dialog.QFileDialog.getOpenFileName",
        staticmethod(lambda *args, **kwargs: (str(replacement), "WSI files (*)")),
    )

    dialog._browse_for_row(0)

    assert dialog.selected_mapping() == {wsi.id: str(replacement.resolve())}
    assert dialog._table.item(0, 3).text() == "matched"
