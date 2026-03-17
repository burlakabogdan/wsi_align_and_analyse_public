from __future__ import annotations

from types import SimpleNamespace

import pytest

from wsi_align_and_analyse.gui.detail_panel import DetailPanel


@pytest.mark.gui
def test_transfer_layers_menu_action_triggers_detail_panel_handler(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    from wsi_align_and_analyse.db.database_manager import DatabaseManager
    from wsi_align_and_analyse.gui.dragdrop_window import MainWindow

    calls: list[str] = []
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panel.DetailPanel.on_transfer_clicked",
        lambda self: calls.append("clicked"),
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dragdrop_window.DatabaseManager",
        lambda _data_dir: DatabaseManager(tmp_path / "data"),
    )
    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.dragdrop_window.MainWindow._run_auto_migration_if_needed",
        lambda self: None,
    )

    win = MainWindow()
    qtbot.addWidget(win)

    win.transfer_layers_action.trigger()

    assert calls == ["clicked"]

    win.close()


@pytest.mark.gui
def test_transfer_layers_dialog_accept_reload_and_select_target(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    project_manager,
) -> None:
    class FakeLayerSelectionDialog:
        def __init__(self, pm, wsi_ids, parent=None) -> None:
            self.pm = pm
            self.wsi_ids = wsi_ids

        def exec(self) -> int:
            return 1

        def transfer_params(self):
            return (1, 2, [], False, False, "affine", False)

        def result(self) -> int:
            return 1

    panel = DetailPanel(project_manager)
    qtbot.addWidget(panel)

    monkeypatch.setattr(
        "wsi_align_and_analyse.gui.detail_panel.LayerSelectionDialog",
        FakeLayerSelectionDialog,
    )
    monkeypatch.setattr(
        project_manager,
        "get_wsi_files_by_project",
        lambda project_id: [SimpleNamespace(id=1), SimpleNamespace(id=2)],
    )

    load_calls: list[int] = []
    monkeypatch.setattr(panel, "load_project_details", lambda project_id: load_calls.append(project_id))

    selected_targets: list[int] = []
    monkeypatch.setattr(panel.wsi_list_panel, "set_current_wsi_id", lambda wsi_id: selected_targets.append(wsi_id) or True)

    panel.current_project_id = 11
    panel.on_transfer_clicked()

    assert load_calls == [11]
    assert selected_targets == [2]

    panel.close()
