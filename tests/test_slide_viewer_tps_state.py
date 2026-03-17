from __future__ import annotations

from PyQt6.QtGui import QTransform

from wsi_align_and_analyse.logic.warp_field import TPSWarpField
from wsi_align_and_analyse.viewer.feature_item import ClassFeatureGroup
from wsi_align_and_analyse.viewer.slide_viewer import SlideViewer
from wsi_align_and_analyse.viewer.view_mode import ViewMode


class _OverlayStub:
    def __init__(self) -> None:
        self.tps_warp_field = "unset"
        self.deform_calls: list[tuple[bool, object]] = []
        self.deform_spacing_calls: list[int] = []
        self.shutdown_calls = 0
        self._mov_transform = QTransform.fromTranslate(12.0, -6.0)

    def set_tps_warp_field(self, warp_field) -> None:
        self.tps_warp_field = warp_field

    def set_deform_grid_deformed(self, deformed: bool, warp_field=None) -> None:
        self.deform_calls.append((deformed, warp_field))

    def set_deform_grid_spacing(self, spacing: int) -> None:
        self.deform_spacing_calls.append(spacing)

    def setVisible(self, value: bool) -> None:
        return None

    def shutdown(self) -> None:
        self.shutdown_calls += 1

    def get_mov_transform(self) -> QTransform:
        return QTransform(self._mov_transform)


class _SceneStub:
    def __init__(self) -> None:
        self.removed = []

    def removeItem(self, item) -> None:
        self.removed.append(item)


class _ViewerStub:
    _transform_signature = staticmethod(SlideViewer._transform_signature)
    _normalize_gamma = staticmethod(SlideViewer._normalize_gamma)
    _normalize_transfer_source_wsi_ids = staticmethod(SlideViewer._normalize_transfer_source_wsi_ids)
    _normalize_bool = staticmethod(SlideViewer._normalize_bool)
    _clear_pending_class_batches = SlideViewer._clear_pending_class_batches
    _clear_feature_selection = SlideViewer._clear_feature_selection
    _forget_class_feature_group = SlideViewer._forget_class_feature_group
    _forget_wsi_class_groups = SlideViewer._forget_wsi_class_groups
    _resolve_vqa_feature_wsi_id = SlideViewer._resolve_vqa_feature_wsi_id
    _restore_vqa_feature_groups_to_tiles = SlideViewer._restore_vqa_feature_groups_to_tiles
    _refresh_vqa_feature_overlay = SlideViewer._refresh_vqa_feature_overlay
    _update_vqa_feature_transform_from_overlay = SlideViewer._update_vqa_feature_transform_from_overlay
    _loaded_slide_ids_in_display_order = SlideViewer._loaded_slide_ids_in_display_order
    _ordered_vqa_slide_ids = SlideViewer._ordered_vqa_slide_ids
    bring_slide_to_front = SlideViewer.bring_slide_to_front
    clear_tps_warp_fields = SlideViewer.clear_tps_warp_fields
    _dispose_overlay_item = SlideViewer._dispose_overlay_item
    get_active_vqa_warp_field = SlideViewer.get_active_vqa_warp_field
    get_active_vqa_warp_pair = SlideViewer.get_active_vqa_warp_pair
    get_visible_vqa_pair = SlideViewer.get_visible_vqa_pair
    register_tps_warp_field = SlideViewer.register_tps_warp_field
    remove_tps_warp_field = SlideViewer.remove_tps_warp_field
    set_slide_lock_status = SlideViewer.set_slide_lock_status
    set_slides = SlideViewer.set_slides
    set_vqa_deform_grid_spacing = SlideViewer.set_vqa_deform_grid_spacing
    set_vqa_deform_grid_deformed = SlideViewer.set_vqa_deform_grid_deformed


class _TileStub:
    def __init__(self, z: float = 0.0) -> None:
        self._z = z
        self.visible_calls: list[bool] = []
        self.movable_calls: list[bool] = []

    def zValue(self) -> float:
        return self._z

    def setZValue(self, value: float) -> None:
        self._z = value

    def setVisible(self, value: bool) -> None:
        self.visible_calls.append(value)

    def setFlag(self, _flag, value: bool) -> None:
        self.movable_calls.append(value)

    def childItems(self):
        return []

    def set_gamma(self, _value: float) -> None:
        return None


class _LabelStub:
    def __init__(self) -> None:
        self.text = ""
        self.adjusted = 0
        self.shown = 0

    def setText(self, text: str) -> None:
        self.text = text

    def adjustSize(self) -> None:
        self.adjusted += 1

    def show(self) -> None:
        self.shown += 1


class _LiveOverlayViewerStub(_ViewerStub):
    def __init__(self) -> None:
        self._loading_paths = {}
        self._slide_locks = {}
        self._gamma = {}
        self._transfer_source_wsi_ids = {}
        self._has_transferred_features = {}
        self._pending_annotations = {}
        self._pending_detections = {}
        self._pending_features = {}
        self._metadata_storage = {}
        self._scene = _SceneStub()
        self._overlay_item = _OverlayStub()
        self._feature_group_owners = {}
        self._selected_feature_outline = None
        self._selected_feature_key = None
        self._live_overlay = lambda: self._overlay_item
        self._view_mode = ViewMode.OVERLAY
        self._slides = {1: _TileStub(), 2: _TileStub()}
        self._slide_order = [1, 2]
        self._arrange_calls: list[bool] = []
        self._update_metadata_tooltip = lambda: None
        self._arrange_slides = lambda preserve_view=False: self._arrange_calls.append(preserve_view)
        self.clear_slides = lambda: None
        self._start_feature_batch_loading = lambda wsi_id, tile: None
        self._start_async_feature_loading = lambda wsi_id: None
        self._show_loading_overlay = lambda: None


class _LoadedSlideLockSyncStub(_ViewerStub):
    def __init__(self) -> None:
        self._loading_paths = {}
        self._slide_locks = {1: False}
        self._gamma = {1: 1.0}
        self._transfer_source_wsi_ids = {}
        self._has_transferred_features = {}
        self._pending_annotations = {}
        self._pending_detections = {}
        self._pending_features = {}
        self._feature_queues = {}
        self._class_visibility_map = {}
        self._metadata_storage = {}
        self._slides = {1: _TileStub()}
        self._slide_order = [1]
        self._view_mode = ViewMode.NORMAL
        self._scene = _SceneStub()
        self._arrange_calls = 0
        self._arrange_slides = lambda preserve_view=False: setattr(self, "_arrange_calls", self._arrange_calls + 1)
        self._start_async_feature_loading = lambda wsi_id: None
        self._start_feature_batch_loading = lambda wsi_id, tile: None
        self._show_loading_overlay = lambda: None
        self.clear_slides = lambda: None
        self._update_metadata_tooltip = lambda: None


class _FeatureGroupStub:
    def __init__(self, parent) -> None:
        self._parent = parent
        self._transform = QTransform()

    def parentItem(self):
        return self._parent

    def setParentItem(self, parent) -> None:
        self._parent = parent

    def transform(self) -> QTransform:
        return QTransform(self._transform)

    def setTransform(self, transform: QTransform) -> None:
        self._transform = QTransform(transform)


def _make_translation_tps() -> TPSWarpField:
    src = [
        [100.0, 100.0],
        [300.0, 100.0],
        [100.0, 300.0],
        [300.0, 300.0],
    ]
    dst = [[x + 20.0, y - 10.0] for x, y in src]
    return TPSWarpField(src_pts=src, dst_pts=dst)


def test_remove_active_pair_resets_deformed_grid_state() -> None:
    viewer = _ViewerStub()
    overlay = _OverlayStub()
    viewer._slides = {1: object(), 2: object()}
    viewer._tps_warp_fields = {}
    viewer._vqa_deform_grid_deformed = False
    viewer._vqa_deform_warp_field = None
    viewer._live_overlay = lambda: overlay

    warp_field = _make_translation_tps()
    viewer.register_tps_warp_field(1, 2, warp_field)
    viewer.set_vqa_deform_grid_deformed(True, warp_field)

    viewer.remove_tps_warp_field(1, 2)

    assert viewer._vqa_deform_grid_deformed is False
    assert viewer._vqa_deform_warp_field is None
    assert overlay.tps_warp_field is None
    assert overlay.deform_calls[-1] == (False, None)


def test_clear_tps_warp_fields_resets_overlay_and_deformed_grid() -> None:
    viewer = _ViewerStub()
    overlay = _OverlayStub()
    viewer._slides = {}
    viewer._tps_warp_fields = {}
    warp_field = _make_translation_tps()
    viewer._tps_warp_fields[(1, 2)] = warp_field
    viewer._vqa_deform_grid_deformed = True
    viewer._vqa_deform_warp_field = warp_field
    viewer._live_overlay = lambda: overlay

    viewer.clear_tps_warp_fields()

    assert viewer._tps_warp_fields == {}
    assert viewer._vqa_deform_grid_deformed is False
    assert viewer._vqa_deform_warp_field is None
    assert overlay.tps_warp_field is None
    assert overlay.deform_calls[-1] == (False, None)


def test_dispose_overlay_item_shuts_down_overlay_before_scene_removal() -> None:
    viewer = _ViewerStub()
    overlay = _OverlayStub()
    scene = _SceneStub()
    viewer._overlay_item = overlay
    viewer._scene = scene
    viewer._live_overlay = lambda: overlay

    viewer._dispose_overlay_item()

    assert overlay.shutdown_calls == 1
    assert scene.removed == [overlay]
    assert viewer._overlay_item is None


def test_refresh_vqa_feature_overlay_attaches_selected_wsi_groups_only_for_overlay_modes() -> None:
    viewer = _ViewerStub()
    overlay = _OverlayStub()
    tile_ref = _TileStub()
    tile_mov = _TileStub()
    ref_group = _FeatureGroupStub(tile_ref)
    mov_group = _FeatureGroupStub(tile_mov)

    viewer._slides = {1: tile_ref, 2: tile_mov}
    viewer._active_slide_id = 2
    viewer._overlay_item = overlay
    viewer._live_overlay = lambda: overlay
    viewer._view_mode = ViewMode.OVERLAY
    viewer._vqa_feature_wsi_id = None
    viewer._vqa_feature_state_key = None
    viewer._class_feature_groups = {
        1: {"ref": ref_group},
        2: {"mov": mov_group},
    }

    viewer._refresh_vqa_feature_overlay(force=True)

    assert ref_group.parentItem() is tile_ref
    assert mov_group.parentItem() is overlay
    mov_transform = mov_group.transform()
    assert mov_transform.dx() == overlay.get_mov_transform().dx()
    assert mov_transform.dy() == overlay.get_mov_transform().dy()

    viewer._view_mode = ViewMode.CHECKERBOARD
    viewer._refresh_vqa_feature_overlay(force=True)

    assert mov_group.parentItem() is tile_mov
    assert mov_group.transform().isIdentity()


def test_set_vqa_deform_grid_spacing_updates_viewer_state_and_live_overlay() -> None:
    viewer = _ViewerStub()
    overlay = _OverlayStub()
    viewer._vqa_deform_grid_spacing = 256
    viewer._live_overlay = lambda: overlay

    viewer.set_vqa_deform_grid_spacing(160)

    assert viewer._vqa_deform_grid_spacing == 160
    assert overlay.deform_spacing_calls == [160]


def test_get_visible_vqa_pair_uses_active_selected_slide_as_moving() -> None:
    viewer = _ViewerStub()
    viewer._slides = {1: _TileStub(0.0), 2: _TileStub(1.0)}
    viewer._active_slide_id = None

    assert viewer.get_visible_vqa_pair() == (1, 2)


def test_bring_slide_to_front_reorders_vqa_pair_and_rebuilds_overlay() -> None:
    viewer = _ViewerStub()
    viewer._slides = {1: _TileStub(0.0), 2: _TileStub(0.0)}
    viewer._view_mode = object()
    viewer.active_slide_label = _LabelStub()
    rebuild_calls: list[None] = []
    viewer._update_label_position = lambda: None
    viewer._rebuild_overlay_item = lambda: rebuild_calls.append(None)

    viewer.bring_slide_to_front(2, "slide-2")

    assert viewer._active_slide_id == 2
    assert viewer.get_visible_vqa_pair() == (1, 2)
    assert viewer.active_slide_label.text == "slide-2"
    assert rebuild_calls == [None]


def test_set_slides_keeps_non_normal_view_mode_across_temporary_empty_refresh() -> None:
    viewer = _LiveOverlayViewerStub()

    viewer.set_slides([])

    assert viewer._view_mode == ViewMode.OVERLAY
    assert viewer._overlay_item is None
    assert viewer._arrange_calls == [True]
    assert viewer._scene.removed != []
    assert viewer._slides == {}


def test_set_slides_updates_lock_state_for_already_loaded_slide() -> None:
    viewer = _LoadedSlideLockSyncStub()
    tile = viewer._slides[1]

    viewer.set_slides([
        {
            "id": 1,
            "path": "mov.svs",
            "is_locked": True,
            "gamma": 1.0,
            "show_features": False,
        }
    ])

    assert viewer._slide_locks[1] is True
    assert tile.movable_calls[-1] is False

    viewer.set_slides([
        {
            "id": 1,
            "path": "mov.svs",
            "is_locked": False,
            "gamma": 1.0,
            "show_features": False,
        }
    ])

    assert viewer._slide_locks[1] is False
    assert tile.movable_calls[-1] is True


def test_ordered_vqa_pair_uses_requested_slide_order_for_loaded_tiles() -> None:
    viewer = _ViewerStub()
    viewer._slides = {10: _TileStub(), 20: _TileStub()}
    viewer._slide_order = [20, 10]
    viewer._active_slide_id = None

    assert viewer._loaded_slide_ids_in_display_order() == [20, 10]
    assert viewer._ordered_vqa_slide_ids() == (20, 10)


def test_flashlight_uses_active_row_as_top_layer_and_feature_owner() -> None:
    viewer = _ViewerStub()
    viewer._view_mode = ViewMode.FLASHLIGHT
    viewer._slides = {1: _TileStub(), 2: _TileStub()}
    viewer._transfer_source_wsi_ids = {2: {1}}

    viewer._active_slide_id = 1
    pair_a = viewer._ordered_vqa_slide_ids()
    assert pair_a == (2, 1)
    assert viewer._resolve_vqa_feature_wsi_id(pair_a) == 1

    viewer._active_slide_id = 2
    pair_b = viewer._ordered_vqa_slide_ids()
    assert pair_b == (1, 2)
    assert viewer._resolve_vqa_feature_wsi_id(pair_b) == 2


def test_flashlight_ignores_transferred_flag_for_layer_order_and_features() -> None:
    viewer = _ViewerStub()
    viewer._view_mode = ViewMode.FLASHLIGHT
    viewer._slides = {1: _TileStub(), 2: _TileStub()}
    viewer._transfer_source_wsi_ids = {1: set(), 2: set()}
    viewer._has_transferred_features = {1: False, 2: True}

    viewer._active_slide_id = 1
    pair_a = viewer._ordered_vqa_slide_ids()
    assert pair_a == (2, 1)
    assert viewer._resolve_vqa_feature_wsi_id(pair_a) == 1

    viewer._active_slide_id = 2
    pair_b = viewer._ordered_vqa_slide_ids()
    assert pair_b == (1, 2)
    assert viewer._resolve_vqa_feature_wsi_id(pair_b) == 2


def test_flashlight_pair_and_feature_choice_follow_active_row_without_hints() -> None:
    viewer = _ViewerStub()
    viewer._view_mode = ViewMode.FLASHLIGHT
    viewer._slides = {20: _TileStub(), 10: _TileStub()}
    viewer._transfer_source_wsi_ids = {20: set(), 10: set()}
    viewer._has_transferred_features = {20: False, 10: False}
    viewer._class_feature_groups = {20: {}, 10: {}}
    viewer.get_tps_warp_field = lambda _ref, _mov: None

    viewer._active_slide_id = 20
    pair_a = viewer._ordered_vqa_slide_ids()
    assert pair_a == (10, 20)
    assert viewer._resolve_vqa_feature_wsi_id(pair_a) == 20

    viewer._active_slide_id = 10
    pair_b = viewer._ordered_vqa_slide_ids()
    assert pair_b == (20, 10)
    assert viewer._resolve_vqa_feature_wsi_id(pair_b) == 10


def test_flashlight_defaults_to_first_loaded_pair_when_no_active_slide() -> None:
    viewer = _ViewerStub()
    viewer._view_mode = ViewMode.FLASHLIGHT
    viewer._slides = {1: _TileStub(), 2: _TileStub()}
    viewer._transfer_source_wsi_ids = {1: set(), 2: set()}
    viewer._has_transferred_features = {1: False, 2: False}
    viewer._class_feature_groups = {1: {"a": object(), "b": object()}, 2: {"c": object()}}
    viewer.get_tps_warp_field = lambda _ref, _mov: None

    pair = viewer._ordered_vqa_slide_ids()
    assert pair == (1, 2)
    assert viewer._resolve_vqa_feature_wsi_id(pair) == 2


def test_select_feature_creates_outline_without_brush_type_error() -> None:
    viewer = _ViewerStub()
    viewer._scene = _SceneStub()
    viewer._selected_feature_outline = None
    viewer._selected_feature_key = None

    group = ClassFeatureGroup(class_name="Tumor", color=(255, 0, 0))
    group.add_feature(
        coords=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
        feature_id=42,
    )
    group.finalize()

    SlideViewer._select_feature(viewer, 1, "Tumor", 42, group)

    assert viewer._selected_feature_key == (1, "Tumor", 42)
    assert viewer._selected_feature_outline is not None


