from __future__ import annotations

from typing import List, Optional, Sequence, Tuple
import json
import logging

log = logging.getLogger(__name__)

from PyQt6.QtCore import Qt, QObject, QThread, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QMessageBox,
    QColorDialog,
    QGroupBox,
    QDialogButtonBox,
    QComboBox,
    QWidget,
    QLineEdit,
    QApplication,
    QCheckBox,
    QInputDialog,
)
# custom widgets
from ..progress_bar import ProgressBarWidget
from ...logic.progress import ProgressReporter  # corrected import

import logging
log = logging.getLogger(__name__)

class LayerSelectionDialog(QDialog):
    """Dialog asks user to choose donor / target WSIs and layers to transfer."""

    def __init__(
        self,
        project_manager,
        wsi_ids: Sequence[int],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Transfer Layers")
        self._pm = project_manager
        self._wsi_ids: list[int] = list(wsi_ids)
        self._transfer_active = False  # guard to avoid duplicate runs

        # Source WSI selector (was a QListWidget, now a QComboBox)
        self._source_combo = QComboBox()
        for wid in self._wsi_ids:
            name = self._pm.get_wsi_display_name(wid) or f"WSI {wid}"
            self._source_combo.addItem(name, wid)
        self._source_combo.currentIndexChanged.connect(self._on_donor_changed)

        self._ann_transfer_btn = QPushButton("Transfer All")
        self._ann_list_widget = self._make_list_widget([], "Annotation layers")
        self._ann_list_widget.setEnabled(False)  # disabled by default

        # pagination widgets
        self._ann_prev_btn = QPushButton("Prev")
        self._ann_next_btn = QPushButton("Next")
        self._ann_page_lbl = QLabel("Page 0 of 0")
        self._ann_prev_btn.clicked.connect(lambda: self._change_page("ann", -1))
        self._ann_next_btn.clicked.connect(lambda: self._change_page("ann", 1))
        self._ann_prev_btn.setEnabled(False)
        self._ann_next_btn.setEnabled(False)

        self._ann_transfer_btn.clicked.connect(lambda: self._toggle_transfer_all(self._ann_transfer_btn, self._ann_list_widget))

        # Detection panel
        self._det_transfer_btn = QPushButton("Transfer All")
        self._det_list_widget = self._make_list_widget([], "Detections layers")
        self._det_list_widget.setEnabled(False)  # disabled by default

        self._det_prev_btn = QPushButton("Prev")
        self._det_next_btn = QPushButton("Next")
        self._det_page_lbl = QLabel("Page 0 of 0")
        self._det_prev_btn.clicked.connect(lambda: self._change_page("det", -1))
        self._det_next_btn.clicked.connect(lambda: self._change_page("det", 1))
        self._det_prev_btn.setEnabled(False)
        self._det_next_btn.setEnabled(False)

        self._det_transfer_btn.clicked.connect(lambda: self._toggle_transfer_all(self._det_transfer_btn, self._det_list_widget))

        # target combo
        self._target_combo = QComboBox()
        for wid in self._wsi_ids:
            name = self._pm.get_wsi_display_name(wid) or f"WSI {wid}"
            self._target_combo.addItem(name, wid)
        self._target_combo.currentIndexChanged.connect(self._on_target_changed)

        # Transfer method combo
        self._method_combo = QComboBox()
        self._method_combo.addItem("Affine / current slide transform", False)
        self._method_combo.addItem("Pairwise TPS landmark warp", True)

        # Layout
        lists_box = QHBoxLayout()
        ann_box = QVBoxLayout()
        ann_box.addWidget(self._ann_transfer_btn)
        ann_box.addWidget(self._ann_list_widget)
        # Annotation export fields
        ann_meta_lo = QHBoxLayout()
        ann_meta_lo.addWidget(QLabel("Class name:"))
        self._ann_class_edit = QLineEdit()
        ann_meta_lo.addWidget(self._ann_class_edit)
        ann_meta_lo.addWidget(QLabel("Color:"))
        self._ann_color_btn = QPushButton("Pick…")
        self._ann_color_btn.clicked.connect(lambda: self._pick_color(self._ann_color_btn))
        ann_meta_lo.addWidget(self._ann_color_btn)
        ann_box.addLayout(ann_meta_lo)
        ann_nav = QHBoxLayout()
        ann_nav.addWidget(self._ann_prev_btn)
        ann_nav.addWidget(self._ann_page_lbl)
        ann_nav.addWidget(self._ann_next_btn)
        ann_box.addLayout(ann_nav)
        
        # Annotation class filter for overlap check
        ann_filter_label = QLabel("Filter annotations for overlap:")
        ann_box.addWidget(ann_filter_label)
        self._ann_class_filter_list = QListWidget()
        self._ann_class_filter_list.setMaximumHeight(80)
        self._ann_class_filter_list.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self._ann_class_filter_list.itemClicked.connect(self._on_item_clicked)
        ann_box.addWidget(self._ann_class_filter_list)
        ann_filter_hint = QLabel("(empty = all annotation classes)")
        ann_filter_hint.setStyleSheet("font-size: 9pt; color: gray;")
        ann_box.addWidget(ann_filter_hint)
        
        lists_box.addLayout(ann_box)

        det_box = QVBoxLayout()
        det_box.addWidget(self._det_transfer_btn)
        det_box.addWidget(self._det_list_widget)
        # Detection export fields
        det_meta_lo = QHBoxLayout()
        det_meta_lo.addWidget(QLabel("Class name:"))
        self._det_class_edit = QLineEdit()
        det_meta_lo.addWidget(self._det_class_edit)
        det_meta_lo.addWidget(QLabel("Color:"))
        self._det_color_btn = QPushButton("Pick…")
        self._det_color_btn.clicked.connect(lambda: self._pick_color(self._det_color_btn))
        det_meta_lo.addWidget(self._det_color_btn)
        det_box.addLayout(det_meta_lo)
        det_nav = QHBoxLayout()
        det_nav.addWidget(self._det_prev_btn)
        det_nav.addWidget(self._det_page_lbl)
        det_nav.addWidget(self._det_next_btn)
        det_box.addLayout(det_nav)
        
        # Skip overlapping cells checkbox
        self._skip_overlapping_cells_chk = QCheckBox("Skip cells overlapping with annotations")
        self._skip_overlapping_cells_chk.setChecked(False)
        det_box.addWidget(self._skip_overlapping_cells_chk)
        
        lists_box.addLayout(det_box)

        main_lo = QVBoxLayout(self)
        main_lo.addLayout(lists_box)
        # Extra spacing between layer lists and combos (reduced)
        main_lo.addSpacing(10)

        source_lo = QHBoxLayout()
        source_lo.setSpacing(5)
        source_lo.addWidget(QLabel("Source:"))
        source_lo.addWidget(self._source_combo)
        main_lo.addLayout(source_lo)

        target_lo = QHBoxLayout()
        target_lo.setSpacing(5)
        target_lo.addWidget(QLabel("Transfer to:"))
        target_lo.addWidget(self._target_combo)
        main_lo.addLayout(target_lo)

        method_lo = QHBoxLayout()
        method_lo.setSpacing(5)
        method_lo.addWidget(QLabel("Method:"))
        method_lo.addWidget(self._method_combo)
        method_lo.addStretch()
        main_lo.addLayout(method_lo)

        # Progress bar (hidden by default)
        self._progress_widget = ProgressBarWidget()
        self._progress_widget.hide()
        main_lo.addWidget(self._progress_widget)

        self._button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self._button_box.accepted.connect(self._on_ok_clicked)
        self._button_box.rejected.connect(self.reject)
        main_lo.addWidget(self._button_box)

        self.resize(700, 550)

        # Initialize annotation class filter based on initial target selection
        if self._target_combo.count() > 0:
            self._on_target_changed(self._target_combo.currentIndex())

        # Preselect first donor to populate lists
        self._ann_items = []
        self._det_items = []
        self._ann_page = 0
        self._det_page = 0
        if self._wsi_ids:
            self._source_combo.setCurrentIndex(0)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------
    def transfer_params(self) -> Tuple[int, int, List[int], List[int], bool]:
        """Return donor_id, target_id, annotation_ids, detection_ids, use_tps."""
        donor_id: int = self._source_combo.currentData()
        target_id: int = self._target_combo.currentData()
        ann_ids = self._checked_item_ids(self._ann_list_widget.findChild(QListWidget))  # type: ignore[arg-type]
        det_ids = self._checked_item_ids(self._det_list_widget.findChild(QListWidget))  # type: ignore[arg-type]
        use_tps: bool = bool(self._method_combo.currentData())
        return donor_id, target_id, ann_ids, det_ids, use_tps

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------
    def _pick_color(self, button: QPushButton):
        col = QColorDialog.getColor(parent=self)
        if col.isValid():
            rgb = [col.red(), col.green(), col.blue()]
            button.setProperty("_rgb", rgb)
            # change button style to preview
            button.setStyleSheet(f"background-color: rgb({rgb[0]}, {rgb[1]}, {rgb[2]});")

    def _on_ok_clicked(self) -> None:
        """Handle OK click: save export metadata then close dialog."""
        # Prevent launching duplicate transfers
        if self._transfer_active:
            QMessageBox.information(self, "Transfer running", "Please wait until the current transfer finishes or press Cancel to abort.")
            return

        donor_id, target_id, ann_ids, det_ids, use_tps = self.transfer_params()
        transfer_method = "tps" if use_tps else "affine"

        # Helper: convert text to [R,G,B] list
        def _parse_color(text: str) -> Optional[list[int]]:
            text = text.strip()
            if not text:
                return None
            try:
                val = json.loads(text)
                return val if isinstance(val, list) and len(val) == 3 else None
            except Exception:
                try:
                    parts = [int(p) for p in text.split(",") if p.strip()]
                    return parts if len(parts) == 3 else None
                except Exception:
                    return None

        # Annotation inputs
        ann_class = self._ann_class_edit.text().strip() or None
        ann_color_val = self._ann_color_btn.property("_rgb")
 
        # Detection inputs
        det_class = self._det_class_edit.text().strip() or None
        det_color_val = self._det_color_btn.property("_rgb")

        # print("[DEBUG] dialog params:", donor_id, target_id, ann_class, ann_color_val, det_class, det_color_val, ann_ids[:3], det_ids[:3])

        # Ask user about duplicate handling inside the dialog
        overwrite = (
            QMessageBox.question(
                self,
                "Duplicates",
                "Overwrite duplicates (annotations/detections with same geometry)?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            == QMessageBox.StandardButton.Yes
        )

        # Prepare progress reporting
        reporter = ProgressReporter()
        self._progress_widget.attach(reporter)
        self._progress_widget.show()
        QApplication.processEvents()

        # UI guards – disable OK/Cancel buttons while running
        ok_btn = self._button_box.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn:
            ok_btn.setEnabled(False)
        cancel_btn = self._button_box.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn:
            cancel_btn.setEnabled(False)
        self._transfer_active = True

        # Collect annotation class filter (selected items)
        selected_ann_classes = []
        for i in range(self._ann_class_filter_list.count()):
            item = self._ann_class_filter_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                cls_name = item.data(Qt.ItemDataRole.UserRole)
                selected_ann_classes.append(cls_name)
        
        # Get skip overlapping cells setting
        skip_overlapping = self._skip_overlapping_cells_chk.isChecked()

        # --- run transfer in background thread ---
        worker = _TransferWorker(
            self._pm,
            donor_id,
            target_id,
            ann_ids,
            det_ids,
            ann_export_class=ann_class,
            ann_export_color=ann_color_val,
            det_export_class=det_class,
            det_export_color=det_color_val,
            overwrite=overwrite,
            skip_overlapping_cells=skip_overlapping,
            annotation_class_filter=selected_ann_classes if selected_ann_classes else None,
            use_tps=use_tps,
            transfer_method=transfer_method,
            progress=reporter,
        )

        self._transfer_thread = QThread(self)
        self._transfer_worker = worker
        worker.moveToThread(self._transfer_thread)

        def _log_start():
            log.info(
                "[Transfer] thread started | donor=%d target=%d use_tps=%s "
                "ann=%d det=%d",
                donor_id, target_id, use_tps, len(ann_ids), len(det_ids),
            )

        def _on_finished(ok: bool):
            self._progress_widget.reset()
            self._progress_widget.hide()
            self._transfer_thread.quit()
            self._transfer_thread.wait()
            self._transfer_active = False
            if ok_btn:
                ok_btn.setEnabled(True)
            if cancel_btn:
                cancel_btn.setEnabled(True)
            if ok:
                QMessageBox.information(self, "Transfer", "Transfer completed successfully.")
            else:
                QMessageBox.warning(self, "Transfer", "Transfer failed. Check logs for details.")
            self.accept()

        def _on_error(msg: str):
            self._progress_widget.reset()
            self._progress_widget.hide()
            self._transfer_thread.quit()
            self._transfer_thread.wait()
            self._transfer_active = False
            if ok_btn:
                ok_btn.setEnabled(True)
            if cancel_btn:
                cancel_btn.setEnabled(True)
            QMessageBox.critical(self, "Transfer Error", msg)
            self.reject()

        self._transfer_thread.started.connect(_log_start)
        self._transfer_thread.started.connect(worker.run)
        worker.finished.connect(_on_finished, Qt.ConnectionType.QueuedConnection)
        worker.error.connect(_on_error, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(worker.deleteLater)
        self._transfer_thread.finished.connect(self._transfer_thread.deleteLater)

        self._transfer_thread.start()
        # Keep dialog open; Cancel button on progress widget deactivates reporter.
        return  # do not accept yet; dialog will close in callbacks

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _make_list_widget(self, items: List[Tuple[int, str]], title: str) -> QWidget:
        box = QGroupBox(title)
        v = QVBoxLayout(box)
        lw = QListWidget()
        lw.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        # Toggle checkmark on click for better UX
        lw.itemClicked.connect(self._on_item_clicked)
        for _id, name in items:
            it = QListWidgetItem(name)
            it.setData(Qt.ItemDataRole.UserRole, _id)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Unchecked)
            lw.addItem(it)
        v.addWidget(lw)
        return box

    @staticmethod
    def _checked_item_ids(widget: QListWidget) -> List[int]:  # type: ignore[type-var]
        out: List[int] = []
        for i in range(widget.count()):
            it = widget.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                out.append(it.data(Qt.ItemDataRole.UserRole))
        return out

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------
    def _on_donor_changed(self, row: int) -> None:
        """Refresh layer checklists when donor selection changes."""
        if row < 0:
            return
        donor_id = self._source_combo.itemData(row)
        self._ann_items, self._det_items = self._pm.get_split_layers_for_wsi(donor_id)

        target_id = self._target_combo.currentData()
        has_tps = (
            target_id is not None
            and self._pm.has_tps_warp_field_for_pair(donor_id, target_id)
        )
        tps_item = self._method_combo.model().item(1)  # index 1 = pairwise TPS
        if tps_item is not None:
            tps_item.setEnabled(has_tps)
            tps_item.setToolTip(
                ""
                if has_tps
                else "No TPS warp field saved for this donor/target pair"
            )
        if not has_tps and self._method_combo.currentIndex() == 1:
            self._method_combo.setCurrentIndex(0)

        # reset pagination
        self._ann_page = 0
        self._det_page = 0

        # update total label and clear lists
        self._update_pagination_controls("ann")
        self._update_pagination_controls("det")

        if self._ann_transfer_btn.text() == "Transfer Selected":
            self._load_page("ann")
        if self._det_transfer_btn.text() == "Transfer Selected":
            self._load_page("det")

    def _on_target_changed(self, row: int) -> None:
        """Populate annotation class filter when target WSI changes."""
        if row < 0:
            return
        target_id = self._target_combo.itemData(row)
        if not target_id:
            return
        
        # Get annotation classes for target WSI
        ann_classes = self._pm.get_annotation_classes_for_wsi(target_id)
        
        # Populate filter list
        self._ann_class_filter_list.clear()
        for cls_name in ann_classes:
            display_name = cls_name if cls_name else "(No class)"
            item = QListWidgetItem(display_name)
            item.setData(Qt.ItemDataRole.UserRole, cls_name)  # Store actual class name
            # Add checkbox
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self._ann_class_filter_list.addItem(item)

        donor_id = self._source_combo.currentData()
        if donor_id is not None and target_id is not None:
            has_tps = self._pm.has_tps_warp_field_for_pair(donor_id, target_id)
            tps_item = self._method_combo.model().item(1)
            if tps_item is not None:
                tps_item.setEnabled(has_tps)
                tps_item.setToolTip(
                    ""
                    if has_tps
                    else "No TPS warp field saved for this donor/target pair"
                )
            if not has_tps and self._method_combo.currentIndex() == 1:
                self._method_combo.setCurrentIndex(0)

    def _change_page(self, panel: str, delta: int) -> None:
        if panel == "ann":
            self._ann_page = max(0, self._ann_page + delta)
            self._load_page("ann")
        else:
            self._det_page = max(0, self._det_page + delta)
            self._load_page("det")

    def _update_pagination_controls(self, panel: str) -> None:
        page_size = 10
        if panel == "ann":
            total_pages = max(1, (len(self._ann_items) + page_size - 1) // page_size)
            self._ann_page_lbl.setText(f"Page {self._ann_page + 1} of {total_pages}")
            self._ann_prev_btn.setEnabled(self._ann_page > 0)
            self._ann_next_btn.setEnabled(self._ann_page < total_pages - 1)
        else:
            total_pages = max(1, (len(self._det_items) + page_size - 1) // page_size)
            self._det_page_lbl.setText(f"Page {self._det_page + 1} of {total_pages}")
            self._det_prev_btn.setEnabled(self._det_page > 0)
            self._det_next_btn.setEnabled(self._det_page < total_pages - 1)

    def _load_page(self, panel: str) -> None:
        page_size = 10
        if panel == "ann":
            data = self._ann_items
            page = self._ann_page
            lw: QListWidget = self._ann_list_widget.findChild(QListWidget)  # type: ignore[assignment]
        else:
            data = self._det_items
            page = self._det_page
            lw: QListWidget = self._det_list_widget.findChild(QListWidget)  # type: ignore[assignment]

        lw.clear()
        start = page * page_size
        end = start + page_size
        for _id, label in data[start:end]:
            it = QListWidgetItem(label)
            it.setData(Qt.ItemDataRole.UserRole, _id)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Unchecked)
            lw.addItem(it)

        self._update_pagination_controls(panel)

    def _toggle_transfer_all(self, button: QPushButton, group_box: QWidget) -> None:
        """Toggle between transferring all items vs selecting manually."""
        list_widget: QListWidget = group_box.findChild(QListWidget)  # type: ignore[assignment]

        if button.text() == "Transfer All":
            # Switch to manual selection mode
            button.setText("Transfer Selected")
            group_box.setEnabled(True)
            list_widget.setEnabled(True)

            # Load first page if not yet loaded
            panel = "ann" if group_box is self._ann_list_widget else "det"
            self._load_page(panel)
        else:
            # Back to transfer-all mode, disable list to avoid confusion
            button.setText("Transfer All")
            list_widget.clear()
            group_box.setEnabled(False)
            list_widget.setEnabled(False)

    # Click toggles checkmark
    def _on_item_clicked(self, item: QListWidgetItem) -> None:  # type: ignore[type-var]
        current = item.checkState()
        item.setCheckState(Qt.CheckState.Unchecked if current == Qt.CheckState.Checked else Qt.CheckState.Checked)

    def closeEvent(self, event):  # noqa: D401
        """Block closing while a transfer is running."""
        if getattr(self, "_transfer_active", False):
            QMessageBox.warning(self, "Transfer running", "Please cancel the transfer or wait until it finishes before closing.")
            event.ignore()
        else:
            super().closeEvent(event)


class _TransferWorker(QObject):
    """Run ProjectManager.transfer_layers in a worker thread."""

    finished = pyqtSignal(bool)
    error = pyqtSignal(str)

    def __init__(
        self,
        pm,
        donor_id: int,
        target_id: int,
        annotation_ids: list[int],
        detection_ids: list[int],
        *,
        ann_export_class: str | None,
        ann_export_color: list[int] | None,
        det_export_class: str | None,
        det_export_color: list[int] | None,
        overwrite: bool,
        skip_overlapping_cells: bool,
        annotation_class_filter: list[str] | None,
        use_tps: bool = False,
        transfer_method: str = "affine",
        progress: ProgressReporter,
    ) -> None:
        super().__init__()
        self._pm = pm
        self._donor = donor_id
        self._target = target_id
        self._ann_ids = annotation_ids
        self._det_ids = detection_ids
        self._ann_class = ann_export_class
        self._ann_color = ann_export_color
        self._det_class = det_export_class
        self._det_color = det_export_color
        self._overwrite = overwrite
        self._skip_overlapping_cells = skip_overlapping_cells
        self._annotation_class_filter = annotation_class_filter
        self._use_tps = use_tps
        self._transfer_method = transfer_method
        self._progress = progress

    def run(self) -> None:
        log.info(
            "[TransferWorker] run() | donor=%d target=%d use_tps=%s",
            self._donor, self._target, self._use_tps,
        )
        try:
            ok = self._pm.transfer_layers(
                [self._donor],
                self._target,
                annotation_ids=self._ann_ids or None,
                detection_ids=self._det_ids or None,
                ann_export_class=self._ann_class,
                ann_export_color=self._ann_color,
                det_export_class=self._det_class,
                det_export_color=self._det_color,
                overwrite_duplicates=self._overwrite,
                skip_overlapping_cells=self._skip_overlapping_cells,
                annotation_class_filter=self._annotation_class_filter,
                use_tps=self._use_tps,
                transfer_method=self._transfer_method,
                progress=self._progress,
            )
            self.finished.emit(ok)
        except Exception as exc:
            self.error.emit(str(exc))
