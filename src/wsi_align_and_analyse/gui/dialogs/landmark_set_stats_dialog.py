from __future__ import annotations

from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)
from sqlalchemy.orm import Session, aliased

from ...db.models import Project, WsiFile, WsiSelectedLandmarkSetMetric
from ...logic.wsi_metadata import resolve_slide_metadata


class LandmarkSetStatsDialog(QDialog):
    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        self._mpp_cache: dict[int, float | None] = {}
        self.setWindowTitle("Landmark Set Statistics")
        self.resize(1200, 640)
        self.init_ui()
        self.load_data()

    def init_ui(self) -> None:
        layout = QVBoxLayout(self)

        filter_layout = QHBoxLayout()
        filter_layout.addWidget(QLabel("Filter by Project:"))

        self.project_combo = QComboBox()
        self.project_combo.addItem("All Projects")
        projects = self.session.query(Project.name).distinct().all()
        for row in projects:
            self.project_combo.addItem(row[0])
        self.project_combo.currentIndexChanged.connect(self.load_data)
        filter_layout.addWidget(self.project_combo)
        filter_layout.addStretch()
        layout.addLayout(filter_layout)

        self.table = QTableWidget()
        self.table.setColumnCount(12)
        self.table.setHorizontalHeaderLabels(
            [
                "Project",
                "WSI Pair",
                "Set",
                "Points",
                "TRE (LOO)",
                "TRE p90",
                "Mean NCC",
                "Inliers",
                "Detector",
                "Thumb",
                "Stats Source",
                "Updated",
            ]
        )
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for index in range(2, 12):
            header.setSectionResizeMode(index, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table)

        btn_layout = QHBoxLayout()
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        btn_layout.addStretch()
        btn_layout.addWidget(btn_close)
        layout.addLayout(btn_layout)

    @staticmethod
    def _basename(path: str) -> str:
        return path.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]

    @staticmethod
    def _fmt_float(value: float | None, decimals: int = 2) -> str:
        if value is None:
            return "n/a"
        return f"{float(value):.{int(decimals)}f}"

    @staticmethod
    def _fmt_int(value: int | None) -> str:
        if value is None:
            return "n/a"
        return str(int(value))

    def _ref_mpp(self, ref_wsi_id: int, ref_path: str) -> float | None:
        if ref_wsi_id not in self._mpp_cache:
            meta, _source = resolve_slide_metadata(
                session=self.session,
                wsi_id=ref_wsi_id,
                wsi_path=ref_path,
            )
            mpp = None if meta is None else getattr(meta, "pixel_size_x", None)
            self._mpp_cache[ref_wsi_id] = float(mpp) if mpp and float(mpp) > 0 else None
        return self._mpp_cache[ref_wsi_id]

    def _fmt_tre(self, value_px: float | None, ref_wsi_id: int, ref_path: str) -> str:
        text_px = self._fmt_float(value_px, decimals=2)
        if value_px is None:
            return text_px
        mpp = self._ref_mpp(ref_wsi_id, ref_path)
        if mpp is None:
            return text_px
        return f"{text_px} px / {float(value_px) * mpp:.2f} µm"

    def load_data(self) -> None:
        RefWsi = aliased(WsiFile)
        MovWsi = aliased(WsiFile)

        query = (
            self.session.query(
                Project.name,
                RefWsi.id,
                RefWsi.path,
                MovWsi.path,
                WsiSelectedLandmarkSetMetric.set_name,
                WsiSelectedLandmarkSetMetric.points_count,
                WsiSelectedLandmarkSetMetric.tre_loo_mean,
                WsiSelectedLandmarkSetMetric.tre_loo_p90,
                WsiSelectedLandmarkSetMetric.mean_ncc,
                WsiSelectedLandmarkSetMetric.inliers,
                WsiSelectedLandmarkSetMetric.detector_name,
                WsiSelectedLandmarkSetMetric.thumb_size,
                WsiSelectedLandmarkSetMetric.stats_source,
                WsiSelectedLandmarkSetMetric.updated_at,
            )
            .join(MovWsi, WsiSelectedLandmarkSetMetric.moving_wsi_id == MovWsi.id)
            .join(RefWsi, WsiSelectedLandmarkSetMetric.ref_wsi_id == RefWsi.id)
            .join(Project, MovWsi.project_id == Project.id)
            .order_by(WsiSelectedLandmarkSetMetric.updated_at.desc())
        )

        selected_project = self.project_combo.currentText()
        if selected_project != "All Projects":
            query = query.filter(Project.name == selected_project)

        rows = query.all()
        self.table.setRowCount(len(rows))

        for row_index, row in enumerate(rows):
            (
                project_name,
                ref_wsi_id,
                ref_path,
                mov_path,
                set_name,
                points_count,
                tre_loo_mean,
                tre_loo_p90,
                mean_ncc,
                inliers,
                detector_name,
                thumb_size,
                stats_source,
                updated_at,
            ) = row

            pair_text = f"{self._basename(ref_path)} - {self._basename(mov_path)}"
            values = [
                str(project_name),
                pair_text,
                str(set_name or "n/a"),
                self._fmt_int(points_count),
                self._fmt_tre(tre_loo_mean, ref_wsi_id, ref_path),
                self._fmt_tre(tre_loo_p90, ref_wsi_id, ref_path),
                self._fmt_float(mean_ncc, decimals=3),
                self._fmt_int(inliers),
                str(detector_name),
                self._fmt_int(thumb_size),
                str(stats_source),
                "" if updated_at is None else str(updated_at),
            ]
            for col_index, text in enumerate(values):
                self.table.setItem(row_index, col_index, QTableWidgetItem(text))
