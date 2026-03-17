from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QTableWidget, QTableWidgetItem, QHeaderView, QPushButton, QHBoxLayout,
    QLabel, QComboBox
)
from PyQt6.QtCore import Qt
from sqlalchemy.orm import Session
from ...db.models import ProcessingStatWSI, ProcessingStat, Project, WsiFile

class AlignmentStatsDialog(QDialog):
    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        self.setWindowTitle("Alignment Statistics")
        self.resize(800, 600)
        self.init_ui()
        self.load_data()

    def init_ui(self):
        layout = QVBoxLayout(self)

        # Filter Layout
        filter_layout = QHBoxLayout()
        filter_layout.addWidget(QLabel("Filter by Project:"))
        
        self.project_combo = QComboBox()
        self.project_combo.addItem("All Projects")
        # Populate projects
        projects = self.session.query(Project.name).distinct().all()
        for p in projects:
            self.project_combo.addItem(p[0])
            
        self.project_combo.currentIndexChanged.connect(self.load_data)
        filter_layout.addWidget(self.project_combo)
        filter_layout.addStretch()
        
        layout.addLayout(filter_layout)

        # Table
        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels([
            "Project", "Avg Dice", "WSI Pair", "Type", "Dice"
        ])
        
        # Adjust header resizing
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents) # Project
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents) # Avg Dice
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)          # WSI Pair
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents) # Type
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents) # Dice

        layout.addWidget(self.table)

        # Buttons
        btn_layout = QHBoxLayout()
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        btn_layout.addStretch()
        btn_layout.addWidget(btn_close)
        
        layout.addLayout(btn_layout)

    def load_data(self):
        """Fetch and display alignment statistics."""
        from sqlalchemy.orm import aliased
        
        RefWsi = aliased(WsiFile)
        AlignedWsi = aliased(WsiFile)

        query = (
            self.session.query(
                Project.name,
                ProcessingStat.avg_dice_coefficient,
                RefWsi.path,
                AlignedWsi.path,
                ProcessingStatWSI.alignment_type,
                ProcessingStatWSI.dice_coefficient
            )
            .join(ProcessingStat, ProcessingStatWSI.processing_stat_id == ProcessingStat.id)
            .join(Project, ProcessingStat.project_id == Project.id)
            .join(RefWsi, ProcessingStatWSI.ref_wsi_id == RefWsi.id)
            .join(AlignedWsi, ProcessingStatWSI.aligned_wsi_id == AlignedWsi.id)
        )
        
        # Apply filter
        selected_project = self.project_combo.currentText()
        if selected_project != "All Projects":
            query = query.filter(Project.name == selected_project)
            
        results = query.all()

        self.table.setRowCount(len(results))

        for row_idx, (proj_name, avg_dice, ref_path, aligned_path, align_type, dice) in enumerate(results):
            ref_name = ref_path.split('\\')[-1].split('/')[-1]
            aligned_name = aligned_path.split('\\')[-1].split('/')[-1]
            
            wsi_pair = f"{ref_name} - {aligned_name}"
            
            # Format numbers
            avg_dice_str = f"{avg_dice:.4f}" if avg_dice is not None else ""
            dice_str = f"{dice:.4f}" if dice is not None else ""

            self.table.setItem(row_idx, 0, QTableWidgetItem(str(proj_name)))
            self.table.setItem(row_idx, 1, QTableWidgetItem(avg_dice_str))
            self.table.setItem(row_idx, 2, QTableWidgetItem(wsi_pair))
            self.table.setItem(row_idx, 3, QTableWidgetItem(str(align_type)))
            self.table.setItem(row_idx, 4, QTableWidgetItem(dice_str))
