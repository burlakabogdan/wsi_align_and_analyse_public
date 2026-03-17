from __future__ import annotations

from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from wsi_align_and_analyse.logging_config import configure_logging
from wsi_align_and_analyse.logic.config_loader import clear_config_cache, get_config
from wsi_align_and_analyse.app_settings import (
    APP_SETTINGS_APPLICATION,
    APP_SETTINGS_ORGANIZATION,
    FEATURE_CACHE_DIR_KEY,
    default_feature_cache_dir,
    resolve_feature_cache_dir,
)


class AppSettingsDialog(QDialog):
    _SETTINGS_ORGANIZATION = APP_SETTINGS_ORGANIZATION
    _SETTINGS_APPLICATION = APP_SETTINGS_APPLICATION

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("App Settings")
        self.resize(640, 760)

        self.settings = self._create_settings(
            self._SETTINGS_ORGANIZATION,
            self._SETTINGS_APPLICATION,
        )
        self._legacy_settings = self._create_settings(
            self._SETTINGS_APPLICATION,
            self._SETTINGS_ORGANIZATION,
        )
        self._cfg = get_config()

        layout = QVBoxLayout(self)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_general_tab(), "General")
        self.tabs.addTab(self._build_performance_tab(), "Performance")
        self.tabs.addTab(self._build_updates_tab(), "Updates")
        self.tabs.addTab(self._build_alignment_tab(), "Alignment")
        self.tabs.addTab(self._build_landmark_tab(), "Landmarks")
        layout.addWidget(self.tabs)

        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        layout.addWidget(self.button_box)

        self.browse_btn.clicked.connect(self._browse_path)
        self.cache_browse_btn.clicked.connect(self._browse_cache_dir)
        self.button_box.accepted.connect(self._save_settings)
        self.button_box.rejected.connect(self.reject)

    @classmethod
    def _create_settings(cls, organization: str, application: str) -> QSettings:
        settings = QSettings(organization, application)
        settings.setFallbacksEnabled(False)
        return settings

    def _read_setting(self, key: str, default, *, value_type=None):
        for store in (self.settings, self._legacy_settings):
            if not store.contains(key):
                continue
            if value_type is None:
                value = store.value(key, default)
            else:
                value = store.value(key, default, type=value_type)
            if value is not None:
                return value
        return default

    @staticmethod
    def _set_tooltip(widget: QWidget, tooltip: str) -> None:
        widget.setToolTip(tooltip)

    def _add_form_row(self, form: QFormLayout, label_text: str, field: QWidget, tooltip: str) -> None:
        label = QLabel(label_text)
        label.setToolTip(tooltip)
        self._set_tooltip(field, tooltip)
        form.addRow(label, field)

    def _build_general_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        general_group = QGroupBox("General Settings")
        form = QFormLayout()

        backup_tooltip = "Folder used for full database backup and restore files."
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self._set_tooltip(self.path_edit, backup_tooltip)
        self.browse_btn = QPushButton("Browse...")
        self._set_tooltip(self.browse_btn, "Choose where database backup bundles are saved.")
        path_row = QWidget()
        path_layout = QHBoxLayout(path_row)
        path_layout.setContentsMargins(0, 0, 0, 0)
        path_layout.addWidget(self.path_edit)
        path_layout.addWidget(self.browse_btn)
        self.path_edit.setText(self._read_setting("db_backup_path", "", value_type=str))
        self._add_form_row(form, "DB Backup Path:", path_row, backup_tooltip)

        self.log_combo = QComboBox()
        self.log_combo.addItems(["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
        self.log_combo.setCurrentText(self._read_setting("log_level", "DEBUG", value_type=str))
        self._add_form_row(
            form,
            "Log Level:",
            self.log_combo,
            "Verbosity of application logs written to console and file.",
        )

        cache_tooltip = "Directory for cached WSI feature data. Restart required after change."
        default_cache_dir = str(default_feature_cache_dir())
        self.cache_dir_edit = QLineEdit()
        self.cache_dir_edit.setReadOnly(True)
        self._set_tooltip(self.cache_dir_edit, cache_tooltip)
        self.cache_browse_btn = QPushButton("Browse...")
        self._set_tooltip(
            self.cache_browse_btn,
            "Choose where extracted feature caches are stored on disk.",
        )
        cache_row = QWidget()
        cache_layout = QHBoxLayout(cache_row)
        cache_layout.setContentsMargins(0, 0, 0, 0)
        cache_layout.addWidget(self.cache_dir_edit)
        cache_layout.addWidget(self.cache_browse_btn)
        self.cache_dir_edit.setText(str(resolve_feature_cache_dir(
            self._read_setting(FEATURE_CACHE_DIR_KEY, default_cache_dir, value_type=str)
        )))
        self._add_form_row(form, "Feature Cache Directory:", cache_row, cache_tooltip)

        general_group.setLayout(form)
        layout.addWidget(general_group)
        layout.addStretch(1)
        return tab

    def _build_performance_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        perf_group = QGroupBox("Viewer Performance")
        form = QFormLayout()

        self.cache_size_spin = self._make_int_spin(
            512,
            16384,
            256,
            int(self._read_setting("performance/tile_cache_size", 2048, value_type=int)),
        )
        self.cache_size_spin.setSuffix(" tiles")
        self._add_form_row(
            form,
            "Tile Cache Size:",
            self.cache_size_spin,
            "How many rendered tiles stay in RAM for fast panning.",
        )

        self.memory_limit_spin = self._make_int_spin(
            256,
            16384,
            256,
            int(self._read_setting("performance/memory_limit_mb", 1024, value_type=int)),
        )
        self.memory_limit_spin.setSuffix(" MB")
        self._add_form_row(
            form,
            "Memory Limit:",
            self.memory_limit_spin,
            "Maximum RAM budget for the tile cache.",
        )

        self.level_delay_spin = self._make_int_spin(
            0,
            500,
            10,
            int(self._read_setting("performance/level_change_delay_ms", 50, value_type=int)),
        )
        self.level_delay_spin.setSuffix(" ms")
        self._add_form_row(
            form,
            "Level Change Delay:",
            self.level_delay_spin,
            "Delay before switching pyramid level while zooming to reduce redraw churn.",
        )

        perf_group.setLayout(form)
        layout.addWidget(perf_group)
        layout.addStretch(1)
        return tab

    def _build_updates_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        update_group = QGroupBox("Update Settings")
        form = QFormLayout()

        self.token_edit = QLineEdit()
        self.token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.token_edit.setPlaceholderText("Paste your GitHub Personal Access Token here")
        self.token_edit.setText(self._read_setting("github_token", "", value_type=str))
        self._add_form_row(
            form,
            "GitHub Token:",
            self.token_edit,
            "Personal access token used for GitHub API requests and releases.",
        )

        self.dev_mode_check = QCheckBox("Enable Development Mode")
        self.dev_mode_check.setChecked(self._read_setting("dev_mode", False, value_type=bool))
        self._set_tooltip(
            self.dev_mode_check,
            "Use the development update channel and show dev build version info.",
        )
        form.addRow(self.dev_mode_check)

        update_group.setLayout(form)
        layout.addWidget(update_group)
        layout.addStretch(1)
        return tab

    @staticmethod
    def _make_int_spin(minimum: int, maximum: int, step: int, value: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setValue(value)
        return spin

    @staticmethod
    def _make_float_spin(
        minimum: float,
        maximum: float,
        step: float,
        value: float,
        *,
        decimals: int = 3,
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.setValue(value)
        return spin

    def _build_alignment_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        cfg = self._cfg
        group = QGroupBox("Alignment Settings")
        form = QFormLayout()

        self.thumb_max_side_spin = self._make_int_spin(256, 20000, 128, cfg.thumbnail.max_side_thumb)
        self.thumb_hi_res_spin = self._make_int_spin(512, 20000, 256, cfg.thumbnail.hi_res_thumb)
        self.thumb_retry_spin = self._make_int_spin(512, 30000, 256, cfg.thumbnail.max_side_retry)
        self._add_form_row(
            form,
            "Thumbnail Max Side:",
            self.thumb_max_side_spin,
            "Default size for quick alignment thumbnails.",
        )
        self._add_form_row(
            form,
            "High-Res Thumbnail:",
            self.thumb_hi_res_spin,
            "Larger thumbnail used for fine alignment.",
        )
        self._add_form_row(
            form,
            "Retry Thumbnail:",
            self.thumb_retry_spin,
            "Fallback thumbnail size used when alignment retries.",
        )

        self.alignment_detector_combo = QComboBox()
        self.alignment_detector_combo.addItems(["AUTO", "AKAZE", "SIFT", "ORB"])
        self.alignment_detector_combo.setCurrentText(cfg.alignment.fine.detector)
        self._add_form_row(
            form,
            "Fine Detector:",
            self.alignment_detector_combo,
            "Feature detector used in fine registration.",
        )

        self.alignment_knn_ratio_spin = self._make_float_spin(
            0.1,
            0.99,
            0.01,
            cfg.alignment.fine.knn_ratio,
            decimals=2,
        )
        self._add_form_row(
            form,
            "KNN Ratio:",
            self.alignment_knn_ratio_spin,
            "Lowe ratio threshold for feature match filtering.",
        )

        self.inlier_ok_spin = self._make_float_spin(
            0.0,
            1.0,
            0.01,
            cfg.quality.inlier_ratio_ok,
            decimals=2,
        )
        self.inlier_warn_spin = self._make_float_spin(
            0.0,
            1.0,
            0.01,
            cfg.quality.inlier_ratio_warn_low,
            decimals=2,
        )
        self.ncc_ok_spin = self._make_float_spin(0.0, 1.0, 0.01, cfg.quality.ncc_ok, decimals=2)
        self.ncc_warn_spin = self._make_float_spin(
            0.0,
            1.0,
            0.01,
            cfg.quality.ncc_warn_low,
            decimals=2,
        )
        self._add_form_row(
            form,
            "Inlier Ratio OK:",
            self.inlier_ok_spin,
            "Quality threshold considered a good geometric fit.",
        )
        self._add_form_row(
            form,
            "Inlier Ratio Warn Low:",
            self.inlier_warn_spin,
            "Lower warning threshold for geometric fit quality.",
        )
        self._add_form_row(
            form,
            "NCC OK:",
            self.ncc_ok_spin,
            "Normalized cross-correlation threshold considered acceptable.",
        )
        self._add_form_row(
            form,
            "NCC Warn Low:",
            self.ncc_warn_spin,
            "Lower warning threshold for image similarity.",
        )

        group.setLayout(form)
        layout.addWidget(group)
        layout.addStretch(1)
        return tab

    def _build_landmark_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        cfg = self._cfg.landmarks
        suggest = cfg.suggest_points
        group = QGroupBox("Landmark / Suggest Points")
        form = QFormLayout()

        self.landmark_dialog_thumb_spin = self._make_int_spin(512, 30000, 256, cfg.dialog.thumb_size)
        self._add_form_row(
            form,
            "Dialog Thumbnail:",
            self.landmark_dialog_thumb_spin,
            "Thumbnail size used when the landmark dialog opens slides.",
        )

        self.suggest_detector_combo = QComboBox()
        self.suggest_detector_combo.addItems(["AUTO", "SIFT", "ORB"])
        self.suggest_detector_combo.setCurrentText(suggest.detector)
        self._add_form_row(
            form,
            "Suggest Detector:",
            self.suggest_detector_combo,
            "Feature detector used to propose landmark pairs.",
        )

        self.suggest_thumb_spin = self._make_int_spin(512, 30000, 256, suggest.thumb_size)
        self.suggest_retry_thumb_spin = self._make_int_spin(512, 40000, 256, suggest.retry_thumb_size)
        self.suggest_max_features_spin = self._make_int_spin(100, 50000, 100, suggest.max_features)
        self.suggest_target_count_spin = self._make_int_spin(1, 200, 1, suggest.target_count)
        self.suggest_spacing_spin = self._make_int_spin(1, 5000, 16, suggest.min_spacing_px)
        self.suggest_min_inliers_spin = self._make_int_spin(1, 500, 1, suggest.min_inliers)
        self.suggest_ransac_thresh_spin = self._make_float_spin(
            0.1,
            50.0,
            0.1,
            suggest.ransac_thresh,
            decimals=2,
        )
        self.suggest_ransac_iters_spin = self._make_int_spin(10, 50000, 100, suggest.ransac_iters)
        self.suggest_ncc_min_score_spin = self._make_float_spin(
            0.0,
            1.0,
            0.01,
            suggest.ncc_min_score,
            decimals=2,
        )

        self._add_form_row(
            form,
            "Primary Thumb Size:",
            self.suggest_thumb_spin,
            "Main thumbnail size for auto-suggested landmark detection.",
        )
        self._add_form_row(
            form,
            "Retry Thumb Size:",
            self.suggest_retry_thumb_spin,
            "Fallback thumbnail size if landmark suggestion needs another pass.",
        )
        self._add_form_row(
            form,
            "Max Features:",
            self.suggest_max_features_spin,
            "Upper limit of detected features used for matching.",
        )
        self._add_form_row(
            form,
            "Target Count:",
            self.suggest_target_count_spin,
            "How many landmark pairs the auto-suggest tries to return.",
        )
        self._add_form_row(
            form,
            "Min Spacing (px):",
            self.suggest_spacing_spin,
            "Minimum pixel distance kept between suggested landmarks.",
        )
        self._add_form_row(
            form,
            "Min Inliers:",
            self.suggest_min_inliers_spin,
            "Minimum inlier matches required to accept a suggestion.",
        )
        self._add_form_row(
            form,
            "RANSAC Threshold:",
            self.suggest_ransac_thresh_spin,
            "Geometric error threshold for RANSAC filtering.",
        )
        self._add_form_row(
            form,
            "RANSAC Iterations:",
            self.suggest_ransac_iters_spin,
            "Maximum RANSAC iterations during landmark suggestion.",
        )
        self._add_form_row(
            form,
            "NCC Min Score:",
            self.suggest_ncc_min_score_spin,
            "Minimum image similarity score for suggested landmarks.",
        )

        group.setLayout(form)
        layout.addWidget(group)
        layout.addStretch(1)
        return tab

    def _browse_path(self):
        directory = QFileDialog.getExistingDirectory(
            self,
            "Select Backup Directory",
            self.path_edit.text(),
        )
        if directory:
            self.path_edit.setText(directory)

    def _browse_cache_dir(self):
        directory = QFileDialog.getExistingDirectory(
            self,
            "Select Feature Cache Directory",
            self.cache_dir_edit.text(),
        )
        if directory:
            self.cache_dir_edit.setText(str(resolve_feature_cache_dir(directory)))

    def _save_alignment_runtime_settings(self) -> None:
        self.settings.setValue("thumbnail/max_side_thumb", self.thumb_max_side_spin.value())
        self.settings.setValue("thumbnail/hi_res_thumb", self.thumb_hi_res_spin.value())
        self.settings.setValue("thumbnail/max_side_retry", self.thumb_retry_spin.value())
        self.settings.setValue("alignment/fine/detector", self.alignment_detector_combo.currentText())
        self.settings.setValue("alignment/fine/knn_ratio", self.alignment_knn_ratio_spin.value())
        self.settings.setValue("quality/inlier_ratio_ok", self.inlier_ok_spin.value())
        self.settings.setValue("quality/inlier_ratio_warn_low", self.inlier_warn_spin.value())
        self.settings.setValue("quality/ncc_ok", self.ncc_ok_spin.value())
        self.settings.setValue("quality/ncc_warn_low", self.ncc_warn_spin.value())

        self.settings.setValue("landmarks/dialog/thumb_size", self.landmark_dialog_thumb_spin.value())
        self.settings.setValue(
            "landmarks/suggest_points/detector",
            self.suggest_detector_combo.currentText(),
        )
        self.settings.setValue("landmarks/suggest_points/thumb_size", self.suggest_thumb_spin.value())
        self.settings.setValue(
            "landmarks/suggest_points/retry_thumb_size",
            self.suggest_retry_thumb_spin.value(),
        )
        self.settings.setValue(
            "landmarks/suggest_points/max_features",
            self.suggest_max_features_spin.value(),
        )
        self.settings.setValue(
            "landmarks/suggest_points/target_count",
            self.suggest_target_count_spin.value(),
        )
        self.settings.setValue(
            "landmarks/suggest_points/min_spacing_px",
            self.suggest_spacing_spin.value(),
        )
        self.settings.setValue(
            "landmarks/suggest_points/min_inliers",
            self.suggest_min_inliers_spin.value(),
        )
        self.settings.setValue(
            "landmarks/suggest_points/ransac_thresh",
            self.suggest_ransac_thresh_spin.value(),
        )
        self.settings.setValue(
            "landmarks/suggest_points/ransac_iters",
            self.suggest_ransac_iters_spin.value(),
        )
        self.settings.setValue(
            "landmarks/suggest_points/ncc_min_score",
            self.suggest_ncc_min_score_spin.value(),
        )

    def _save_settings(self):
        default_cache_dir = str(default_feature_cache_dir())
        old_cache_dir = str(resolve_feature_cache_dir(self._read_setting(
            FEATURE_CACHE_DIR_KEY,
            default_cache_dir,
            value_type=str,
        )))
        new_cache_dir = str(resolve_feature_cache_dir(self.cache_dir_edit.text()))
        cache_dir_changed = old_cache_dir != new_cache_dir

        self.settings.setValue("db_backup_path", self.path_edit.text())
        self.settings.setValue("log_level", self.log_combo.currentText())
        self.settings.setValue(FEATURE_CACHE_DIR_KEY, new_cache_dir)

        self.settings.setValue("performance/tile_cache_size", self.cache_size_spin.value())
        self.settings.setValue("performance/memory_limit_mb", self.memory_limit_spin.value())
        self.settings.setValue("performance/level_change_delay_ms", self.level_delay_spin.value())

        self.settings.setValue("github_token", self.token_edit.text())
        self.settings.setValue("dev_mode", self.dev_mode_check.isChecked())
        self._save_alignment_runtime_settings()
        self.settings.sync()

        clear_config_cache()
        configure_logging()

        if cache_dir_changed:
            QMessageBox.information(
                self,
                "Restart Required",
                "Feature cache directory has been changed.\n\n"
                f"New cache location: {new_cache_dir}\n\n"
                "Please restart the application for changes to take effect.",
                QMessageBox.StandardButton.Ok,
            )

        QMessageBox.information(
            self,
            "Settings Saved",
            "Alignment and landmark runtime settings were saved to App Settings.\n\n"
            "New alignment and landmark dialogs will use the updated values without a full restart.",
            QMessageBox.StandardButton.Ok,
        )

        self.accept()
