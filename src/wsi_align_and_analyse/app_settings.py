from __future__ import annotations

from pathlib import Path
from typing import Any


APP_SETTINGS_ORGANIZATION = "WSIAlignAndAnalyse"
APP_SETTINGS_APPLICATION = "AppSettings"
FEATURE_CACHE_DIR_KEY = "cache/feature_cache_dir"


def default_feature_cache_dir() -> Path:
    return Path.home() / ".wsi_align_cache"


def resolve_feature_cache_dir(raw_value: Any) -> Path:
    if raw_value is None:
        return default_feature_cache_dir()
    value = str(raw_value).strip()
    if not value:
        return default_feature_cache_dir()
    return Path(value).expanduser()


def read_feature_cache_dir(settings: Any) -> Path:
    raw_value = settings.value(FEATURE_CACHE_DIR_KEY, str(default_feature_cache_dir()))
    return resolve_feature_cache_dir(raw_value)
