import logging
import logging.config
import pathlib
import os
import sys
# from PyQt6.QtCore import QSettings # Moved inside configure_logging to avoid early import

# Fix Windows console encoding for UTF-8 output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, OSError):
        pass  # Python < 3.7 or non-standard stream

LOG_DIR = pathlib.Path(__file__).resolve().parents[2] / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "wsi_align_and_analyse.log"

# Default rotation settings
MAX_BYTES = 5 * 1024 * 1024  # 5 MB
BACKUP_COUNT = 5


class LibTiffWarningFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        # Відкидаємо саме цей варнінг від libtiff
        if "TIFFReadDirectory: Warning, Unknown field with tag 33560" in msg:
            return False
        return True


class SafeConsoleStreamHandler(logging.StreamHandler):
    """Console handler that tolerates missing/invalid GUI stdio streams."""

    def handleError(self, record: logging.LogRecord) -> None:
        exc_type, exc, _ = sys.exc_info()
        if isinstance(exc, OSError):
            try:
                self.flush()
            except Exception:
                pass
            self.acquire()
            try:
                self.stream = open(os.devnull, "w", encoding="utf-8")
            finally:
                self.release()
            return
        super().handleError(record)


def get_logging_config(log_level: str):
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "std": {
                "format": "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
        },
        "filters": {
            "libtiff_filter": {
                "()": LibTiffWarningFilter,
            },
        },
        "handlers": {
            "console": {
                "()": SafeConsoleStreamHandler,
                "formatter": "std",
                "filters": ["libtiff_filter"],
                "stream": "ext://sys.stdout",
            },
            "file": {
                "class": "logging.handlers.RotatingFileHandler",
                "filename": str(LOG_FILE),
                "maxBytes": MAX_BYTES,
                "backupCount": BACKUP_COUNT,
                "encoding": "utf-8",
                "formatter": "std",
                "filters": ["libtiff_filter"],
            },
        },
        "root": {"level": log_level, "handlers": ["console", "file"]},
    }


def configure_logging():
    """Read settings and apply logging configuration."""
    # Lazy import to avoid DLL conflicts with slideio if imported too early
    from PyQt6.QtCore import QSettings

    settings = QSettings("WSIAlignAndAnalyse", "AppSettings")
    # Default to DEBUG if not set, to match previous behavior
    log_level = settings.value("log_level", "DEBUG")

    config = get_logging_config(log_level)
    logging.config.dictConfig(config | {"force": True})
