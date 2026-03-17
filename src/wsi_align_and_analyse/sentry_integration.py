"""Sentry error-tracking integration.

Call `init_sentry()` once at application startup (package `__init__`) to
conditionally configure Sentry based on environment variables.

Configuration via env-vars:
  SENTRY_DSN                 – project DSN (activates integration when set)
  SENTRY_TRACES_SAMPLE_RATE  – optional float 0..1 for performance traces.
"""

from __future__ import annotations

import logging
import os
import pathlib
from typing import Final

_logger: Final = logging.getLogger(__name__)

__all__ = ["init_sentry"]


def init_sentry() -> None:
    """Initialise Sentry SDK (no-op if not configured).

    * Only runs once per process.
    * Safely handles missing ``sentry_sdk`` dependency.
    * Activates when ``SENTRY_DSN`` environment variable is set.
    """

    if getattr(init_sentry, "_initialised", False):  # type: ignore[attr-defined]
        return

    # Load .env from project root (two levels up from this file)
    project_root = pathlib.Path(__file__).resolve().parents[2]
    env_path = project_root / ".env"
    if env_path.exists():
        try:
            from dotenv import load_dotenv  # type: ignore
            load_dotenv(dotenv_path=env_path, override=False)
            _logger.debug("Loaded .env from %s", env_path)
        except ModuleNotFoundError:
            _logger.debug("python-dotenv not installed; skipping .env load")

    try:
        import sentry_sdk  # type: ignore
        from sentry_sdk.integrations.logging import LoggingIntegration  # type: ignore
    except ModuleNotFoundError:
        _logger.debug("sentry-sdk not installed; skipping Sentry initialisation")
        return

    dsn = os.getenv("SENTRY_DSN")
    if not dsn:
        _logger.debug("SENTRY_DSN env var not set; skipping Sentry initialisation")
        return

    sentry_logging = LoggingIntegration(level=logging.INFO, event_level=logging.ERROR)
    traces_sample_rate = float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "0.0"))

    sentry_sdk.init(
        dsn=dsn,
        integrations=[sentry_logging],
        traces_sample_rate=traces_sample_rate,
    )

    _logger.info("Sentry SDK initialised: project DSN=%s", dsn)

    setattr(init_sentry, "_initialised", True)
