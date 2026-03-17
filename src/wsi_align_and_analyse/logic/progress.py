from __future__ import annotations

"""Universal progress reporting utility, independent of any GUI framework.

This class lives in the *logic* layer so that any long-running business-logic
operation can report its progress without importing Qt or other UI toolkits.
GUI code can *subscribe* to the reporter to receive updates and reflect them in
widgets like progress bars.
"""

from threading import Lock
from typing import Callable, List, Optional


class ProgressReporter:
    """Thread-safe observable progress value (0-100%)."""

    def __init__(self, *, text: str | None = None) -> None:  # noqa: D401
        self._value: int = 0
        self._text: str = text or ""
        self._callbacks: List[Callable[[int, str], None]] = []
        self._lock = Lock()
        self._active: bool = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def subscribe(self, callback: Callable[[int, str], None]) -> None:
        """Register *callback* to be invoked on every progress change."""
        with self._lock:
            self._callbacks.append(callback)

    def unsubscribe(self, callback: Callable[[int, str], None]) -> None:
        with self._lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)

    def set_progress(self, value: int, text: str | None = None) -> None:
        """Update percentage *value* (0-100) and optional *text*."""
        value = max(0, min(100, int(value)))
        with self._lock:
            self._value = value
            if text is not None:
                self._text = text
            callbacks: List[Callable[[int, str], None]] = list(self._callbacks)
        # import logging
        # logging.getLogger(__name__).debug("ProgressReporter.set_progress %s%% – %s", value, text)
        for cb in callbacks:
            try:
                cb(self._value, self._text)
            except Exception:
                # Never propagate errors to callers – logging should be elsewhere
                pass

    # Convenience wrappers ------------------------------------------------
    def finish(self, text: str | None = None) -> None:
        """Mark progress as complete (100%)."""
        self.set_progress(100, text or self._text)

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------
    @property
    def value(self) -> int:  # noqa: D401
        return self._value

    @property
    def text(self) -> str:  # noqa: D401
        return self._text

    @property
    def active(self) -> bool:  # noqa: D401
        return self._active

    def deactivate(self) -> None:
        """Disable further updates – useful after task cancellation."""
        self._active = False
