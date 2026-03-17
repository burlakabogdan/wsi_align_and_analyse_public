"""Performance profiling utilities.

The helpers in this module are intentionally lightweight so they can be used in
hot viewer paths without forcing verbose logging on every call. Profiling can be
controlled globally via environment variables and locally per decorator/context.
"""

from __future__ import annotations

import logging
import os
import random
import time
from dataclasses import dataclass
from functools import wraps
from typing import Any, Callable, Optional, TypeVar, cast

log = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

_PROFILE_ENV = "WSI_PROFILE"
_PROFILE_MIN_MS_ENV = "WSI_PROFILE_MIN_MS"
_PROFILE_SAMPLE_RATE_ENV = "WSI_PROFILE_SAMPLE_RATE"


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _format_elapsed(elapsed_s: float) -> str:
    if elapsed_s < 0.001:
        return f"{elapsed_s * 1_000_000:.2f} μs"
    if elapsed_s < 1.0:
        return f"{elapsed_s * 1_000:.2f} ms"
    return f"{elapsed_s:.2f} s"


@dataclass(frozen=True)
class ProfileSettings:
    enabled: bool = True
    min_ms: float = 0.0
    tag: Optional[str] = None
    sample_rate: float = 1.0
    level: int = logging.INFO

    def should_log(self, elapsed_s: float) -> bool:
        if not self.enabled:
            return False
        if elapsed_s * 1000.0 < self.min_ms:
            return False
        if self.sample_rate <= 0.0:
            return False
        if self.sample_rate < 1.0 and random.random() > self.sample_rate:
            return False
        return True


def _resolve_settings(
    *,
    enabled: Optional[bool],
    min_ms: Optional[float],
    tag: Optional[str],
    sample_rate: Optional[float],
    level: int,
) -> ProfileSettings:
    resolved_sample_rate = _env_float(_PROFILE_SAMPLE_RATE_ENV, 1.0)
    if sample_rate is not None:
        resolved_sample_rate = sample_rate
    resolved_sample_rate = max(0.0, min(1.0, resolved_sample_rate))

    return ProfileSettings(
        enabled=_env_bool(_PROFILE_ENV, False) if enabled is None else enabled,
        min_ms=_env_float(_PROFILE_MIN_MS_ENV, 0.0) if min_ms is None else max(0.0, min_ms),
        tag=tag,
        sample_rate=resolved_sample_rate,
        level=level,
    )


def _log_profile_message(description: str, elapsed_s: float, settings: ProfileSettings) -> None:
    if not settings.should_log(elapsed_s):
        return

    prefix = f"[{settings.tag}] " if settings.tag else ""
    log.log(settings.level, "⏱️  %s%s took %s", prefix, description, _format_elapsed(elapsed_s))


def _qualified_name(func: Callable[..., Any], args: tuple[Any, ...]) -> str:
    func_name = func.__name__
    if args and hasattr(args[0], "__class__"):
        return f"{args[0].__class__.__name__}.{func_name}"
    return func_name


def profile_function(
    func: Optional[F] = None,
    *,
    enabled: Optional[bool] = None,
    min_ms: Optional[float] = None,
    tag: Optional[str] = None,
    sample_rate: Optional[float] = None,
    level: int = logging.INFO,
) -> Callable[[F], F] | F:
    """Decorate a function and log its execution time.

    Supports both forms:

    ```python
    @profile_function
    def work():
        ...

    @profile_function(min_ms=5.0, tag="viewer")
    def slower_work():
        ...
    ```
    """

    def decorator(inner: F) -> F:
        settings = _resolve_settings(
            enabled=enabled,
            min_ms=min_ms,
            tag=tag,
            sample_rate=sample_rate,
            level=level,
        )

        @wraps(inner)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            start_time = time.perf_counter()
            try:
                return inner(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - start_time
                _log_profile_message(_qualified_name(inner, args), elapsed, settings)

        return cast(F, wrapper)

    if func is not None:
        return decorator(func)
    return decorator


def profile_section(
    description: str,
    *,
    enabled: Optional[bool] = None,
    min_ms: Optional[float] = None,
    tag: Optional[str] = None,
    sample_rate: Optional[float] = None,
    level: int = logging.INFO,
) -> "ProfileContext":
    """Return a context manager that profiles a code section."""

    settings = _resolve_settings(
        enabled=enabled,
        min_ms=min_ms,
        tag=tag,
        sample_rate=sample_rate,
        level=level,
    )
    return ProfileContext(description, settings)


class ProfileContext:
    """Context manager for profiling code sections."""

    def __init__(self, description: str, settings: ProfileSettings):
        self.description = description
        self.settings = settings
        self.start_time = 0.0

    def __enter__(self) -> "ProfileContext":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        elapsed = time.perf_counter() - self.start_time
        _log_profile_message(self.description, elapsed, self.settings)
        return False
