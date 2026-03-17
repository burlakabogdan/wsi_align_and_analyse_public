from __future__ import annotations

import logging

from wsi_align_and_analyse.logging_config import SafeConsoleStreamHandler


class _BrokenStream:
    def write(self, _message: str) -> int:
        raise OSError(1, "Incorrect function")

    def flush(self) -> None:
        pass


def test_safe_console_stream_handler_swallows_invalid_stdout() -> None:
    broken_stream = _BrokenStream()
    handler = SafeConsoleStreamHandler(broken_stream)
    record = logging.LogRecord(
        name="test.logger",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello",
        args=(),
        exc_info=None,
    )

    handler.emit(record)

    assert handler.stream is not broken_stream
    handler.close()
