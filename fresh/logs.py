"""Structured logging. One line per event, key=value pairs, no prints."""

from __future__ import annotations

import logging
import os
import sys
from typing import Any

_CONFIGURED = False


class _KeyValueFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = f"{self.formatTime(record, '%H:%M:%S')} {record.levelname:<7} {record.getMessage()}"
        extra = getattr(record, "fields", None)
        if extra:
            pairs = " ".join(f"{k}={_render(v)}" for k, v in extra.items())
            return f"{base} {pairs}"
        return base


def _render(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    text = str(value)
    return f'"{text}"' if " " in text else text


def setup(level: str | None = None) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_KeyValueFormatter())
    root = logging.getLogger("fresh")
    root.handlers = [handler]
    root.setLevel(level or os.environ.get("FRESH_LOG_LEVEL", "INFO"))
    root.propagate = False
    _CONFIGURED = True


def get(name: str) -> _Logger:
    setup()
    return _Logger(logging.getLogger(f"fresh.{name}"))


class _Logger:
    """Thin wrapper so call sites read `log.info("event", rows=12)`."""

    def __init__(self, inner: logging.Logger) -> None:
        self._inner = inner

    def _emit(self, level: int, event: str, **fields: Any) -> None:
        self._inner.log(level, event, extra={"fields": fields})

    def debug(self, event: str, **fields: Any) -> None:
        self._emit(logging.DEBUG, event, **fields)

    def info(self, event: str, **fields: Any) -> None:
        self._emit(logging.INFO, event, **fields)

    def warning(self, event: str, **fields: Any) -> None:
        self._emit(logging.WARNING, event, **fields)

    def error(self, event: str, **fields: Any) -> None:
        self._emit(logging.ERROR, event, **fields)
