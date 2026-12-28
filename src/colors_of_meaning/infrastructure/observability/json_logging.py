import json
import logging
import math
import sys
from datetime import datetime, timezone
from typing import AbstractSet, Any, Dict, FrozenSet, Optional, TextIO, Union

from colors_of_meaning.shared.correlation_id import current_correlation_id

PACKAGE_LOGGER_NAME = "colors_of_meaning"
MAIN_LOGGER_NAME = "__main__"
CORRELATION_ID_FIELD = "correlation_id"
EXCEPTION_FIELD = "exception"
STACK_FIELD = "stack"
CORE_FIELDS = ("timestamp", "level", "logger", "message", CORRELATION_ID_FIELD)
CLASHING_EXTRA_PREFIX = "extra_"
CYCLE_MARKER = "<cycle>"

_STANDARD_RECORD_ATTRIBUTES = frozenset(vars(logging.LogRecord("", logging.NOTSET, "", 0, "", (), None))) | {
    "message",
    "asctime",
    CORRELATION_ID_FIELD,
}
_FORMATTER_FIELDS = frozenset(CORE_FIELDS) | {EXCEPTION_FIELD, STACK_FIELD}


def _finite_scalar(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _json_key(key: Any) -> Optional[Union[str, int]]:
    return key if key is None or isinstance(key, (str, int)) else str(key)


def _finite_container(container: Any, enclosing: FrozenSet[int]) -> Any:
    inside = enclosing | {id(container)}
    if isinstance(container, dict):
        return {_json_key(key): _finite(item, inside) for key, item in container.items()}
    return [_finite(item, inside) for item in container]


def _finite(value: Any, enclosing: FrozenSet[int] = frozenset()) -> Any:
    if not isinstance(value, (dict, list, tuple)):
        return _finite_scalar(value)
    if id(value) in enclosing:
        return CYCLE_MARKER
    return _finite_container(value, enclosing)


def _unclashing_name(key: str, taken: AbstractSet[str]) -> str:
    if key not in _FORMATTER_FIELDS:
        return key
    name = f"{CLASHING_EXTRA_PREFIX}{key}"
    while name in taken:
        name = f"{CLASHING_EXTRA_PREFIX}{name}"
    return name


def _extra_fields(record: logging.LogRecord) -> Dict[str, Any]:
    extras = {key: value for key, value in vars(record).items() if key not in _STANDARD_RECORD_ATTRIBUTES}
    return {_unclashing_name(key, extras.keys()): value for key, value in sorted(extras.items())}


def _timestamp(record: logging.LogRecord) -> str:
    return datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()


class JsonLinesFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": _timestamp(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            CORRELATION_ID_FIELD: vars(record).get(CORRELATION_ID_FIELD),
        }
        payload.update(_extra_fields(record))
        payload.update(self._diagnostic_fields(record))
        return json.dumps(_finite(payload), default=str, ensure_ascii=False, allow_nan=False)

    def _diagnostic_fields(self, record: logging.LogRecord) -> Dict[str, str]:
        diagnostics: Dict[str, str] = {}
        if record.exc_info:
            diagnostics[EXCEPTION_FIELD] = self.formatException(record.exc_info)
        if record.stack_info:
            diagnostics[STACK_FIELD] = self.formatStack(record.stack_info)
        return diagnostics


class CurrentStderrHandler(logging.StreamHandler[TextIO]):
    @property
    def stream(self) -> TextIO:
        return sys.stderr

    @stream.setter
    def stream(self, ignored_stream: TextIO) -> None:
        return None


class CorrelationIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if CORRELATION_ID_FIELD not in vars(record):
            vars(record)[CORRELATION_ID_FIELD] = current_correlation_id()
        return True


def _json_lines_handler() -> CurrentStderrHandler:
    handler = CurrentStderrHandler()
    handler.setFormatter(JsonLinesFormatter())
    handler.addFilter(CorrelationIdFilter())
    return handler


def _has_json_lines_handler(logger: logging.Logger) -> bool:
    return any(isinstance(handler, CurrentStderrHandler) for handler in logger.handlers)


def _attach_json_lines_handler(logger: logging.Logger, level: int) -> None:
    if not _has_json_lines_handler(logger):
        logger.addHandler(_json_lines_handler())
    logger.setLevel(level)


def configure_logging(level: int = logging.INFO, attach_main_logger: bool = False) -> None:
    _attach_json_lines_handler(logging.getLogger(PACKAGE_LOGGER_NAME), level)
    if attach_main_logger:
        _attach_json_lines_handler(logging.getLogger(MAIN_LOGGER_NAME), level)
