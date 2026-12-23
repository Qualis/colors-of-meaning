import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional

_bound_correlation_id: ContextVar[Optional[str]] = ContextVar("colors_of_meaning_correlation_id", default=None)


def _new_correlation_id() -> str:
    return str(uuid.uuid4())


def bind_correlation_id(value: Optional[str] = None) -> str:
    correlation_id = value or _new_correlation_id()
    _bound_correlation_id.set(correlation_id)
    return correlation_id


@contextmanager
def correlation_id_scope(value: Optional[str]) -> Iterator[str]:
    correlation_id = value or _new_correlation_id()
    token = _bound_correlation_id.set(correlation_id)
    try:
        yield correlation_id
    finally:
        _bound_correlation_id.reset(token)


def current_correlation_id() -> str:
    return _bound_correlation_id.get() or bind_correlation_id()
