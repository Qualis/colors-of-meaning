import contextvars
import uuid
from typing import Callable, Tuple, TypeVar

import pytest
from assertpy import assert_that

from colors_of_meaning.shared.correlation_id import (
    bind_correlation_id,
    correlation_id_scope,
    current_correlation_id,
)

ActionResult = TypeVar("ActionResult")


def _in_fresh_context(action: Callable[[], ActionResult]) -> ActionResult:
    return contextvars.Context().run(action)


def _bind_then_read() -> str:
    bind_correlation_id("run-1")
    return current_correlation_id()


def _read_twice() -> Tuple[str, str]:
    return current_correlation_id(), current_correlation_id()


def _bind_twice_without_value() -> Tuple[str, str]:
    return bind_correlation_id(), bind_correlation_id()


def _read_inside_scope() -> str:
    with correlation_id_scope("request-1"):
        return current_correlation_id()


def _yielded_by_scope() -> str:
    with correlation_id_scope("request-1") as correlation_id:
        return correlation_id


def _generated_by_scope() -> str:
    with correlation_id_scope(None) as correlation_id:
        return correlation_id


def _read_after_scope() -> str:
    bind_correlation_id("outer")
    with correlation_id_scope("inner"):
        pass
    return current_correlation_id()


def _read_after_failing_scope() -> str:
    bind_correlation_id("outer")
    with pytest.raises(RuntimeError), correlation_id_scope("inner"):
        raise RuntimeError("request failed")
    return current_correlation_id()


def _scope_and_later_ids_when_unbound() -> Tuple[str, str]:
    with correlation_id_scope("inner") as scoped:
        pass
    return scoped, current_correlation_id()


def test_should_return_given_id_when_binding_a_value() -> None:
    assert_that(_in_fresh_context(lambda: bind_correlation_id("run-1"))).is_equal_to("run-1")


def test_should_make_bound_id_current_when_binding_a_value() -> None:
    assert_that(_in_fresh_context(_bind_then_read)).is_equal_to("run-1")


def test_should_generate_a_uuid_when_binding_without_a_value() -> None:
    bound = _in_fresh_context(bind_correlation_id)

    assert_that(str(uuid.UUID(bound))).is_equal_to(bound)


def test_should_generate_distinct_ids_when_binding_twice_without_a_value() -> None:
    first, second = _in_fresh_context(_bind_twice_without_value)

    assert_that(first).is_not_equal_to(second)


def test_should_return_non_empty_id_when_reading_an_unbound_context() -> None:
    assert_that(_in_fresh_context(current_correlation_id)).is_not_empty()


def test_should_keep_first_generated_id_when_reading_an_unbound_context_twice() -> None:
    first, second = _in_fresh_context(_read_twice)

    assert_that(second).is_equal_to(first)


def test_should_yield_given_id_when_entering_a_scope() -> None:
    assert_that(_in_fresh_context(_yielded_by_scope)).is_equal_to("request-1")


def test_should_make_scope_id_current_when_inside_a_scope() -> None:
    assert_that(_in_fresh_context(_read_inside_scope)).is_equal_to("request-1")


def test_should_generate_a_uuid_when_entering_a_scope_without_a_value() -> None:
    generated = _in_fresh_context(_generated_by_scope)

    assert_that(str(uuid.UUID(generated))).is_equal_to(generated)


def test_should_restore_previous_id_when_leaving_a_scope() -> None:
    assert_that(_in_fresh_context(_read_after_scope)).is_equal_to("outer")


def test_should_restore_previous_id_when_scope_body_raises() -> None:
    assert_that(_in_fresh_context(_read_after_failing_scope)).is_equal_to("outer")


def test_should_leave_context_unbound_when_leaving_a_scope_entered_unbound() -> None:
    scoped, later = _in_fresh_context(_scope_and_later_ids_when_unbound)

    assert_that(later).is_not_equal_to(scoped)
