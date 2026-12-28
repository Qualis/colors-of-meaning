import contextvars
import io
import json
import logging
import logging.config
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
from unittest.mock import patch

import numpy as np
import pytest
from assertpy import assert_that

from colors_of_meaning.infrastructure.observability.json_logging import (
    CYCLE_MARKER,
    MAIN_LOGGER_NAME,
    CorrelationIdFilter,
    CurrentStderrHandler,
    JsonLinesFormatter,
    configure_logging,
)
from colors_of_meaning.shared.correlation_id import bind_correlation_id

CORE_FIELDS = ["timestamp", "level", "logger", "message", "correlation_id"]


def _reject_non_json_constant(constant: str) -> Any:
    raise ValueError(f"not strict JSON: {constant}")


def _strict_json(line: str) -> Dict[str, Any]:
    parsed: Dict[str, Any] = json.loads(line, parse_constant=_reject_non_json_constant)
    return parsed


def _record(
    message: str = "loaded %d items",
    arguments: tuple[Any, ...] = (3,),
    extra: Optional[Dict[str, Any]] = None,
    exc_info: Any = None,
) -> logging.LogRecord:
    record = logging.LogRecord("colors_of_meaning.example", logging.INFO, __file__, 10, message, arguments, exc_info)
    record.__dict__.update({"correlation_id": "run-1", **(extra or {})})
    return record


def _formatted(record: logging.LogRecord) -> Dict[str, Any]:
    return _strict_json(JsonLinesFormatter().format(record))


def _failing_record() -> logging.LogRecord:
    try:
        raise ZeroDivisionError("division by zero")
    except ZeroDivisionError:
        return _record(exc_info=sys.exc_info())


def _cyclic_mapping() -> Dict[str, Any]:
    cyclic: Dict[str, Any] = {}
    cyclic["self"] = cyclic
    return cyclic


def _record_with_stack(extra: Optional[Dict[str, Any]] = None) -> logging.LogRecord:
    record = _record(extra=extra)
    record.stack_info = "Stack (most recent call last):\n  frame"
    return record


def _record_at_epoch(extra: Dict[str, Any]) -> logging.LogRecord:
    record = _record(extra=extra)
    record.created = 0.0
    return record


RECORD_FIELDS_AT_EPOCH = [
    ("timestamp", "1970-01-01T00:00:00+00:00"),
    ("level", "INFO"),
    ("logger", "colors_of_meaning.example"),
]
FORMATTER_FIELD_NAMES = ["timestamp", "level", "logger", "exception", "stack"]


def _json_handlers(logger: logging.Logger) -> List[logging.Handler]:
    return [handler for handler in logger.handlers if isinstance(handler, CurrentStderrHandler)]


def _filtered_record_id(record: logging.LogRecord) -> str:
    bind_correlation_id("context-id")
    CorrelationIdFilter().filter(record)
    correlation_id: str = record.__dict__["correlation_id"]
    return correlation_id


def _logged_line(logger_name: str) -> str:
    bind_correlation_id("end-to-end")
    with patch("sys.stderr", new=io.StringIO()) as captured_stderr:
        logging.getLogger(logger_name).warning("probe", extra={"step": 1})
    line: str = captured_stderr.getvalue()
    return line


def _logged_info_lines(logger_name: str) -> List[str]:
    bind_correlation_id("end-to-end")
    with patch("sys.stderr", new=io.StringIO()) as captured_stderr:
        logging.getLogger(logger_name).info("probe")
    lines: List[str] = captured_stderr.getvalue().splitlines()
    return lines


@pytest.fixture
def saved_root_logger() -> Iterator[logging.Logger]:
    root_logger = logging.getLogger()
    saved_handlers = list(root_logger.handlers)
    saved_level = root_logger.level
    try:
        yield root_logger
    finally:
        root_logger.handlers[:] = saved_handlers
        root_logger.setLevel(saved_level)


class TestJsonLinesFormatter:
    def test_should_lead_with_core_fields_when_formatting_a_record(self) -> None:
        assert_that(list(_formatted(_record()))[:5]).is_equal_to(CORE_FIELDS)

    def test_should_interpolate_arguments_into_message_when_formatting_a_record(self) -> None:
        assert_that(_formatted(_record())["message"]).is_equal_to("loaded 3 items")

    def test_should_render_level_name_when_formatting_a_record(self) -> None:
        assert_that(_formatted(_record())["level"]).is_equal_to("INFO")

    def test_should_render_logger_name_when_formatting_a_record(self) -> None:
        assert_that(_formatted(_record())["logger"]).is_equal_to("colors_of_meaning.example")

    def test_should_render_record_correlation_id_when_formatting_a_record(self) -> None:
        assert_that(_formatted(_record())["correlation_id"]).is_equal_to("run-1")

    def test_should_render_utc_iso_timestamp_when_formatting_a_record(self) -> None:
        record = _record()
        record.created = 0.0

        assert_that(_formatted(record)["timestamp"]).is_equal_to("1970-01-01T00:00:00+00:00")

    def test_should_append_extra_fields_in_sorted_order_when_formatting_a_record(self) -> None:
        formatted = _formatted(_record(extra={"zeta": 1, "alpha": 2}))

        assert_that(list(formatted)).is_equal_to(CORE_FIELDS + ["alpha", "zeta"])

    def test_should_omit_standard_record_attributes_when_formatting_a_record(self) -> None:
        assert_that(list(_formatted(_record()))).is_equal_to(CORE_FIELDS)

    def test_should_render_traceback_when_record_carries_exception(self) -> None:
        assert_that(_formatted(_failing_record())["exception"]).contains("ZeroDivisionError")

    def test_should_render_unserialisable_value_with_str_when_formatting_a_record(self) -> None:
        formatted = _formatted(_record(extra={"path": Path("/tmp/x")}))

        assert_that(formatted["path"]).is_equal_to("/tmp/x")

    def test_should_render_nan_as_string_when_formatting_a_record(self) -> None:
        assert_that(_formatted(_record(extra={"score": float("nan")}))["score"]).is_equal_to("nan")

    def test_should_render_nested_infinity_as_string_when_formatting_a_record(self) -> None:
        formatted = _formatted(_record(extra={"scores": [1.5, float("inf")]}))

        assert_that(formatted["scores"]).is_equal_to([1.5, "inf"])

    def test_should_render_non_finite_value_inside_mapping_as_string_when_formatting(self) -> None:
        formatted = _formatted(_record(extra={"scores": {"low": float("-inf")}}))

        assert_that(formatted["scores"]).is_equal_to({"low": "-inf"})

    def test_should_render_numpy_nan_as_string_when_formatting_a_record(self) -> None:
        assert_that(_formatted(_record(extra={"rho": np.float64("nan")}))["rho"]).is_equal_to("nan")

    def test_should_keep_finite_floats_as_numbers_when_formatting_a_record(self) -> None:
        assert_that(_formatted(_record(extra={"score": 0.25}))["score"]).is_equal_to(0.25)

    def test_should_keep_non_ascii_text_when_formatting_a_record(self) -> None:
        line = JsonLinesFormatter().format(_record(message="hue ↔ topic", arguments=()))

        assert_that(line).contains("hue ↔ topic")

    def test_should_write_a_single_line_when_message_contains_newline(self) -> None:
        line = JsonLinesFormatter().format(_record(message="first\nsecond", arguments=()))

        assert_that(line.splitlines()).is_length(1)

    @pytest.mark.parametrize(("field", "record_value"), RECORD_FIELDS_AT_EPOCH)
    def test_should_keep_record_field_when_an_extra_shares_its_name(self, field: str, record_value: str) -> None:
        assert_that(_formatted(_record_at_epoch({field: "spoofed"}))[field]).is_equal_to(record_value)

    def test_should_keep_record_stack_when_an_extra_is_named_stack(self) -> None:
        assert_that(_formatted(_record_with_stack({"stack": "spoofed"}))["stack"]).contains("frame")

    @pytest.mark.parametrize("field", FORMATTER_FIELD_NAMES)
    def test_should_keep_clashing_extra_under_prefixed_name_when_an_extra_shares_a_field_name(self, field: str) -> None:
        assert_that(_formatted(_record(extra={field: "spoofed"}))[f"extra_{field}"]).is_equal_to("spoofed")

    def test_should_keep_an_extra_already_named_with_the_prefix_when_another_extra_clashes(self) -> None:
        formatted = _formatted(_record(extra={"level": "clashing", "extra_level": "own"}))

        assert_that(formatted["extra_level"]).is_equal_to("own")

    def test_should_prefix_a_clashing_extra_again_when_its_prefixed_name_is_taken(self) -> None:
        formatted = _formatted(_record(extra={"level": "clashing", "extra_level": "own"}))

        assert_that(formatted["extra_extra_level"]).is_equal_to("clashing")

    def test_should_not_add_exception_field_when_an_extra_is_named_exception(self) -> None:
        assert_that(_formatted(_record(extra={"exception": "spoofed"}))).does_not_contain_key("exception")

    def test_should_render_numpy_integer_keys_as_strings_when_formatting_a_record(self) -> None:
        counts = {np.int64(0): 1, np.int64(1): 2}

        assert_that(_formatted(_record(extra={"counts": counts}))["counts"]).is_equal_to({"0": 1, "1": 2})

    def test_should_render_boolean_and_none_keys_as_json_literals_when_formatting_a_record(self) -> None:
        formatted = _formatted(_record(extra={"flags": {True: 1, False: 2, None: 3}}))

        assert_that(formatted["flags"]).is_equal_to({"true": 1, "false": 2, "null": 3})

    def test_should_render_tuple_keys_as_strings_when_formatting_a_record(self) -> None:
        assert_that(_formatted(_record(extra={"pairs": {(1, 2): 3}}))["pairs"]).is_equal_to({"(1, 2)": 3})

    def test_should_render_nan_keys_as_strings_when_formatting_a_record(self) -> None:
        formatted = _formatted(_record(extra={"by_score": {float("nan"): 1}}))

        assert_that(formatted["by_score"]).is_equal_to({"nan": 1})

    def test_should_mark_a_cycle_instead_of_recursing_when_an_extra_refers_to_itself(self) -> None:
        formatted = _formatted(_record(extra={"state": _cyclic_mapping()}))

        assert_that(formatted["state"]).is_equal_to({"self": CYCLE_MARKER})

    def test_should_keep_repeated_sibling_values_when_an_extra_shares_a_container(self) -> None:
        shared = [1, 2]

        assert_that(_formatted(_record(extra={"pair": [shared, shared]}))["pair"]).is_equal_to([[1, 2], [1, 2]])

    def test_should_render_stack_when_record_carries_stack_info(self) -> None:
        assert_that(_formatted(_record_with_stack())["stack"]).contains("frame")


class TestCurrentStderrHandler:
    def test_should_write_to_stderr_replaced_after_construction_when_emitting(self) -> None:
        handler = CurrentStderrHandler()
        with patch("sys.stderr", new=io.StringIO()) as replaced_stderr:
            handler.emit(_record(message="hello", arguments=()))

        assert_that(replaced_stderr.getvalue()).is_equal_to("hello\n")

    def test_should_ignore_assigned_stream_when_stream_is_set(self) -> None:
        handler = CurrentStderrHandler()
        handler.stream = io.StringIO()
        with patch("sys.stderr", new=io.StringIO()) as replaced_stderr:
            current_stream = handler.stream

        assert_that(current_stream).is_same_as(replaced_stderr)


class TestCorrelationIdFilter:
    def test_should_backfill_current_id_when_record_lacks_one(self) -> None:
        record = logging.LogRecord("colors_of_meaning", logging.INFO, __file__, 1, "probe", (), None)

        assert_that(contextvars.Context().run(_filtered_record_id, record)).is_equal_to("context-id")

    def test_should_keep_existing_id_when_record_carries_one(self) -> None:
        assert_that(contextvars.Context().run(_filtered_record_id, _record())).is_equal_to("run-1")

    def test_should_accept_record_when_filtering(self) -> None:
        assert_that(CorrelationIdFilter().filter(_record())).is_true()


class TestConfigureLogging:
    def test_should_attach_one_json_handler_when_configured_twice(self, bare_package_logger: logging.Logger) -> None:
        configure_logging()
        configure_logging()

        assert_that(_json_handlers(bare_package_logger)).is_length(1)

    def test_should_default_package_level_to_info_when_configured(self, bare_package_logger: logging.Logger) -> None:
        configure_logging()

        assert_that(bare_package_logger.level).is_equal_to(logging.INFO)

    def test_should_set_given_package_level_when_configured(self, bare_package_logger: logging.Logger) -> None:
        configure_logging(logging.WARNING)

        assert_that(bare_package_logger.level).is_equal_to(logging.WARNING)

    def test_should_format_with_json_lines_when_configured(self, bare_package_logger: logging.Logger) -> None:
        configure_logging()

        assert_that(_json_handlers(bare_package_logger)[0].formatter).is_instance_of(JsonLinesFormatter)

    def test_should_keep_propagating_to_root_when_configured(self, bare_package_logger: logging.Logger) -> None:
        configure_logging()

        assert_that(bare_package_logger.propagate).is_true()

    def test_should_leave_root_handlers_unchanged_when_configured(
        self, bare_package_logger: logging.Logger, saved_root_logger: logging.Logger
    ) -> None:
        handlers_before = list(saved_root_logger.handlers)
        configure_logging()

        assert_that(saved_root_logger.handlers).is_equal_to(handlers_before)

    def test_should_leave_root_level_unchanged_when_configured(
        self, bare_package_logger: logging.Logger, saved_root_logger: logging.Logger
    ) -> None:
        level_before = saved_root_logger.level
        configure_logging()

        assert_that(saved_root_logger.level).is_equal_to(level_before)

    def test_should_not_apply_dict_config_when_configured(self, bare_package_logger: logging.Logger) -> None:
        with patch.object(logging.config, "dictConfig") as dict_config:
            configure_logging()

        dict_config.assert_not_called()

    def test_should_not_apply_basic_config_when_configured(self, bare_package_logger: logging.Logger) -> None:
        with patch.object(logging, "basicConfig") as basic_config:
            configure_logging()

        basic_config.assert_not_called()

    def test_should_emit_json_line_with_bound_id_when_package_logger_logs(
        self, bare_package_logger: logging.Logger
    ) -> None:
        configure_logging()
        line = contextvars.Context().run(_logged_line, "colors_of_meaning.observability_probe")

        assert_that(_strict_json(line)["correlation_id"]).is_equal_to("end-to-end")

    def test_should_not_format_records_from_loggers_outside_the_package_when_configured(
        self, bare_package_logger: logging.Logger
    ) -> None:
        configure_logging()
        line = contextvars.Context().run(_logged_line, "another_library.probe")

        assert_that(line).does_not_contain("correlation_id")

    def test_should_attach_one_json_handler_to_main_logger_when_configured_twice_for_a_script(
        self, bare_package_logger: logging.Logger, bare_main_logger: logging.Logger
    ) -> None:
        configure_logging(attach_main_logger=True)
        configure_logging(attach_main_logger=True)

        assert_that(_json_handlers(bare_main_logger)).is_length(1)

    def test_should_set_given_main_logger_level_when_configured_for_a_script(
        self, bare_package_logger: logging.Logger, bare_main_logger: logging.Logger
    ) -> None:
        configure_logging(logging.WARNING, attach_main_logger=True)

        assert_that(bare_main_logger.level).is_equal_to(logging.WARNING)

    def test_should_leave_main_logger_without_handlers_when_configured_for_an_imported_command(
        self, bare_package_logger: logging.Logger, bare_main_logger: logging.Logger
    ) -> None:
        configure_logging()

        assert_that(bare_main_logger.handlers).is_empty()

    def test_should_write_one_json_line_with_bound_id_when_main_logger_logs_info_for_a_script(
        self, bare_package_logger: logging.Logger, bare_main_logger: logging.Logger
    ) -> None:
        configure_logging(attach_main_logger=True)
        lines = contextvars.Context().run(_logged_info_lines, MAIN_LOGGER_NAME)

        assert_that([_strict_json(line)["correlation_id"] for line in lines]).is_equal_to(["end-to-end"])

    def test_should_write_one_json_line_when_package_logger_logs_info_for_a_script(
        self, bare_package_logger: logging.Logger, bare_main_logger: logging.Logger
    ) -> None:
        configure_logging(attach_main_logger=True)
        lines = contextvars.Context().run(_logged_info_lines, "colors_of_meaning.observability_probe")

        assert_that([_strict_json(line)["message"] for line in lines]).is_equal_to(["probe"])

    def test_should_leave_root_handlers_unchanged_when_configured_for_a_script(
        self,
        bare_package_logger: logging.Logger,
        bare_main_logger: logging.Logger,
        saved_root_logger: logging.Logger,
    ) -> None:
        handlers_before = list(saved_root_logger.handlers)
        configure_logging(attach_main_logger=True)

        assert_that(saved_root_logger.handlers).is_equal_to(handlers_before)
