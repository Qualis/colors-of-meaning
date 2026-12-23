import contextvars
import logging
import sys
from dataclasses import dataclass
from typing import List, Tuple
from unittest.mock import patch

from assertpy import assert_that

from colors_of_meaning.infrastructure.observability.json_logging import CurrentStderrHandler
from colors_of_meaning.interface.cli.entry_point import run_cli
from colors_of_meaning.shared.correlation_id import bind_correlation_id, current_correlation_id

SENTINEL_CORRELATION_ID = "bound-before-run"


@dataclass
class ProbeArgs:
    name: str = "default"


def _run_probe(argv: List[str]) -> List[ProbeArgs]:
    received: List[ProbeArgs] = []
    with patch.object(sys, "argv", ["probe", *argv]):
        run_cli(received.append, ProbeArgs)
    return received


def _ids_seen_by_main_and_after() -> Tuple[str, str]:
    bind_correlation_id(SENTINEL_CORRELATION_ID)
    seen_by_main: List[str] = []
    with patch.object(sys, "argv", ["probe"]):
        run_cli(lambda _: seen_by_main.append(current_correlation_id()), ProbeArgs)
    return seen_by_main[0], current_correlation_id()


class TestRunCli:
    def test_should_pass_parsed_args_to_main_when_running(self, bare_package_logger: logging.Logger) -> None:
        received = contextvars.Context().run(_run_probe, ["--name", "given"])

        assert_that(received[0].name).is_equal_to("given")

    def test_should_attach_json_lines_handler_when_running(self, bare_package_logger: logging.Logger) -> None:
        contextvars.Context().run(_run_probe, [])

        assert_that([type(handler) for handler in bare_package_logger.handlers]).contains(CurrentStderrHandler)

    def test_should_bind_a_fresh_id_before_main_when_running(self, bare_package_logger: logging.Logger) -> None:
        seen_by_main, _ = contextvars.Context().run(_ids_seen_by_main_and_after)

        assert_that(seen_by_main).is_not_equal_to(SENTINEL_CORRELATION_ID)

    def test_should_keep_main_id_bound_after_main_returns_when_running(
        self, bare_package_logger: logging.Logger
    ) -> None:
        seen_by_main, after_run = contextvars.Context().run(_ids_seen_by_main_and_after)

        assert_that(after_run).is_equal_to(seen_by_main)
