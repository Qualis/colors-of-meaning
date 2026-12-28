import contextvars
import io
import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import pytest
from assertpy import assert_that
from PIL import Image

from colors_of_meaning.infrastructure.observability.json_logging import MAIN_LOGGER_NAME, CurrentStderrHandler
from colors_of_meaning.interface.cli.entry_point import CLI_STARTED_EVENT, run_cli
from colors_of_meaning.shared.correlation_id import bind_correlation_id, current_correlation_id

SENTINEL_CORRELATION_ID = "bound-before-run"
SCRIPT_MODULE_NAME = "__main__"
SCRIPT_EVENT = "script_event"
PACKAGE_EVENT = "package_event"
PROBE_COMMAND_MODULE = "colors_of_meaning.interface.cli.probe_command"
LOSSLESS_GALLERY_MODULE = "colors_of_meaning.interface.cli.visualize_lossless"
LOSSLESS_GALLERY_STARTUP_EVENT = "Rendering lossless corpus figures"
BOOK = "author__work"
PROBE_PROG = "colors-of-meaning-cli probe"


@dataclass
class ProbeArgs:
    name: str = "default"
    output: Path = Path("probe.txt")


class RecordingMain:
    def __init__(self) -> None:
        self.received: List[ProbeArgs] = []

    def __call__(self, args: ProbeArgs) -> None:
        self.received.append(args)


def log_from_script(args: ProbeArgs) -> None:
    logging.getLogger(MAIN_LOGGER_NAME).info(SCRIPT_EVENT)


def log_from_package(args: ProbeArgs) -> None:
    logging.getLogger(PROBE_COMMAND_MODULE).info(PACKAGE_EVENT)


log_from_script.__module__ = SCRIPT_MODULE_NAME


def _run_probe(argv: List[str]) -> List[ProbeArgs]:
    recording_main = RecordingMain()
    with patch.object(sys, "argv", ["probe", *argv]):
        run_cli(recording_main, ProbeArgs)
    return recording_main.received


def _run_probe_with_arguments(command_line: List[str], arguments: List[str]) -> List[ProbeArgs]:
    recording_main = RecordingMain()
    with patch.object(sys, "argv", ["probe", *command_line]):
        run_cli(recording_main, ProbeArgs, args=arguments)
    return recording_main.received


def _exit_code_of_help(prog: str) -> object:
    try:
        run_cli(RecordingMain(), ProbeArgs, args=["--help"], prog=prog)
    except SystemExit as exited:
        return exited.code
    return None


def _ids_seen_by_main_and_after() -> Tuple[str, str]:
    bind_correlation_id(SENTINEL_CORRELATION_ID)
    seen_by_main: List[str] = []
    with patch.object(sys, "argv", ["probe"]):
        run_cli(lambda _: seen_by_main.append(current_correlation_id()), ProbeArgs)
    return seen_by_main[0], current_correlation_id()


def _logged_events(main: Callable[[ProbeArgs], None], argv: List[str]) -> List[Dict[str, Any]]:
    bind_correlation_id(SENTINEL_CORRELATION_ID)
    with patch.object(sys, "argv", ["probe", *argv]), patch("sys.stderr", new=io.StringIO()) as captured_stderr:
        run_cli(main, ProbeArgs)
    return [json.loads(line) for line in captured_stderr.getvalue().splitlines()]


def _run_logged(main: Callable[[ProbeArgs], None], argv: Sequence[str] = ()) -> List[Dict[str, Any]]:
    return contextvars.Context().run(_logged_events, main, list(argv))


def _field_of_events(events: List[Dict[str, Any]], message: str, field: str) -> List[Any]:
    return [event[field] for event in events if event["message"] == message]


def _script_module(spec: Optional[ModuleSpec]) -> ModuleType:
    script_module = ModuleType(SCRIPT_MODULE_NAME)
    script_module.__spec__ = spec
    return script_module


def _write_tiny_png(path: Path, colour: Tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4), colour).save(path)


def _script_environment() -> Dict[str, str]:
    inherited = {name: value for name, value in os.environ.items() if name != "PYTHONWARNINGS"}
    return {**inherited, "HF_HUB_OFFLINE": "1"}


def _field_of_line(line: str, field: str) -> Any:
    return json.loads(line)[field] if line.startswith("{") else line


def _field_of_lines_mentioning(lines: List[str], text: str, field: str) -> List[Any]:
    return [_field_of_line(line, field) for line in lines if text in line]


def _lossless_gallery_command() -> List[str]:
    return [
        sys.executable,
        "-m",
        LOSSLESS_GALLERY_MODULE,
        "--lossless-dir",
        "lossless",
        "--sheets-dir",
        "sheets",
        "--book",
        BOOK,
        "--gallery-path",
        "gallery.png",
        "--comparison-path",
        "comparison.png",
    ]


@pytest.fixture(scope="module")
def lossless_gallery_script_stderr_lines(tmp_path_factory: pytest.TempPathFactory) -> List[str]:
    run_directory = tmp_path_factory.mktemp("lossless_gallery_as_script")
    _write_tiny_png(run_directory / "lossless" / f"{BOOK}.png", (200, 10, 10))
    _write_tiny_png(run_directory / "sheets" / f"{BOOK}.png", (10, 10, 200))
    completed = subprocess.run(
        _lossless_gallery_command(),
        cwd=run_directory,
        env=_script_environment(),
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stderr.splitlines()


class TestRunCli:
    def test_should_pass_parsed_args_to_main_when_running(self, bare_package_logger: logging.Logger) -> None:
        received = contextvars.Context().run(_run_probe, ["--name", "given"])

        assert_that(received[0].name).is_equal_to("given")

    def test_should_parse_the_given_arguments_instead_of_the_command_line_when_arguments_are_given(
        self, bare_package_logger: logging.Logger
    ) -> None:
        received = contextvars.Context().run(
            _run_probe_with_arguments, ["--name", "from-command-line"], ["--name", "given"]
        )

        assert_that(received[0].name).is_equal_to("given")

    def test_should_exit_cleanly_when_asked_for_help_under_a_given_prog(
        self, bare_package_logger: logging.Logger
    ) -> None:
        assert_that(contextvars.Context().run(_exit_code_of_help, PROBE_PROG)).is_equal_to(0)

    def test_should_name_the_given_prog_in_the_usage_line_when_asked_for_help(
        self, bare_package_logger: logging.Logger, capsys: pytest.CaptureFixture[str]
    ) -> None:
        contextvars.Context().run(_exit_code_of_help, PROBE_PROG)

        assert_that(capsys.readouterr().out).starts_with(f"usage: {PROBE_PROG} ")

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


class TestRunCliLogging:
    def test_should_write_a_script_event_once_when_the_command_runs_as_main(
        self, bare_package_logger: logging.Logger, bare_main_logger: logging.Logger
    ) -> None:
        events = _run_logged(log_from_script)

        assert_that(_field_of_events(events, SCRIPT_EVENT, "logger")).is_equal_to([MAIN_LOGGER_NAME])

    def test_should_write_a_package_event_once_when_the_command_is_imported_by_package_name(
        self, bare_package_logger: logging.Logger, bare_main_logger: logging.Logger
    ) -> None:
        events = _run_logged(log_from_package)

        assert_that(_field_of_events(events, PACKAGE_EVENT, "logger")).is_equal_to([PROBE_COMMAND_MODULE])

    def test_should_attach_no_handler_to_main_logger_when_the_command_is_imported_by_package_name(
        self, bare_package_logger: logging.Logger, bare_main_logger: logging.Logger
    ) -> None:
        _run_logged(log_from_package)

        assert_that(bare_main_logger.handlers).is_empty()

    def test_should_name_the_real_command_once_when_the_command_runs_as_main_with_a_spec(
        self,
        bare_package_logger: logging.Logger,
        bare_main_logger: logging.Logger,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setitem(sys.modules, SCRIPT_MODULE_NAME, _script_module(ModuleSpec(PROBE_COMMAND_MODULE, None)))
        events = _run_logged(log_from_script)

        assert_that(_field_of_events(events, CLI_STARTED_EVENT, "command")).is_equal_to(["probe_command"])

    def test_should_name_the_main_module_when_the_command_runs_as_main_without_a_spec(
        self,
        bare_package_logger: logging.Logger,
        bare_main_logger: logging.Logger,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setitem(sys.modules, SCRIPT_MODULE_NAME, _script_module(None))
        events = _run_logged(log_from_script)

        assert_that(_field_of_events(events, CLI_STARTED_EVENT, "command")).is_equal_to([SCRIPT_MODULE_NAME])

    def test_should_name_the_defining_module_when_the_command_is_imported_by_package_name(
        self, bare_package_logger: logging.Logger, bare_main_logger: logging.Logger
    ) -> None:
        events = _run_logged(log_from_package)

        assert_that(_field_of_events(events, CLI_STARTED_EVENT, "command")).is_equal_to(["test_entry_point"])

    def test_should_log_the_parsed_arguments_with_paths_as_strings_when_the_command_starts(
        self, bare_package_logger: logging.Logger, bare_main_logger: logging.Logger
    ) -> None:
        events = _run_logged(log_from_package, ["--name", "given", "--output", "reports/given.txt"])

        assert_that(_field_of_events(events, CLI_STARTED_EVENT, "arguments")).is_equal_to(
            [{"name": "given", "output": "reports/given.txt"}]
        )

    def test_should_log_cli_started_before_main_logs_when_the_command_starts(
        self, bare_package_logger: logging.Logger, bare_main_logger: logging.Logger
    ) -> None:
        events = _run_logged(log_from_package)

        assert_that([event["message"] for event in events]).is_equal_to([CLI_STARTED_EVENT, PACKAGE_EVENT])

    def test_should_log_cli_started_with_the_id_main_logs_under_when_the_command_starts(
        self, bare_package_logger: logging.Logger, bare_main_logger: logging.Logger
    ) -> None:
        events = _run_logged(log_from_package)

        assert_that(_field_of_events(events, CLI_STARTED_EVENT, "correlation_id")).is_equal_to(
            _field_of_events(events, PACKAGE_EVENT, "correlation_id")
        )


@pytest.mark.integration
class TestRunCliAsScript:
    def test_should_log_cli_started_once_with_the_real_command_name_when_a_cli_runs_with_python_m(
        self, lossless_gallery_script_stderr_lines: List[str]
    ) -> None:
        commands = _field_of_lines_mentioning(lossless_gallery_script_stderr_lines, CLI_STARTED_EVENT, "command")

        assert_that(commands).is_equal_to(["visualize_lossless"])

    def test_should_write_the_cli_own_event_once_when_a_cli_runs_with_python_m(
        self, lossless_gallery_script_stderr_lines: List[str]
    ) -> None:
        loggers = _field_of_lines_mentioning(
            lossless_gallery_script_stderr_lines, LOSSLESS_GALLERY_STARTUP_EVENT, "logger"
        )

        assert_that(loggers).is_equal_to([MAIN_LOGGER_NAME])
