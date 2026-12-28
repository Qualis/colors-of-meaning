import ast
import configparser
import contextvars
import dataclasses
import io
import json
import logging
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Sequence, Tuple, TypeGuard
from unittest.mock import Mock, patch

import pytest
from assertpy import assert_that
from PIL import Image

from colors_of_meaning.interface.cli import encode_lossless
from colors_of_meaning.interface.cli.encode_lossless import EncodeLosslessArgs
from colors_of_meaning.interface.cli.entry_point import CLI_STARTED_EVENT
from colors_of_meaning.interface.cli.eval import EvalArgs
from colors_of_meaning.interface.cli.main import COMMAND_LOADERS, DISPATCHER_PROG, load_command, run

MODULE = "colors_of_meaning.interface.cli.main"
COMMANDS = sorted(COMMAND_LOADERS)
COMMAND_CHOICES = "{" + ",".join(COMMANDS) + "}"
USAGE_ERROR = 2
HELP_SHOWN = 0
UNKNOWN_COMMAND = "no_such_command"
HEAVY_MODULES = ("numpy", "torch")
HEAVY_MODULES_PROBE = f"""\
import atexit
import json
import sys

atexit.register(lambda: print(json.dumps([name for name in {HEAVY_MODULES!r} if name in sys.modules]), file=sys.stderr))

from colors_of_meaning.interface.cli.main import run

run()
"""
ROUND_TRIP_TEXT = "Dispatched through colors-of-meaning-cli, byte for byte."
LOSSLESS_GALLERY_COMMAND = "visualize_lossless"
LOSSLESS_GALLERY_LOGGER = f"colors_of_meaning.interface.cli.{LOSSLESS_GALLERY_COMMAND}"
LOSSLESS_GALLERY_STARTUP_EVENT = "Rendering lossless corpus figures"
BOOK = "author__work"
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
PROJECT_FILE = REPOSITORY_ROOT / "pyproject.toml"
TOX_FILE = REPOSITORY_ROOT / "tox.ini"
DISPATCHER_TOX_ENVIRONMENT = "testenv:cli"


def _exit_code(argv: Optional[Sequence[str]]) -> object:
    try:
        contextvars.Context().run(run, argv)
    except SystemExit as exited:
        return exited.code
    return None


def _dispatch(argv: Sequence[str]) -> None:
    contextvars.Context().run(run, list(argv))


def _flag(field: "dataclasses.Field[Any]") -> str:
    return "--" + field.name.replace("_", "-")


def _flags_missing_from(help_text: str, args_type: type) -> List[str]:
    return [_flag(field) for field in dataclasses.fields(args_type) if _flag(field) not in help_text]


def _is_main_guard(node: ast.stmt) -> bool:
    return isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'"


def _is_run_cli_call(node: ast.AST) -> TypeGuard[ast.Call]:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "run_cli"


def _main_guards(module: ModuleType) -> List[ast.stmt]:
    source = Path(str(module.__file__)).read_text(encoding="utf-8")
    return [node for node in ast.parse(source).body if _is_main_guard(node)]


def _guard_run_cli_calls(module: ModuleType) -> List[ast.Call]:
    return [node for guard in _main_guards(module) for node in ast.walk(guard) if _is_run_cli_call(node)]


def _guard_args_type(command: str) -> object:
    module = COMMAND_LOADERS[command]()
    return getattr(module, ast.unparse(_guard_run_cli_calls(module)[0].args[1]))


def _heavy_modules_loaded_by_top_level_help() -> List[str]:
    completed = subprocess.run(
        [sys.executable, "-c", HEAVY_MODULES_PROBE, "--help"],
        check=True,
        capture_output=True,
        encoding="utf-8",
    )
    loaded: List[str] = json.loads(completed.stderr.splitlines()[-1])
    return loaded


def _round_trip_through_the_dispatcher(directory: Path) -> str:
    page = directory / "page.png"
    recovered = directory / "recovered.txt"
    _dispatch(["encode_lossless", "--text", ROUND_TRIP_TEXT, "--output-path", str(page), "--dpi", "72"])
    _dispatch(["decode_lossless", "--input-paths", str(page), "--output-path", str(recovered)])
    return recovered.read_text(encoding="utf-8")


def _write_tiny_png(path: Path, colour: Tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4), colour).save(path)


def _lossless_gallery_argv(directory: Path) -> List[str]:
    _write_tiny_png(directory / "lossless" / f"{BOOK}.png", (200, 10, 10))
    _write_tiny_png(directory / "sheets" / f"{BOOK}.png", (10, 10, 200))
    return [
        LOSSLESS_GALLERY_COMMAND,
        "--lossless-dir",
        str(directory / "lossless"),
        "--sheets-dir",
        str(directory / "sheets"),
        "--book",
        BOOK,
        "--gallery-path",
        str(directory / "gallery.png"),
        "--comparison-path",
        str(directory / "comparison.png"),
    ]


def _dispatched_events(argv: Sequence[str]) -> List[Dict[str, Any]]:
    with patch("sys.stderr", new=io.StringIO()) as captured_stderr:
        _dispatch(argv)
    return [json.loads(line) for line in captured_stderr.getvalue().splitlines() if line.startswith("{")]


def _field_of_events(events: List[Dict[str, Any]], message: str, field: str) -> List[Any]:
    return [event[field] for event in events if event["message"] == message]


def _project_scripts() -> Dict[str, str]:
    scripts: Dict[str, str] = tomllib.loads(PROJECT_FILE.read_text(encoding="utf-8"))["project"]["scripts"]
    return scripts


def _tox_environment_commands(section: str) -> str:
    tox_configuration = configparser.ConfigParser(interpolation=None)
    tox_configuration.read_string(TOX_FILE.read_text(encoding="utf-8"))
    return tox_configuration[section]["commands"].strip()


class TestDispatcherUsage:
    def test_should_exit_with_a_usage_error_when_no_command_is_given(self) -> None:
        assert_that(_exit_code([])).is_equal_to(USAGE_ERROR)

    def test_should_list_every_command_in_the_usage_line_when_no_command_is_given(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _exit_code([])

        assert_that(capsys.readouterr().err).contains(COMMAND_CHOICES)

    def test_should_exit_with_a_usage_error_when_the_command_is_unknown(self) -> None:
        assert_that(_exit_code([UNKNOWN_COMMAND])).is_equal_to(USAGE_ERROR)

    def test_should_list_every_command_in_the_usage_line_when_the_command_is_unknown(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _exit_code([UNKNOWN_COMMAND])

        assert_that(capsys.readouterr().err).contains(COMMAND_CHOICES)

    def test_should_exit_cleanly_when_asked_for_help(self) -> None:
        assert_that(_exit_code(["--help"])).is_equal_to(HELP_SHOWN)

    def test_should_list_every_command_when_asked_for_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        _exit_code(["--help"])

        assert_that(capsys.readouterr().out).contains(COMMAND_CHOICES)

    def test_should_read_the_command_line_when_no_arguments_are_passed(self) -> None:
        with patch.object(sys, "argv", [DISPATCHER_PROG, "--help"]):
            exit_code = _exit_code(None)

        assert_that(exit_code).is_equal_to(HELP_SHOWN)

    def test_should_load_neither_torch_nor_numpy_when_printing_top_level_help(self) -> None:
        assert_that(_heavy_modules_loaded_by_top_level_help()).is_empty()


class TestDispatcherCommandHelp:
    def test_should_exit_cleanly_when_asked_for_a_commands_help(self, bare_package_logger: logging.Logger) -> None:
        assert_that(_exit_code(["eval", "--help"])).is_equal_to(HELP_SHOWN)

    def test_should_name_the_dispatcher_and_the_command_in_the_usage_line_when_asked_for_a_commands_help(
        self, bare_package_logger: logging.Logger, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _exit_code(["eval", "--help"])

        assert_that(capsys.readouterr().out).starts_with(f"usage: {DISPATCHER_PROG} eval ")

    def test_should_list_every_flag_of_the_command_when_asked_for_a_commands_help(
        self, bare_package_logger: logging.Logger, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _exit_code(["eval", "--help"])

        assert_that(_flags_missing_from(capsys.readouterr().out, EvalArgs)).is_empty()


class TestDispatcherRunsCommands:
    def test_should_run_the_commands_main_with_its_args_the_remaining_arguments_and_its_prog_when_dispatching(
        self,
    ) -> None:
        with patch(f"{MODULE}.run_cli") as run_cli:
            run(["encode_lossless", "--text", "hello", "--dpi", "72"])

        run_cli.assert_called_once_with(
            encode_lossless.main,
            EncodeLosslessArgs,
            args=["--text", "hello", "--dpi", "72"],
            prog=f"{DISPATCHER_PROG} encode_lossless",
        )

    def test_should_recover_the_encoded_text_when_encoding_and_decoding_through_the_dispatcher(
        self, bare_package_logger: logging.Logger, tmp_path: Path
    ) -> None:
        assert_that(_round_trip_through_the_dispatcher(tmp_path)).is_equal_to(ROUND_TRIP_TEXT)

    @pytest.mark.parametrize("command", COMMANDS)
    def test_should_resolve_the_args_type_its_main_guard_passes_when_loading_a_command(self, command: str) -> None:
        assert load_command(command)[1] is _guard_args_type(command)

    def test_should_refuse_a_main_that_takes_more_than_one_typed_parameter_when_loading_a_command(self) -> None:
        def two_parameter_main(first: EvalArgs, second: EvalArgs) -> None:
            return None

        with patch.dict(f"{MODULE}.COMMAND_LOADERS", {"eval": lambda: Mock(main=two_parameter_main)}):
            with pytest.raises(ValueError):
                load_command("eval")


class TestDispatcherLogging:
    def test_should_name_the_command_once_in_cli_started_when_dispatching(
        self, bare_package_logger: logging.Logger, bare_main_logger: logging.Logger, tmp_path: Path
    ) -> None:
        events = _dispatched_events(_lossless_gallery_argv(tmp_path))

        assert_that(_field_of_events(events, CLI_STARTED_EVENT, "command")).is_equal_to([LOSSLESS_GALLERY_COMMAND])

    def test_should_write_the_commands_own_event_once_under_its_package_logger_when_dispatching(
        self, bare_package_logger: logging.Logger, bare_main_logger: logging.Logger, tmp_path: Path
    ) -> None:
        events = _dispatched_events(_lossless_gallery_argv(tmp_path))

        assert_that(_field_of_events(events, LOSSLESS_GALLERY_STARTUP_EVENT, "logger")).is_equal_to(
            [LOSSLESS_GALLERY_LOGGER]
        )

    def test_should_attach_no_handler_to_the_main_logger_when_dispatching(
        self, bare_package_logger: logging.Logger, bare_main_logger: logging.Logger, tmp_path: Path
    ) -> None:
        _dispatched_events(_lossless_gallery_argv(tmp_path))

        assert_that(bare_main_logger.handlers).is_empty()


class TestDispatcherConsoleScript:
    def test_should_point_the_console_script_at_the_dispatcher_when_reading_the_project_scripts(self) -> None:
        assert_that(_project_scripts()[DISPATCHER_PROG]).is_equal_to(f"{run.__module__}:{run.__name__}")

    def test_should_run_the_console_script_when_running_the_tox_cli_environment(self) -> None:
        assert_that(_tox_environment_commands(DISPATCHER_TOX_ENVIRONMENT)).is_equal_to(f"{DISPATCHER_PROG} {{posargs}}")
