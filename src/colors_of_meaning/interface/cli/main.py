import argparse
import importlib
import sys
from types import ModuleType
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple, Type, get_type_hints

from colors_of_meaning.interface.cli.entry_point import run_cli

DISPATCHER_PROG = "colors-of-meaning-cli"
RETURN_HINT = "return"

CommandMain = Callable[[Any], None]

COMMAND_LOADERS: Mapping[str, Callable[[], ModuleType]] = {
    "ablate": lambda: importlib.import_module("colors_of_meaning.interface.cli.ablate"),
    "authorship": lambda: importlib.import_module("colors_of_meaning.interface.cli.authorship"),
    "compare": lambda: importlib.import_module("colors_of_meaning.interface.cli.compare"),
    "compare_objectives": lambda: importlib.import_module("colors_of_meaning.interface.cli.compare_objectives"),
    "compass": lambda: importlib.import_module("colors_of_meaning.interface.cli.compass"),
    "compress": lambda: importlib.import_module("colors_of_meaning.interface.cli.compress"),
    "decode_image": lambda: importlib.import_module("colors_of_meaning.interface.cli.decode_image"),
    "decode_lossless": lambda: importlib.import_module("colors_of_meaning.interface.cli.decode_lossless"),
    "encode": lambda: importlib.import_module("colors_of_meaning.interface.cli.encode"),
    "encode_image": lambda: importlib.import_module("colors_of_meaning.interface.cli.encode_image"),
    "encode_lossless": lambda: importlib.import_module("colors_of_meaning.interface.cli.encode_lossless"),
    "eval": lambda: importlib.import_module("colors_of_meaning.interface.cli.eval"),
    "eval_suite": lambda: importlib.import_module("colors_of_meaning.interface.cli.eval_suite"),
    "generate": lambda: importlib.import_module("colors_of_meaning.interface.cli.generate"),
    "grounding": lambda: importlib.import_module("colors_of_meaning.interface.cli.grounding"),
    "interpretability": lambda: importlib.import_module("colors_of_meaning.interface.cli.interpretability"),
    "query": lambda: importlib.import_module("colors_of_meaning.interface.cli.query"),
    "rate_distortion": lambda: importlib.import_module("colors_of_meaning.interface.cli.rate_distortion"),
    "train": lambda: importlib.import_module("colors_of_meaning.interface.cli.train"),
    "visualize": lambda: importlib.import_module("colors_of_meaning.interface.cli.visualize"),
    "visualize_corpus": lambda: importlib.import_module("colors_of_meaning.interface.cli.visualize_corpus"),
    "visualize_documents": lambda: importlib.import_module("colors_of_meaning.interface.cli.visualize_documents"),
    "visualize_lossless": lambda: importlib.import_module("colors_of_meaning.interface.cli.visualize_lossless"),
}


def _single_parameter_type(command_main: CommandMain) -> Type[Any]:
    parameter_types: List[Type[Any]] = [
        hint for name, hint in get_type_hints(command_main).items() if name != RETURN_HINT
    ]
    (args_type,) = parameter_types
    return args_type


def load_command(command: str) -> Tuple[CommandMain, Type[Any]]:
    command_main: CommandMain = COMMAND_LOADERS[command]().main
    return command_main, _single_parameter_type(command_main)


def _command_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=DISPATCHER_PROG,
        description=f"Run a colors-of-meaning command. '{DISPATCHER_PROG} <command> --help' lists its flags.",
    )
    parser.add_argument("command", choices=sorted(COMMAND_LOADERS), help="the command to run")
    return parser


def run(argv: Optional[Sequence[str]] = None) -> None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    command: str = _command_parser().parse_args(arguments[:1]).command
    command_main, args_type = load_command(command)
    run_cli(command_main, args_type, args=arguments[1:], prog=f"{DISPATCHER_PROG} {command}")
