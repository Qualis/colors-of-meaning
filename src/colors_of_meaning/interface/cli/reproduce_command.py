import shlex
from dataclasses import fields
from typing import Collection, List, Sequence

from colors_of_meaning.interface.cli.flag_resolution import DataclassArgs, flag_name

TOX_COMMAND = ("tox", "-e")
FLAGS_SEPARATOR = "--"
NEGATED_FLAG_PREFIX = "--no-"


def _negated_flag_name(field_name: str) -> str:
    return NEGATED_FLAG_PREFIX + flag_name(field_name).removeprefix("--")


def _switch_tokens(field_name: str, switched_on: bool) -> List[str]:
    return [flag_name(field_name) if switched_on else _negated_flag_name(field_name)]


def _repeated_value_tokens(field_name: str, values: Sequence[object]) -> List[str]:
    return [flag_name(field_name), *(str(value) for value in values)]


def _single_value_tokens(field_name: str, value: object) -> List[str]:
    text = str(value)
    if text.startswith("-"):
        return [f"{flag_name(field_name)}={text}"]
    return [flag_name(field_name), text]


def _field_tokens(field_name: str, value: object) -> List[str]:
    if isinstance(value, bool):
        return _switch_tokens(field_name, value)
    if isinstance(value, (list, tuple)):
        return _repeated_value_tokens(field_name, value)
    return _single_value_tokens(field_name, value)


def reproduce_command(environment: str, args: DataclassArgs, execution_only: Collection[str] = ()) -> str:
    tokens = [*TOX_COMMAND, environment, FLAGS_SEPARATOR]
    for args_field in fields(args):
        if args_field.name not in execution_only:
            tokens += _field_tokens(args_field.name, getattr(args, args_field.name))
    return " ".join(shlex.quote(token) for token in tokens)
