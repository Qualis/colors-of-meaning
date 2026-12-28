import importlib
import pkgutil
import shlex
from dataclasses import dataclass, field
from types import ModuleType
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

import pytest
import tyro
from hypothesis import given, settings
from hypothesis import strategies as st

import colors_of_meaning.interface.cli as cli_package
from colors_of_meaning.interface.cli.reproduce_command import reproduce_command

CLI_COMMAND_COUNT = 23
ROUND_TRIP_EXAMPLES = 20
MAXIMUM_TEXT_SIZE = 12
MAXIMUM_LIST_SIZE = 3
NONE_TYPE = type(None)
ARGV_UNSAFE_CHARACTERS = "\x00"
ValueStrategy = st.SearchStrategy[Any]

argv_texts = st.text(
    st.characters(exclude_categories=("Cs",), exclude_characters=ARGV_UNSAFE_CHARACTERS),
    max_size=MAXIMUM_TEXT_SIZE,
)
flag_texts = st.one_of(argv_texts, argv_texts.map(lambda text: f"-{text}"))
SCALAR_STRATEGIES: Dict[object, ValueStrategy] = {
    bool: st.booleans(),
    int: st.integers(),
    float: st.floats(allow_nan=False),
    str: flag_texts,
    NONE_TYPE: st.none(),
}
LIST_ITEM_STRATEGIES: Dict[object, ValueStrategy] = {
    int: st.integers(min_value=0),
    str: argv_texts.filter(lambda text: not text.startswith("-")),
}


@dataclass
class RenderedArgs:
    config: str = "configs/base.yaml"
    names: List[str] = field(default_factory=lambda: ["two words", "plain"])
    offset: int = -3
    with_accuracy: bool = True
    deterministic: bool = False
    budgets: Optional[List[int]] = None
    threshold: float = 48.2


@dataclass
class ExecutionArgs:
    distance: str = "wasserstein"
    scaling_workers: int = 4
    refresh_scaling: bool = True


def _union_strategy(hint: object, allow_none: bool) -> ValueStrategy:
    members = [member for member in get_args(hint) if allow_none or member is not NONE_TYPE]
    return st.one_of([_value_strategy(member, allow_none) for member in members])


def _literal_strategy(hint: object, allow_none: bool) -> ValueStrategy:
    return st.sampled_from(get_args(hint))


def _list_item_strategy(hint: object, allow_none: bool) -> ValueStrategy:
    if hint in LIST_ITEM_STRATEGIES:
        return LIST_ITEM_STRATEGIES[hint]
    return _value_strategy(hint, allow_none)


def _list_strategy(hint: object, allow_none: bool) -> ValueStrategy:
    return st.lists(_list_item_strategy(get_args(hint)[0], allow_none), max_size=MAXIMUM_LIST_SIZE)


ORIGIN_STRATEGIES: Dict[object, Callable[[object, bool], ValueStrategy]] = {
    Union: _union_strategy,
    Literal: _literal_strategy,
    list: _list_strategy,
}


def _value_strategy(hint: object, allow_none: bool) -> ValueStrategy:
    origin_strategy = ORIGIN_STRATEGIES.get(get_origin(hint))
    if origin_strategy is None:
        return SCALAR_STRATEGIES[hint]
    return origin_strategy(hint, allow_none)


def _field_strategy(hint: object) -> ValueStrategy:
    if get_origin(hint) is not Annotated:
        return _value_strategy(hint, allow_none=True)
    value_hint, *metadata = get_args(hint)
    return _value_strategy(value_hint, allow_none=tyro.conf.DisallowNone not in metadata)


def _args_strategy(args_type: type) -> ValueStrategy:
    hints = get_type_hints(args_type, include_extras=True)
    return st.builds(args_type, **{name: _field_strategy(hint) for name, hint in hints.items()})


def _cli_modules() -> List[ModuleType]:
    names = sorted(module.name for module in pkgutil.iter_modules(cli_package.__path__))
    return [importlib.import_module(f"{cli_package.__name__}.{name}") for name in names]  # nosemgrep


def _command_args_type(module: ModuleType) -> Optional[type]:
    if not hasattr(module, "main"):
        return None
    return get_type_hints(module.main).get("args")


def _cli_commands() -> List[Tuple[str, type]]:
    commands = [(module.__name__.rsplit(".", 1)[-1], _command_args_type(module)) for module in _cli_modules()]
    return [(environment, args_type) for environment, args_type in commands if args_type is not None]


CLI_COMMANDS = _cli_commands()


def _tokens(environment: str, args: object, execution_only: Tuple[str, ...] = ()) -> List[str]:
    return shlex.split(reproduce_command(environment, args, execution_only))  # type: ignore[arg-type]


def _flags(args: object, execution_only: Tuple[str, ...] = ()) -> List[str]:
    return _tokens("probe", args, execution_only)[4:]


class TestReproduceCommand:
    def test_should_list_every_field_in_declaration_order_when_rendering_a_run(self) -> None:
        assert reproduce_command("probe", RenderedArgs()) == (
            "tox -e probe -- --config configs/base.yaml --names 'two words' plain --offset=-3 --with-accuracy "
            "--no-deterministic --budgets None --threshold 48.2"
        )

    def test_should_quote_a_value_with_a_space_as_one_shell_word_when_rendering_a_run(self) -> None:
        assert _flags(RenderedArgs(config="my configs/base.yaml"))[:2] == ["--config", "my configs/base.yaml"]

    def test_should_join_a_negative_value_to_its_flag_when_rendering_a_run(self) -> None:
        assert "--offset=-3" in _flags(RenderedArgs(offset=-3))

    def test_should_join_a_value_that_starts_with_a_dash_to_its_flag_when_rendering_a_run(self) -> None:
        assert "--config=--base.yaml" in _flags(RenderedArgs(config="--base.yaml"))

    def test_should_write_the_flag_alone_when_a_list_is_empty(self) -> None:
        assert _flags(RenderedArgs(names=[]))[2:4] == ["--names", "--offset=-3"]

    def test_should_start_with_the_tox_environment_and_the_flag_separator_when_rendering_a_run(self) -> None:
        assert _tokens("eval_suite", RenderedArgs())[:4] == ["tox", "-e", "eval_suite", "--"]

    def test_should_leave_out_the_execution_only_fields_when_rendering_a_run(self) -> None:
        flags = _flags(ExecutionArgs(), execution_only=("scaling_workers", "refresh_scaling"))

        assert flags == ["--distance", "wasserstein"]

    def test_should_parse_back_to_the_rendered_args_when_reading_the_fixed_example(self) -> None:
        args = RenderedArgs(budgets=[4000, 600], with_accuracy=False, threshold=-0.5)

        assert tyro.cli(RenderedArgs, args=_flags(args)) == args


class TestEveryCommandRoundTrip:
    def test_should_find_every_cli_command_when_listing_the_round_trip_cases(self) -> None:
        assert len(CLI_COMMANDS) == CLI_COMMAND_COUNT

    @pytest.mark.parametrize("command", CLI_COMMANDS, ids=[environment for environment, _ in CLI_COMMANDS])
    @settings(max_examples=ROUND_TRIP_EXAMPLES)
    @given(data=st.data())
    def test_should_parse_back_to_the_same_args_when_reading_a_commands_rendered_line(
        self, command: Tuple[str, type], data: st.DataObject
    ) -> None:
        environment, args_type = command
        args = data.draw(_args_strategy(args_type))

        tokens = _tokens(environment, args)

        assert (tokens[:4], tyro.cli(args_type, args=tokens[4:])) == (["tox", "-e", environment, "--"], args)
