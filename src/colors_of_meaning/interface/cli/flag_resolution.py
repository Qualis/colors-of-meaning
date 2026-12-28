from dataclasses import Field, dataclass, fields, replace
from typing import (
    Annotated,
    Any,
    ClassVar,
    Dict,
    FrozenSet,
    Generic,
    Literal,
    Optional,
    Protocol,
    Tuple,
    TypeVar,
    Union,
    get_type_hints,
)

import tyro

from colors_of_meaning.shared.synesthetic_config import (
    CONFIG_SECTIONS,
    ExperimentConfigurationError,
    SynestheticConfig,
)

ALL_SAMPLES = "all"
FROM_CONFIG_HELP = "(default: from --config)"

FlagValue = TypeVar("FlagValue")


@dataclass(frozen=True)
class ConfigPath:
    path: str
    fill_only: bool = False


@dataclass(frozen=True)
class WholeSplitSpelling:
    text: str


FromConfig = Annotated[
    Optional[FlagValue],
    tyro.conf.DisallowNone,
    tyro.conf.arg(help_behavior_hint=FROM_CONFIG_HELP),
]
SampleCap = Annotated[
    Union[int, Literal["all"], None],
    tyro.conf.DisallowNone,
    tyro.conf.arg(help_behavior_hint=FROM_CONFIG_HELP),
    WholeSplitSpelling(ALL_SAMPLES),
]


class DataclassArgs(Protocol):
    __dataclass_fields__: ClassVar[Dict[str, Field[Any]]]


ParsedArgs = TypeVar("ParsedArgs", bound=DataclassArgs)


@dataclass(frozen=True)
class ResolvedRun(Generic[ParsedArgs]):
    config: SynestheticConfig
    args: ParsedArgs


@dataclass(frozen=True)
class ConfigBinding:
    flag: str
    marker: ConfigPath
    whole_split_spelling: Optional[str]

    def config_value(self, flag_value: object) -> object:
        if self.whole_split_spelling is not None and flag_value == self.whole_split_spelling:
            return None
        return flag_value

    def flag_value(self, config_value: object) -> object:
        if self.whole_split_spelling is not None and config_value is None:
            return self.whole_split_spelling
        return config_value


SCHEMA_PATHS: FrozenSet[str] = frozenset(
    f"{section_name}.{section_field.name}"
    for section_name, section_type in CONFIG_SECTIONS.items()
    for section_field in fields(section_type)
)


def flag_name(field_name: str) -> str:
    return "--" + field_name.replace("_", "-")


def _metadata(hint: object) -> Tuple[object, ...]:
    return tuple(getattr(hint, "__metadata__", ()))


def _first_of(kind: type, metadata: Tuple[object, ...]) -> Optional[Any]:
    return next((entry for entry in metadata if isinstance(entry, kind)), None)


def _binding(field_name: str, hint: object) -> Optional[ConfigBinding]:
    metadata = _metadata(hint)
    marker = _first_of(ConfigPath, metadata)
    if marker is None:
        return None
    spelling = _first_of(WholeSplitSpelling, metadata)
    return ConfigBinding(flag_name(field_name), marker, None if spelling is None else spelling.text)


def _bindings(args_type: type) -> Dict[str, ConfigBinding]:
    hints = get_type_hints(args_type, include_extras=True)
    bindings = {field_name: _binding(field_name, hint) for field_name, hint in hints.items()}
    return {field_name: binding for field_name, binding in bindings.items() if binding is not None}


def config_paths(args_type: type) -> Dict[str, ConfigPath]:
    return {field_name: binding.marker for field_name, binding in _bindings(args_type).items()}


def _reject_unknown_path(binding: ConfigBinding) -> None:
    if binding.marker.path not in SCHEMA_PATHS:
        raise ExperimentConfigurationError(f"{binding.flag}: {binding.marker.path}: unknown config path")


def _configured_value(config: SynestheticConfig, path: str) -> object:
    section_name, _, field_name = path.partition(".")
    return getattr(getattr(config, section_name), field_name)


def _rule_violation(error: ExperimentConfigurationError, binding: ConfigBinding) -> str:
    return str(error).removeprefix(f"{binding.marker.path}: ")


def _apply_given_flag(config: SynestheticConfig, binding: ConfigBinding, given: object) -> SynestheticConfig:
    if given is None or binding.marker.fill_only:
        return config
    try:
        return config.with_overrides({binding.marker.path: binding.config_value(given)})
    except ExperimentConfigurationError as error:
        raise ExperimentConfigurationError(f"{binding.flag}: {_rule_violation(error, binding)}") from None


def _filled_flag(config: SynestheticConfig, binding: ConfigBinding, given: object) -> object:
    configured = _configured_value(config, binding.marker.path)
    if not binding.marker.fill_only:
        return binding.flag_value(configured)
    return [configured] if given is None else given


def resolve_flags(args: ParsedArgs, config: SynestheticConfig) -> ResolvedRun[ParsedArgs]:
    bindings = _bindings(type(args))
    for binding in bindings.values():
        _reject_unknown_path(binding)
    effective = config
    for field_name, binding in bindings.items():
        effective = _apply_given_flag(effective, binding, getattr(args, field_name))
    filled_flags = {
        field_name: _filled_flag(effective, binding, getattr(args, field_name))
        for field_name, binding in bindings.items()
    }
    return ResolvedRun(config=effective, args=replace(args, **filled_flags))


def filled(value: Optional[FlagValue]) -> FlagValue:
    if value is None:
        raise ValueError("a config-backed flag was read before resolve_flags filled it")
    return value
