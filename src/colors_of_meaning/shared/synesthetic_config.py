import math
from dataclasses import Field, asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Callable, ClassVar, Dict, List, Literal, Mapping, Optional, Set, Tuple, Type, TypeVar, get_args

import yaml  # type: ignore

DistanceMetric = Literal["wasserstein", "sinkhorn", "jensen_shannon", "cosine"]
DatasetName = Literal["ag_news", "imdb", "newsgroups"]
MapperType = Literal["unconstrained", "structured", "supervised"]
SentimentSource = Literal["none", "labels"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]

SEED_LIMIT = 2**32
MERGE_KEY_TAG = "tag:yaml.org,2002:merge"
FIELD_RULE = "rule"

FieldRule = Callable[[object], object]
Number = TypeVar("Number", int, float)
Default = TypeVar("Default")


class ExperimentConfigurationError(RuntimeError):
    pass


def _integer(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("must be an integer")
    return value


def _finite_number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError("must be finite") from None
    if not math.isfinite(number):
        raise ValueError("must be finite")
    return number


def _bounded(read: Callable[[object], Number], holds: Callable[[Number], bool], requirement: str) -> FieldRule:
    def check(value: object) -> object:
        number = read(value)
        if not holds(number):
            raise ValueError(f"must be {requirement}")
        return number

    return check


def _optional(rule: FieldRule) -> FieldRule:
    def check(value: object) -> object:
        return None if value is None else rule(value)

    return check


def _one_of(vocabulary: object) -> FieldRule:
    choices: Tuple[str, ...] = get_args(vocabulary)

    def check(value: object) -> object:
        if value not in choices:
            raise ValueError(f"must be one of {', '.join(choices)}")
        return value

    return check


def _text(value: object) -> object:
    if not isinstance(value, str):
        raise ValueError("must be a string")
    return value


POSITIVE_INTEGER = _bounded(_integer, lambda number: number > 0, "positive")
INTEGER_FROM_TWO = _bounded(_integer, lambda number: number >= 2, "at least 2")
NON_NEGATIVE_INTEGER = _bounded(_integer, lambda number: number >= 0, "at least 0")
SEED = _bounded(_integer, lambda number: 0 <= number < SEED_LIMIT, "in [0, 2**32)")
POSITIVE_NUMBER = _bounded(_finite_number, lambda number: number > 0, "positive")
NON_NEGATIVE_NUMBER = _bounded(_finite_number, lambda number: number >= 0, "at least 0")
FRACTION_BELOW_ONE = _bounded(_finite_number, lambda number: 0 <= number < 1, "in [0, 1)")


def _checked(default: Default, rule: FieldRule) -> Default:
    return field(default=default, metadata={FIELD_RULE: rule})


@dataclass(frozen=True)
class ConfigSection:
    section_name: ClassVar[str]

    def __post_init__(self) -> None:
        for section_field in fields(self):
            self._apply_rule(section_field)
        self._check_consistency()

    def _apply_rule(self, section_field: Field[object]) -> None:
        value = getattr(self, section_field.name)
        try:
            object.__setattr__(self, section_field.name, section_field.metadata[FIELD_RULE](value))
        except ValueError as reason:
            key = f"{self.section_name}.{section_field.name}"
            raise ExperimentConfigurationError(f"{key}: {reason} (got {value!r})") from None

    def _check_consistency(self) -> None:
        return None


@dataclass(frozen=True)
class ProjectorConfig(ConfigSection):
    section_name: ClassVar[str] = "projector"
    embedding_dim: int = _checked(384, POSITIVE_INTEGER)
    hidden_dim_1: int = _checked(128, POSITIVE_INTEGER)
    hidden_dim_2: int = _checked(64, POSITIVE_INTEGER)
    dropout_rate: float = _checked(0.1, FRACTION_BELOW_ONE)


@dataclass(frozen=True)
class CodebookConfig(ConfigSection):
    section_name: ClassVar[str] = "codebook"
    bins_per_dimension: int = _checked(16, INTEGER_FROM_TWO)
    num_bins: int = _checked(4096, POSITIVE_INTEGER)

    def _check_consistency(self) -> None:
        expected_bins = self.bins_per_dimension**3
        if self.num_bins != expected_bins:
            raise ExperimentConfigurationError(
                f"codebook.num_bins: must be bins_per_dimension cubed ({expected_bins}) (got {self.num_bins!r})"
            )


@dataclass(frozen=True)
class TrainingConfig(ConfigSection):
    section_name: ClassVar[str] = "training"
    batch_size: int = _checked(32, POSITIVE_INTEGER)
    learning_rate: float = _checked(0.001, POSITIVE_NUMBER)
    epochs: int = _checked(100, POSITIVE_INTEGER)
    seed: int = _checked(42, SEED)
    device: str = _checked("cpu", _text)


@dataclass(frozen=True)
class DistanceConfig(ConfigSection):
    section_name: ClassVar[str] = "distance"
    metric: DistanceMetric = _checked("wasserstein", _one_of(DistanceMetric))
    smoothing_epsilon: float = _checked(1e-8, POSITIVE_NUMBER)
    sinkhorn_reg: Optional[float] = _checked(None, _optional(POSITIVE_NUMBER))


@dataclass(frozen=True)
class DatasetConfig(ConfigSection):
    section_name: ClassVar[str] = "dataset"
    name: DatasetName = _checked("ag_news", _one_of(DatasetName))
    train_split: str = _checked("train", _text)
    test_split: str = _checked("test", _text)
    max_samples: Optional[int] = _checked(None, _optional(POSITIVE_INTEGER))
    paragraphs_per_work: int = _checked(60, POSITIVE_INTEGER)


@dataclass(frozen=True)
class StructuredMapperConfig(ConfigSection):
    section_name: ClassVar[str] = "structured_mapper"
    alpha: float = _checked(1.0, NON_NEGATIVE_NUMBER)
    beta: float = _checked(1.0, NON_NEGATIVE_NUMBER)
    gamma: float = _checked(1.0, NON_NEGATIVE_NUMBER)
    num_clusters: int = _checked(16, INTEGER_FROM_TWO)
    max_chroma: float = _checked(128.0, POSITIVE_NUMBER)
    sentiment_source: SentimentSource = _checked("none", _one_of(SentimentSource))
    concreteness_resource: str = _checked("concreteness_placeholder.tsv", _text)


@dataclass(frozen=True)
class SupervisedMapperConfig(ConfigSection):
    section_name: ClassVar[str] = "supervised_mapper"
    classification_weight: float = _checked(0.1, NON_NEGATIVE_NUMBER)
    num_classes: int = _checked(4, INTEGER_FROM_TWO)


@dataclass(frozen=True)
class CompassConfig(ConfigSection):
    section_name: ClassVar[str] = "compass"
    drift_threshold: float = _checked(25.0, NON_NEGATIVE_NUMBER)
    min_beat_chars: int = _checked(200, NON_NEGATIVE_INTEGER)
    report_path: str = _checked("reports/story_compass.md", _text)
    figure_path: str = _checked("reports/figures/story_compass.png", _text)


@dataclass(frozen=True)
class GenerationConfig(ConfigSection):
    section_name: ClassVar[str] = "generation"
    model: str = _checked("claude-opus-4-8", _text)
    effort: Effort = _checked("high", _one_of(Effort))
    outline_max_tokens: int = _checked(16000, POSITIVE_INTEGER)
    prose_max_tokens: int = _checked(16000, POSITIVE_INTEGER)
    num_beats: int = _checked(8, POSITIVE_INTEGER)
    words_per_beat: int = _checked(400, POSITIVE_INTEGER)
    retry_budget: int = _checked(2, NON_NEGATIVE_INTEGER)
    drift_threshold: float = _checked(25.0, NON_NEGATIVE_NUMBER)


@dataclass(frozen=True)
class GroundingConfig(ConfigSection):
    section_name: ClassVar[str] = "grounding"
    threshold: float = _checked(25.0, NON_NEGATIVE_NUMBER)
    sample_path: str = _checked("samples/rag_grounding.yaml", _text)
    report_path: str = _checked("reports/grounding_audit.md", _text)


CONFIG_SECTIONS: Mapping[str, Type[ConfigSection]] = {
    section_type.section_name: section_type
    for section_type in (
        ProjectorConfig,
        CodebookConfig,
        TrainingConfig,
        DistanceConfig,
        DatasetConfig,
        StructuredMapperConfig,
        SupervisedMapperConfig,
        CompassConfig,
        GenerationConfig,
        GroundingConfig,
    )
}


def _field_names(section_type: Type[ConfigSection]) -> Set[str]:
    return {section_field.name for section_field in fields(section_type)}


def _read_text(path: str) -> str:
    try:
        return Path(path).read_bytes().decode("utf-8")
    except UnicodeDecodeError as error:
        raise ExperimentConfigurationError(f"{path}: not valid UTF-8: {error}") from error


def _check_mapping_keys(node: yaml.MappingNode, prefix: str, path: str) -> None:
    seen: Set[Tuple[str, str]] = set()
    for key_node, _ in node.value:
        key = f"{prefix}{key_node.value}"
        if key_node.tag == MERGE_KEY_TAG:
            raise ExperimentConfigurationError(f"{path}: {key}: merge keys are not supported")
        if (key_node.tag, str(key_node.value)) in seen:
            raise ExperimentConfigurationError(f"{path}: {key}: duplicate key")
        seen.add((key_node.tag, str(key_node.value)))


def _reject_ambiguous_keys(root: object, path: str) -> None:
    if not isinstance(root, yaml.MappingNode):
        return
    _check_mapping_keys(root, "", path)
    for key_node, value_node in root.value:
        if isinstance(value_node, yaml.MappingNode):
            _check_mapping_keys(value_node, f"{key_node.value}.", path)


def _parse_yaml(text: str, path: str) -> object:
    try:
        _reject_ambiguous_keys(yaml.compose(text, Loader=yaml.SafeLoader), path)
        return yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ExperimentConfigurationError(f"{path}: malformed YAML: {error}") from error


def _read_document(path: str) -> Dict[object, object]:
    document = _parse_yaml(_read_text(path), path)
    if document is None:
        raise ExperimentConfigurationError(f"{path}: the file is empty")
    if not isinstance(document, dict):
        raise ExperimentConfigurationError(
            f"{path}: the document must be a mapping of sections (got {type(document).__name__})"
        )
    return document


def _section_type(name: object, path: str) -> Type[ConfigSection]:
    if not isinstance(name, str) or name not in CONFIG_SECTIONS:
        raise ExperimentConfigurationError(f"{path}: {name}: unknown section (known: {', '.join(CONFIG_SECTIONS)})")
    return CONFIG_SECTIONS[name]


def _unknown_keys(settings: Dict[object, object], section_type: Type[ConfigSection]) -> List[object]:
    return [key for key in settings if key not in _field_names(section_type)]


def _section_settings(name: object, settings: object, path: str) -> Dict[object, object]:
    section_type = _section_type(name, path)
    if not isinstance(settings, dict):
        raise ExperimentConfigurationError(f"{path}: {name}: must be a mapping of settings (got {settings!r})")
    unknown_keys = _unknown_keys(settings, section_type)
    if unknown_keys:
        raise ExperimentConfigurationError(f"{path}: {name}.{unknown_keys[0]}: unknown key")
    return settings


def _read_settings(path: str) -> Dict[str, object]:
    return {
        f"{name}.{key}": value
        for name, settings in _read_document(path).items()
        for key, value in _section_settings(name, settings, path).items()
    }


def _override_target(override_path: str) -> Tuple[str, str]:
    section_name, _, field_name = override_path.partition(".")
    section_type = CONFIG_SECTIONS.get(section_name)
    if section_type is None or field_name not in _field_names(section_type):
        raise ExperimentConfigurationError(f"{override_path}: unknown config path")
    return section_name, field_name


@dataclass(frozen=True)
class SynestheticConfig:
    projector: ProjectorConfig = field(default_factory=ProjectorConfig)
    codebook: CodebookConfig = field(default_factory=CodebookConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    distance: DistanceConfig = field(default_factory=DistanceConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    structured_mapper: StructuredMapperConfig = field(default_factory=StructuredMapperConfig)
    supervised_mapper: SupervisedMapperConfig = field(default_factory=SupervisedMapperConfig)
    compass: CompassConfig = field(default_factory=CompassConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    grounding: GroundingConfig = field(default_factory=GroundingConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "SynestheticConfig":
        settings = _read_settings(path)
        try:
            return cls().with_overrides(settings)
        except ExperimentConfigurationError as error:
            raise ExperimentConfigurationError(f"{path}: {error}") from error

    def with_overrides(self, overrides: Mapping[str, object]) -> "SynestheticConfig":
        changes: Dict[str, Dict[str, object]] = {}
        for override_path, value in overrides.items():
            section_name, field_name = _override_target(override_path)
            changes.setdefault(section_name, {})[field_name] = value
        sections = {name: replace(getattr(self, name), **values) for name, values in changes.items()}
        return replace(self, **sections)

    def to_yaml(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(asdict(self), f, default_flow_style=False)
