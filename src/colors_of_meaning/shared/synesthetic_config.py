from dataclasses import dataclass
from typing import Literal, Optional
import yaml  # type: ignore
from pathlib import Path

Effort = Literal["low", "medium", "high", "xhigh", "max"]


@dataclass
class ProjectorConfig:
    embedding_dim: int = 384
    hidden_dim_1: int = 128
    hidden_dim_2: int = 64
    output_dim: int = 3
    dropout_rate: float = 0.1


@dataclass
class CodebookConfig:
    bins_per_dimension: int = 16
    num_bins: int = 4096


@dataclass
class TrainingConfig:
    batch_size: int = 32
    learning_rate: float = 0.001
    epochs: int = 100
    seed: int = 42
    device: str = "cuda"


@dataclass
class DistanceConfig:
    metric: str = "wasserstein"
    smoothing_epsilon: float = 1e-8
    sinkhorn_reg: Optional[float] = None


@dataclass
class DatasetConfig:
    name: str = "ag_news"
    train_split: str = "train"
    test_split: str = "test"
    max_samples: Optional[int] = None
    paragraphs_per_work: int = 60


@dataclass
class StructuredMapperConfig:
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 1.0
    num_clusters: int = 16
    max_chroma: float = 128.0
    sentiment_source: str = "none"
    concreteness_resource: str = "concreteness_placeholder.tsv"


@dataclass
class SupervisedMapperConfig:
    classification_weight: float = 0.1
    num_classes: int = 4


@dataclass
class CompassConfig:
    drift_threshold: float = 25.0
    min_beat_chars: int = 200
    mapper: str = "structured"
    metric: str = "exact"
    report_path: str = "reports/story_compass.md"
    figure_path: str = "reports/figures/story_compass.png"


@dataclass
class GenerationConfig:
    model: str = "claude-opus-4-8"
    effort: Effort = "high"
    outline_max_tokens: int = 4096
    prose_max_tokens: int = 16000
    num_beats: int = 8
    words_per_beat: int = 400
    retry_budget: int = 2
    drift_threshold: float = 25.0


@dataclass
class GroundingConfig:
    threshold: float = 25.0
    metric: str = "exact"
    sample_path: str = "samples/rag_grounding.yaml"
    report_path: str = "reports/grounding_audit.md"


@dataclass
class SynestheticConfig:
    projector: ProjectorConfig
    codebook: CodebookConfig
    training: TrainingConfig
    distance: DistanceConfig
    dataset: DatasetConfig
    structured_mapper: Optional[StructuredMapperConfig] = None
    supervised_mapper: Optional["SupervisedMapperConfig"] = None
    compass: Optional["CompassConfig"] = None
    generation: Optional["GenerationConfig"] = None
    grounding: Optional["GroundingConfig"] = None

    def __post_init__(self) -> None:
        self._apply_mapper_defaults()
        self._apply_feature_defaults()

    def _apply_mapper_defaults(self) -> None:
        if self.structured_mapper is None:
            self.structured_mapper = StructuredMapperConfig()
        if self.supervised_mapper is None:
            self.supervised_mapper = SupervisedMapperConfig()

    def _apply_feature_defaults(self) -> None:
        if self.compass is None:
            self.compass = CompassConfig()
        if self.generation is None:
            self.generation = GenerationConfig()
        if self.grounding is None:
            self.grounding = GroundingConfig()

    @classmethod
    def from_yaml(cls, path: str) -> "SynestheticConfig":
        with open(path, "r") as f:
            config_dict = yaml.safe_load(f)

        supervised_raw = config_dict.get("supervised_mapper", {})
        supervised_mapper = SupervisedMapperConfig(**supervised_raw) if supervised_raw else None

        return cls(
            projector=ProjectorConfig(**config_dict.get("projector", {})),
            codebook=CodebookConfig(**config_dict.get("codebook", {})),
            training=TrainingConfig(**config_dict.get("training", {})),
            distance=DistanceConfig(**config_dict.get("distance", {})),
            dataset=DatasetConfig(**config_dict.get("dataset", {})),
            structured_mapper=StructuredMapperConfig(**config_dict.get("structured_mapper", {})),
            supervised_mapper=supervised_mapper,
            compass=CompassConfig(**config_dict.get("compass", {})),
            generation=GenerationConfig(**config_dict.get("generation", {})),
            grounding=GroundingConfig(**config_dict.get("grounding", {})),
        )

    def to_yaml(self, path: str) -> None:
        config_dict = {
            "projector": self.projector.__dict__,
            "codebook": self.codebook.__dict__,
            "training": self.training.__dict__,
            "distance": self.distance.__dict__,
            "dataset": self.dataset.__dict__,
            "structured_mapper": self.structured_mapper.__dict__,
            "supervised_mapper": self.supervised_mapper.__dict__,
            "compass": self.compass.__dict__,
            "generation": self.generation.__dict__,
            "grounding": self.grounding.__dict__,
        }

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(config_dict, f, default_flow_style=False)
