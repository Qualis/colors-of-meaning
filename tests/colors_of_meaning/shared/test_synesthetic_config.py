from operator import attrgetter
from pathlib import Path
from typing import Any, Dict, Set, Tuple

import pytest
import yaml  # type: ignore

from colors_of_meaning.resources import get_resource_path
from colors_of_meaning.shared.synesthetic_config import (
    SynestheticConfig,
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


def _create_test_yaml_content() -> str:
    return """
projector:
  embedding_dim: 512
  hidden_dim_1: 256
  hidden_dim_2: 128
  output_dim: 4
  dropout_rate: 0.2

codebook:
  bins_per_dimension: 8
  num_bins: 512

training:
  batch_size: 64
  learning_rate: 0.002
  epochs: 50
  seed: 123
  device: cpu

distance:
  metric: jensen_shannon
  smoothing_epsilon: 1e-6

dataset:
  name: custom_dataset
  train_split: fit
  test_split: holdout
  max_samples: 1000

structured_mapper:
  alpha: 2.0
  beta: 0.5
  gamma: 1.5
  num_clusters: 32
  max_chroma: 100.0
"""


YAML_FIXTURE_SETTINGS = [
    ("projector.embedding_dim", 512),
    ("projector.hidden_dim_1", 256),
    ("projector.hidden_dim_2", 128),
    ("projector.output_dim", 4),
    ("projector.dropout_rate", 0.2),
    ("codebook.bins_per_dimension", 8),
    ("codebook.num_bins", 512),
    ("training.batch_size", 64),
    ("training.learning_rate", 0.002),
    ("training.epochs", 50),
    ("training.seed", 123),
    ("training.device", "cpu"),
    ("distance.metric", "jensen_shannon"),
    ("dataset.name", "custom_dataset"),
    ("dataset.train_split", "fit"),
    ("dataset.test_split", "holdout"),
    ("dataset.max_samples", 1000),
]


class TestSynestheticConfig:
    @pytest.mark.parametrize(
        ("setting", "expected"), YAML_FIXTURE_SETTINGS, ids=[row[0] for row in YAML_FIXTURE_SETTINGS]
    )
    def test_should_read_each_setting_when_created_from_yaml(self, tmp_path: Path, setting: str, expected: Any) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(_create_test_yaml_content())

        config = SynestheticConfig.from_yaml(str(config_path))

        assert attrgetter(setting)(config) == expected

    def test_should_reload_an_equal_config_when_saved_to_yaml(self, tmp_path: Path) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(embedding_dim=256, hidden_dim_1=96, hidden_dim_2=48, dropout_rate=0.25),
            codebook=CodebookConfig(bins_per_dimension=8, num_bins=512),
            training=TrainingConfig(batch_size=16, learning_rate=0.005, epochs=50, seed=7, device="cpu"),
            distance=DistanceConfig(metric="jensen_shannon", smoothing_epsilon=1e-6, sinkhorn_reg=0.05),
            dataset=DatasetConfig(name="test_dataset", max_samples=250, paragraphs_per_work=30),
            structured_mapper=StructuredMapperConfig(alpha=2.0, num_clusters=8, sentiment_source="labels"),
            supervised_mapper=SupervisedMapperConfig(classification_weight=0.3, num_classes=8),
            compass=CompassConfig(drift_threshold=9.0, mapper="plain"),
            generation=GenerationConfig(effort="max", retry_budget=5),
            grounding=GroundingConfig(threshold=6.0, metric="jensen_shannon"),
        )
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        assert SynestheticConfig.from_yaml(str(config_path)) == config

    def test_should_equal_the_default_config_when_the_yaml_is_empty(self, tmp_path: Path) -> None:
        config_path = tmp_path / "minimal.yaml"
        config_path.write_text("{}")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config == SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
        )

    def test_should_create_parent_directories_when_saving(self, tmp_path: Path) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
        )
        config_path = tmp_path / "nested" / "dir" / "config.yaml"

        config.to_yaml(str(config_path))

        assert config_path.exists()

    def test_should_load_structured_mapper_config_from_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(_create_test_yaml_content())

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.structured_mapper.alpha == 2.0
        assert config.structured_mapper.beta == 0.5

    def test_should_load_structured_mapper_num_clusters(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(_create_test_yaml_content())

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.structured_mapper.num_clusters == 32
        assert config.structured_mapper.max_chroma == 100.0

    def test_should_default_structured_mapper_when_missing(self, tmp_path: Path) -> None:
        config_path = tmp_path / "minimal.yaml"
        config_path.write_text("{}")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.structured_mapper.alpha == 1.0
        assert config.structured_mapper.num_clusters == 16

    def test_should_save_structured_mapper_to_yaml(self, tmp_path: Path) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
            structured_mapper=StructuredMapperConfig(alpha=3.0),
        )
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        loaded = SynestheticConfig.from_yaml(str(config_path))
        assert loaded.structured_mapper.alpha == 3.0

    def test_should_default_structured_mapper_in_post_init(self) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
        )

        assert isinstance(config.structured_mapper, StructuredMapperConfig)

    def test_should_read_sinkhorn_reg_when_present_in_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text("distance:\n  metric: wasserstein\n  sinkhorn_reg: 0.05\n")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.distance.sinkhorn_reg == 0.05

    def test_should_round_trip_sinkhorn_reg_through_yaml(self, tmp_path: Path) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(sinkhorn_reg=0.01),
            dataset=DatasetConfig(),
        )
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        assert SynestheticConfig.from_yaml(str(config_path)).distance.sinkhorn_reg == 0.01

    def test_should_round_trip_sentiment_source_when_serialising_structured_config(self, tmp_path: Path) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
            structured_mapper=StructuredMapperConfig(sentiment_source="labels"),
        )
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        assert SynestheticConfig.from_yaml(str(config_path)).structured_mapper.sentiment_source == "labels"

    def test_should_round_trip_concreteness_resource_when_serialising_structured_config(self, tmp_path: Path) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
            structured_mapper=StructuredMapperConfig(concreteness_resource="custom_norms.tsv"),
        )
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        assert (
            SynestheticConfig.from_yaml(str(config_path)).structured_mapper.concreteness_resource == "custom_norms.tsv"
        )

    def test_should_default_structured_config_to_neutral_sentiment_when_unspecified(self, tmp_path: Path) -> None:
        config_path = tmp_path / "minimal.yaml"
        config_path.write_text("{}")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.structured_mapper.sentiment_source == "none"


PROJECTOR_DEFAULTS = [
    ("embedding_dim", 384),
    ("hidden_dim_1", 128),
    ("hidden_dim_2", 64),
    ("output_dim", 3),
    ("dropout_rate", 0.1),
]
TRAINING_DEFAULTS = [
    ("batch_size", 32),
    ("learning_rate", 0.001),
    ("epochs", 100),
    ("seed", 42),
    ("device", "cuda"),
]
DATASET_DEFAULTS = [
    ("name", "ag_news"),
    ("train_split", "train"),
    ("test_split", "test"),
    ("max_samples", None),
    ("paragraphs_per_work", 60),
]


class TestProjectorConfig:
    @pytest.mark.parametrize(("setting", "expected"), PROJECTOR_DEFAULTS, ids=[row[0] for row in PROJECTOR_DEFAULTS])
    def test_should_default_each_projector_setting_when_constructed_without_arguments(
        self, setting: str, expected: Any
    ) -> None:
        assert getattr(ProjectorConfig(), setting) == expected


class TestCodebookConfig:
    def test_should_have_default_values(self) -> None:
        config = CodebookConfig()

        assert config.bins_per_dimension == 16
        assert config.num_bins == 4096


class TestTrainingConfig:
    @pytest.mark.parametrize(("setting", "expected"), TRAINING_DEFAULTS, ids=[row[0] for row in TRAINING_DEFAULTS])
    def test_should_default_each_training_setting_when_constructed_without_arguments(
        self, setting: str, expected: Any
    ) -> None:
        assert getattr(TrainingConfig(), setting) == expected


class TestDistanceConfig:
    def test_should_have_default_values(self) -> None:
        config = DistanceConfig()

        assert config.metric == "wasserstein"
        assert config.smoothing_epsilon == 1e-8

    def test_should_default_sinkhorn_reg_to_none_when_not_provided(self) -> None:
        config = DistanceConfig()

        assert config.sinkhorn_reg is None


class TestDatasetConfig:
    @pytest.mark.parametrize(("setting", "expected"), DATASET_DEFAULTS, ids=[row[0] for row in DATASET_DEFAULTS])
    def test_should_default_each_dataset_setting_when_constructed_without_arguments(
        self, setting: str, expected: Any
    ) -> None:
        assert getattr(DatasetConfig(), setting) == expected


class TestStructuredMapperConfig:
    def test_should_have_default_values(self) -> None:
        config = StructuredMapperConfig()

        assert config.alpha == 1.0
        assert config.beta == 1.0

    def test_should_have_default_gamma_and_clusters(self) -> None:
        config = StructuredMapperConfig()

        assert config.gamma == 1.0
        assert config.num_clusters == 16

    def test_should_have_default_max_chroma(self) -> None:
        config = StructuredMapperConfig()

        assert config.max_chroma == 128.0

    def test_should_default_sentiment_source_to_none(self) -> None:
        config = StructuredMapperConfig()

        assert config.sentiment_source == "none"

    def test_should_default_concreteness_resource(self) -> None:
        config = StructuredMapperConfig()

        assert config.concreteness_resource == "concreteness_placeholder.tsv"


class TestSupervisedMapperConfig:
    def test_should_have_default_classification_weight(self) -> None:
        config = SupervisedMapperConfig()

        assert config.classification_weight == 0.1

    def test_should_have_default_num_classes(self) -> None:
        config = SupervisedMapperConfig()

        assert config.num_classes == 4

    def test_should_accept_custom_values(self) -> None:
        config = SupervisedMapperConfig(classification_weight=0.5, num_classes=10)

        assert config.classification_weight == 0.5
        assert config.num_classes == 10


class TestSupervisedMapperInSynestheticConfig:
    def test_should_default_supervised_mapper_in_post_init(self) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
        )

        assert isinstance(config.supervised_mapper, SupervisedMapperConfig)

    def test_should_load_supervised_mapper_from_yaml(self, tmp_path: Path) -> None:
        yaml_content = (
            _create_test_yaml_content()
            + """
supervised_mapper:
  classification_weight: 0.5
  num_classes: 10
"""
        )
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml_content)

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.supervised_mapper.classification_weight == 0.5
        assert config.supervised_mapper.num_classes == 10

    def test_should_default_supervised_mapper_when_missing_from_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "minimal.yaml"
        config_path.write_text("{}")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.supervised_mapper.classification_weight == 0.1
        assert config.supervised_mapper.num_classes == 4

    def test_should_save_supervised_mapper_to_yaml(self, tmp_path: Path) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
            supervised_mapper=SupervisedMapperConfig(classification_weight=0.3, num_classes=8),
        )
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        loaded = SynestheticConfig.from_yaml(str(config_path))
        assert loaded.supervised_mapper.classification_weight == 0.3
        assert loaded.supervised_mapper.num_classes == 8


class TestCompassConfig:
    def test_should_default_drift_threshold(self) -> None:
        config = CompassConfig()

        assert config.drift_threshold == 25.0

    def test_should_default_min_beat_chars(self) -> None:
        config = CompassConfig()

        assert config.min_beat_chars == 200

    def test_should_default_mapper_to_structured(self) -> None:
        config = CompassConfig()

        assert config.mapper == "structured"

    def test_should_default_metric_to_exact_when_no_metric_is_given(self) -> None:
        config = CompassConfig()

        assert config.metric == "exact"

    def test_should_default_report_and_figure_paths(self) -> None:
        config = CompassConfig()

        assert config.report_path == "reports/story_compass.md"
        assert config.figure_path == "reports/figures/story_compass.png"


class TestCompassInSynestheticConfig:
    def test_should_default_compass_in_post_init(self) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
        )

        assert isinstance(config.compass, CompassConfig)

    def test_should_default_compass_when_missing_from_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "minimal.yaml"
        config_path.write_text("{}")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.compass.drift_threshold == 25.0

    def test_should_load_compass_from_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text("compass:\n  drift_threshold: 12.5\n  metric: jensen_shannon\n")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.compass.drift_threshold == 12.5
        assert config.compass.metric == "jensen_shannon"

    def test_should_round_trip_compass_through_yaml(self, tmp_path: Path) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
            compass=CompassConfig(drift_threshold=9.0, mapper="plain"),
        )
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        loaded = SynestheticConfig.from_yaml(str(config_path))
        assert loaded.compass.drift_threshold == 9.0
        assert loaded.compass.mapper == "plain"


class TestGenerationConfig:
    def test_should_default_model_to_opus(self) -> None:
        config = GenerationConfig()

        assert config.model == "claude-opus-4-8"

    def test_should_default_effort_to_high(self) -> None:
        config = GenerationConfig()

        assert config.effort == "high"

    def test_should_default_retry_budget(self) -> None:
        config = GenerationConfig()

        assert config.retry_budget == 2

    def test_should_default_drift_threshold(self) -> None:
        config = GenerationConfig()

        assert config.drift_threshold == 25.0

    def test_should_default_prose_max_tokens(self) -> None:
        config = GenerationConfig()

        assert config.prose_max_tokens == 16000


class TestGenerationInSynestheticConfig:
    def test_should_default_generation_in_post_init(self) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
        )

        assert isinstance(config.generation, GenerationConfig)

    def test_should_default_generation_when_missing_from_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "minimal.yaml"
        config_path.write_text("{}")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.generation.model == "claude-opus-4-8"

    def test_should_load_generation_from_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text("generation:\n  num_beats: 12\n  effort: max\n")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.generation.num_beats == 12
        assert config.generation.effort == "max"

    def test_should_round_trip_generation_through_yaml(self, tmp_path: Path) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
            generation=GenerationConfig(retry_budget=5, words_per_beat=750),
        )
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        loaded = SynestheticConfig.from_yaml(str(config_path))
        assert loaded.generation.retry_budget == 5
        assert loaded.generation.words_per_beat == 750


class TestGroundingConfig:
    def test_should_default_threshold(self) -> None:
        config = GroundingConfig()

        assert config.threshold == 25.0

    def test_should_default_metric_to_exact_when_no_metric_is_given(self) -> None:
        config = GroundingConfig()

        assert config.metric == "exact"

    def test_should_default_sample_and_report_paths(self) -> None:
        config = GroundingConfig()

        assert config.sample_path == "samples/rag_grounding.yaml"
        assert config.report_path == "reports/grounding_audit.md"


class TestGroundingInSynestheticConfig:
    def test_should_default_grounding_in_post_init(self) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
        )

        assert isinstance(config.grounding, GroundingConfig)

    def test_should_default_grounding_when_missing_from_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "minimal.yaml"
        config_path.write_text("{}")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.grounding.threshold == 25.0

    def test_should_load_grounding_from_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text("grounding:\n  threshold: 8.5\n  metric: jensen_shannon\n")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.grounding.threshold == 8.5
        assert config.grounding.metric == "jensen_shannon"

    def test_should_round_trip_grounding_through_yaml(self, tmp_path: Path) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
            grounding=GroundingConfig(threshold=6.0, metric="jensen_shannon"),
        )
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        loaded = SynestheticConfig.from_yaml(str(config_path))
        assert loaded.grounding.threshold == 6.0
        assert loaded.grounding.metric == "jensen_shannon"


CONFIGS_DIR = Path(__file__).resolve().parents[3] / "configs"
BASE_CONFIG_SETTINGS = [
    ("projector.embedding_dim", 384),
    ("dataset.name", "ag_news"),
    ("dataset.max_samples", 12000),
]


class TestConfigFileBackCompat:
    @pytest.mark.parametrize(
        ("setting", "expected"), BASE_CONFIG_SETTINGS, ids=[row[0] for row in BASE_CONFIG_SETTINGS]
    )
    def test_should_parse_each_base_config_setting_unchanged_when_loaded_from_yaml(
        self, setting: str, expected: Any
    ) -> None:
        config = SynestheticConfig.from_yaml(str(CONFIGS_DIR / "base.yaml"))

        assert attrgetter(setting)(config) == expected

    def test_should_parse_structured_config_unchanged_when_loaded_from_yaml(self) -> None:
        config = SynestheticConfig.from_yaml(str(CONFIGS_DIR / "structured.yaml"))

        assert config.structured_mapper.num_clusters == 16
        assert config.structured_mapper.max_chroma == 128.0

    def test_should_parse_supervised_config_unchanged_when_loaded_from_yaml(self) -> None:
        config = SynestheticConfig.from_yaml(str(CONFIGS_DIR / "supervised.yaml"))

        assert config.supervised_mapper.classification_weight == 0.1
        assert config.supervised_mapper.num_classes == 4

    def test_should_compare_by_exact_wasserstein_when_agnews_full_config_is_loaded(self) -> None:
        config = SynestheticConfig.from_yaml(str(CONFIGS_DIR / "agnews_full.yaml"))

        assert config.distance.metric == "wasserstein"

    def test_should_compare_by_exact_wasserstein_when_imdb_run_config_is_loaded(self) -> None:
        config = SynestheticConfig.from_yaml(str(CONFIGS_DIR / "imdb_run.yaml"))

        assert config.distance.metric == "wasserstein"

    def test_should_compare_by_exact_wasserstein_when_newsgroups_run_config_is_loaded(self) -> None:
        config = SynestheticConfig.from_yaml(str(CONFIGS_DIR / "newsgroups_run.yaml"))

        assert config.distance.metric == "wasserstein"


README_PATH = Path(__file__).resolve().parents[3] / "README.MD"


class TestDocsConsistency:
    def test_should_document_the_configured_embedding_dim_when_reading_readme(self) -> None:
        readme_text = README_PATH.read_text()

        assert str(ProjectorConfig().embedding_dim) in readme_text

    def test_should_document_the_exact_compression_ratio_when_reading_readme(self) -> None:
        readme_text = README_PATH.read_text()

        assert "1024:1" in readme_text


REPOSITORY_CONFIGS_DIR = Path(__file__).resolve().parents[3] / "configs"
SENTIMENT_INTERPRETABILITY_CONFIG = REPOSITORY_CONFIGS_DIR / "interpretability.yaml"
TOPIC_INTERPRETABILITY_CONFIGS = [
    REPOSITORY_CONFIGS_DIR / "interpretability_ag_news.yaml",
    REPOSITORY_CONFIGS_DIR / "interpretability_newsgroups.yaml",
]
SETTINGS_A_TOPIC_CONFIG_MAY_CHANGE = {("dataset", "name"), ("structured_mapper", "sentiment_source")}


def _flattened_settings(section: Dict[str, Any], prefix: Tuple[str, ...] = ()) -> Dict[Tuple[str, ...], Any]:
    flattened: Dict[Tuple[str, ...], Any] = {}
    for key, value in section.items():
        flattened.update(_flattened_entry(prefix + (key,), value))
    return flattened


def _flattened_entry(path: Tuple[str, ...], value: Any) -> Dict[Tuple[str, ...], Any]:
    if isinstance(value, dict):
        return _flattened_settings(value, path)
    return {path: value}


def _committed_settings(config_path: Path) -> Dict[Tuple[str, ...], Any]:
    return _flattened_settings(yaml.safe_load(config_path.read_text(encoding="utf-8")))


def _settings_that_differ(config_path: Path) -> Set[Tuple[str, ...]]:
    reference = _committed_settings(SENTIMENT_INTERPRETABILITY_CONFIG)
    candidate = _committed_settings(config_path)
    return {key for key in reference.keys() | candidate.keys() if reference.get(key) != candidate.get(key)}


class TestInterpretabilityConfigs:
    @pytest.mark.parametrize("config_path", TOPIC_INTERPRETABILITY_CONFIGS, ids=lambda path: path.name)
    def test_should_differ_only_in_dataset_and_sentiment_source_when_compared_with_the_sentiment_config(
        self, config_path: Path
    ) -> None:
        assert _settings_that_differ(config_path) <= SETTINGS_A_TOPIC_CONFIG_MAY_CHANGE

    @pytest.mark.parametrize("config_path", TOPIC_INTERPRETABILITY_CONFIGS, ids=lambda path: path.name)
    def test_should_name_the_dataset_in_its_file_name_when_config_is_for_a_topic_dataset(
        self, config_path: Path
    ) -> None:
        expected_dataset = config_path.stem.removeprefix("interpretability_")

        assert SynestheticConfig.from_yaml(str(config_path)).dataset.name == expected_dataset

    @pytest.mark.parametrize("config_path", TOPIC_INTERPRETABILITY_CONFIGS, ids=lambda path: path.name)
    def test_should_train_topic_projectors_without_label_sentiment_when_config_is_for_a_topic_dataset(
        self, config_path: Path
    ) -> None:
        assert SynestheticConfig.from_yaml(str(config_path)).structured_mapper.sentiment_source == "none"

    @pytest.mark.parametrize(
        "config_path",
        [SENTIMENT_INTERPRETABILITY_CONFIG, *TOPIC_INTERPRETABILITY_CONFIGS],
        ids=lambda path: path.name,
    )
    def test_should_name_a_bundled_concreteness_resource_when_config_is_for_interpretability(
        self, config_path: Path
    ) -> None:
        resource_name = SynestheticConfig.from_yaml(str(config_path)).structured_mapper.concreteness_resource

        assert Path(get_resource_path(resource_name)).is_file()
