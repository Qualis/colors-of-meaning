import dataclasses
import pickle
import re
from operator import attrgetter
from pathlib import Path
from typing import Any, Dict, Mapping, Set, Tuple, Type

import pytest
import yaml  # type: ignore

from colors_of_meaning.resources import get_resource_path
from colors_of_meaning.shared.synesthetic_config import (
    CONFIG_SECTIONS,
    ConfigSection,
    ExperimentConfigurationError,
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
  smoothing_epsilon: 1.0e-6

dataset:
  name: imdb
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
    ("projector.dropout_rate", 0.2),
    ("codebook.bins_per_dimension", 8),
    ("codebook.num_bins", 512),
    ("training.batch_size", 64),
    ("training.learning_rate", 0.002),
    ("training.epochs", 50),
    ("training.seed", 123),
    ("training.device", "cpu"),
    ("distance.metric", "jensen_shannon"),
    ("distance.smoothing_epsilon", 1e-6),
    ("dataset.name", "imdb"),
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
            dataset=DatasetConfig(name="newsgroups", max_samples=250, paragraphs_per_work=30),
            structured_mapper=StructuredMapperConfig(alpha=2.0, num_clusters=8, sentiment_source="labels"),
            supervised_mapper=SupervisedMapperConfig(classification_weight=0.3, num_classes=8),
            compass=CompassConfig(drift_threshold=9.0, min_beat_chars=150),
            generation=GenerationConfig(effort="max", retry_budget=5),
            grounding=GroundingConfig(threshold=6.0, sample_path="samples/other.yaml"),
        )
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        assert SynestheticConfig.from_yaml(str(config_path)) == config

    def test_should_equal_the_default_config_when_the_yaml_is_an_empty_mapping(self, tmp_path: Path) -> None:
        config_path = tmp_path / "minimal.yaml"
        config_path.write_text("{}")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config == SynestheticConfig()

    def test_should_create_parent_directories_when_saving(self, tmp_path: Path) -> None:
        config = SynestheticConfig()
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
        config = SynestheticConfig(structured_mapper=StructuredMapperConfig(alpha=3.0))
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        loaded = SynestheticConfig.from_yaml(str(config_path))
        assert loaded.structured_mapper.alpha == 3.0

    def test_should_default_structured_mapper_when_constructed_without_it(self) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
        )

        assert config.structured_mapper == StructuredMapperConfig()

    def test_should_read_sinkhorn_reg_when_present_in_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text("distance:\n  metric: wasserstein\n  sinkhorn_reg: 0.05\n")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.distance.sinkhorn_reg == 0.05

    def test_should_round_trip_sinkhorn_reg_through_yaml(self, tmp_path: Path) -> None:
        config = SynestheticConfig(distance=DistanceConfig(sinkhorn_reg=0.01))
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        assert SynestheticConfig.from_yaml(str(config_path)).distance.sinkhorn_reg == 0.01

    def test_should_round_trip_sentiment_source_when_serialising_structured_config(self, tmp_path: Path) -> None:
        config = SynestheticConfig(structured_mapper=StructuredMapperConfig(sentiment_source="labels"))
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        assert SynestheticConfig.from_yaml(str(config_path)).structured_mapper.sentiment_source == "labels"

    def test_should_round_trip_concreteness_resource_when_serialising_structured_config(self, tmp_path: Path) -> None:
        config = SynestheticConfig(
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
    ("dropout_rate", 0.1),
]
TRAINING_DEFAULTS = [
    ("batch_size", 32),
    ("learning_rate", 0.001),
    ("epochs", 100),
    ("seed", 42),
    ("device", "cpu"),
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

    def test_should_not_hold_an_output_dimension_when_the_projector_output_is_lab(self) -> None:
        assert "output_dim" not in {field.name for field in dataclasses.fields(ProjectorConfig)}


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
    def test_should_default_supervised_mapper_when_constructed_without_it(self) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
        )

        assert config.supervised_mapper == SupervisedMapperConfig()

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

    def test_should_default_report_and_figure_paths(self) -> None:
        config = CompassConfig()

        assert config.report_path == "reports/story_compass.md"
        assert config.figure_path == "reports/figures/story_compass.png"

    def test_should_hold_no_metric_or_mapper_when_the_distance_and_artifact_are_chosen_elsewhere(self) -> None:
        assert {field.name for field in dataclasses.fields(CompassConfig)} & {"metric", "mapper"} == set()


class TestCompassInSynestheticConfig:
    def test_should_default_compass_when_constructed_without_it(self) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
        )

        assert config.compass == CompassConfig()

    def test_should_default_compass_when_missing_from_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "minimal.yaml"
        config_path.write_text("{}")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.compass.drift_threshold == 25.0

    def test_should_load_compass_from_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text("compass:\n  drift_threshold: 12.5\n  min_beat_chars: 120\n")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.compass.drift_threshold == 12.5
        assert config.compass.min_beat_chars == 120

    def test_should_round_trip_compass_through_yaml(self, tmp_path: Path) -> None:
        config = SynestheticConfig(compass=CompassConfig(drift_threshold=9.0, min_beat_chars=150))
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        loaded = SynestheticConfig.from_yaml(str(config_path))
        assert loaded.compass.drift_threshold == 9.0
        assert loaded.compass.min_beat_chars == 150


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
    def test_should_default_generation_when_constructed_without_it(self) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
        )

        assert config.generation == GenerationConfig()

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
        config = SynestheticConfig(generation=GenerationConfig(retry_budget=5, words_per_beat=750))
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        loaded = SynestheticConfig.from_yaml(str(config_path))
        assert loaded.generation.retry_budget == 5
        assert loaded.generation.words_per_beat == 750


class TestGroundingConfig:
    def test_should_default_threshold(self) -> None:
        config = GroundingConfig()

        assert config.threshold == 25.0

    def test_should_default_sample_and_report_paths(self) -> None:
        config = GroundingConfig()

        assert config.sample_path == "samples/rag_grounding.yaml"
        assert config.report_path == "reports/grounding_audit.md"

    def test_should_hold_no_metric_when_the_distance_section_chooses_it(self) -> None:
        assert "metric" not in {field.name for field in dataclasses.fields(GroundingConfig)}


class TestGroundingInSynestheticConfig:
    def test_should_default_grounding_when_constructed_without_it(self) -> None:
        config = SynestheticConfig(
            projector=ProjectorConfig(),
            codebook=CodebookConfig(),
            training=TrainingConfig(),
            distance=DistanceConfig(),
            dataset=DatasetConfig(),
        )

        assert config.grounding == GroundingConfig()

    def test_should_default_grounding_when_missing_from_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "minimal.yaml"
        config_path.write_text("{}")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.grounding.threshold == 25.0

    def test_should_load_grounding_from_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text("grounding:\n  threshold: 8.5\n  sample_path: samples/other.yaml\n")

        config = SynestheticConfig.from_yaml(str(config_path))

        assert config.grounding.threshold == 8.5
        assert config.grounding.sample_path == "samples/other.yaml"

    def test_should_round_trip_grounding_through_yaml(self, tmp_path: Path) -> None:
        config = SynestheticConfig(grounding=GroundingConfig(threshold=6.0, report_path="reports/other.md"))
        config_path = tmp_path / "output.yaml"

        config.to_yaml(str(config_path))

        loaded = SynestheticConfig.from_yaml(str(config_path))
        assert loaded.grounding.threshold == 6.0
        assert loaded.grounding.report_path == "reports/other.md"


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


MALFORMED_DOCUMENTS = [
    ("empty", "", "the file is empty"),
    ("comments only", "# no settings\n", "the file is empty"),
    ("list document", "- projector\n- codebook\n", "the document must be a mapping of sections"),
    ("scalar document", "3\n", "the document must be a mapping of sections"),
    ("null section", "training:\n", "training: must be a mapping of settings"),
    ("list section", "training:\n  - 32\n", "training: must be a mapping of settings"),
    ("unknown section", "projecter:\n  embedding_dim: 384\n", "projecter: unknown section"),
    ("non-text section", "1:\n  seed: 2\n", "1: unknown section"),
    ("unknown key", "projector:\n  output_dim: 3\n", "projector.output_dim: unknown key"),
    ("non-text key", "training:\n  1: 2\n", "training.1: unknown key"),
    ("duplicate key", "training:\n  seed: 1\n  seed: 2\n", "training.seed: duplicate key"),
    ("duplicate section", "training:\n  seed: 1\ntraining:\n  seed: 2\n", "training: duplicate key"),
    ("merge key", "training: &shared\n  seed: 1\ndataset:\n  <<: *shared\n", "dataset.<<: merge keys"),
    ("malformed YAML", "training: [32, 64\n", "malformed YAML"),
    ("several documents", "training: {}\n---\ndataset: {}\n", "malformed YAML"),
    ("wrong type", "training:\n  seed: forty-two\n", "training.seed: must be an integer"),
    ("float for an integer", "training:\n  epochs: 10.0\n", "training.epochs: must be an integer"),
    ("boolean for an integer", "training:\n  epochs: yes\n", "training.epochs: must be an integer"),
    ("boolean for a number", "training:\n  learning_rate: true\n", "training.learning_rate: must be a number"),
    ("exponent read as text", "distance:\n  smoothing_epsilon: 1e-6\n", "distance.smoothing_epsilon: must be a number"),
    ("infinite number", "distance:\n  smoothing_epsilon: .inf\n", "distance.smoothing_epsilon: must be finite"),
    ("not a number", "structured_mapper:\n  alpha: .nan\n", "structured_mapper.alpha: must be finite"),
    (
        "integer beyond float range",
        "distance:\n  smoothing_epsilon: " + "1" * 400 + "\n",
        "distance.smoothing_epsilon: must be finite",
    ),
    ("metric typo", "distance:\n  metric: wasserstien\n", "distance.metric: must be one of"),
]


class TestStrictLoading:
    @pytest.mark.parametrize(
        ("content", "reason"),
        [row[1:] for row in MALFORMED_DOCUMENTS],
        ids=[row[0] for row in MALFORMED_DOCUMENTS],
    )
    def test_should_raise_naming_the_file_and_key_when_the_yaml_is_malformed(
        self, tmp_path: Path, content: str, reason: str
    ) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text(content, encoding="utf-8")

        with pytest.raises(ExperimentConfigurationError, match=re.escape(f"{config_path}: {reason}")):
            SynestheticConfig.from_yaml(str(config_path))

    def test_should_raise_naming_the_file_when_the_yaml_is_not_utf8(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_bytes(b"training:\n  device: \xff\xfe\n")

        with pytest.raises(ExperimentConfigurationError, match=re.escape(f"{config_path}: not valid UTF-8")):
            SynestheticConfig.from_yaml(str(config_path))

    def test_should_widen_an_integer_to_a_float_when_the_field_is_a_float(self, tmp_path: Path) -> None:
        config_path = tmp_path / "config.yaml"
        config_path.write_text("structured_mapper:\n  max_chroma: 100\n", encoding="utf-8")

        max_chroma = SynestheticConfig.from_yaml(str(config_path)).structured_mapper.max_chroma

        assert type(max_chroma) is float and max_chroma == 100.0


DEFAULT_SETTINGS: Dict[str, Any] = {
    "projector.embedding_dim": 384,
    "projector.hidden_dim_1": 128,
    "projector.hidden_dim_2": 64,
    "projector.dropout_rate": 0.1,
    "codebook.bins_per_dimension": 16,
    "codebook.num_bins": 4096,
    "training.batch_size": 32,
    "training.learning_rate": 0.001,
    "training.epochs": 100,
    "training.seed": 42,
    "training.device": "cpu",
    "distance.metric": "wasserstein",
    "distance.smoothing_epsilon": 1.0e-8,
    "distance.sinkhorn_reg": None,
    "dataset.name": "ag_news",
    "dataset.train_split": "train",
    "dataset.test_split": "test",
    "dataset.max_samples": None,
    "dataset.paragraphs_per_work": 60,
    "structured_mapper.alpha": 1.0,
    "structured_mapper.beta": 1.0,
    "structured_mapper.gamma": 1.0,
    "structured_mapper.num_clusters": 16,
    "structured_mapper.max_chroma": 128.0,
    "structured_mapper.sentiment_source": "none",
    "structured_mapper.concreteness_resource": "concreteness_placeholder.tsv",
    "supervised_mapper.classification_weight": 0.1,
    "supervised_mapper.num_classes": 4,
    "compass.drift_threshold": 25.0,
    "compass.min_beat_chars": 200,
    "compass.report_path": "reports/story_compass.md",
    "compass.figure_path": "reports/figures/story_compass.png",
    "generation.model": "claude-opus-4-8",
    "generation.effort": "high",
    "generation.outline_max_tokens": 16000,
    "generation.prose_max_tokens": 16000,
    "generation.num_beats": 8,
    "generation.words_per_beat": 400,
    "generation.retry_budget": 2,
    "generation.drift_threshold": 25.0,
    "grounding.threshold": 25.0,
    "grounding.sample_path": "samples/rag_grounding.yaml",
    "grounding.report_path": "reports/grounding_audit.md",
}
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PACKAGED_BASE_CONFIG = "src/colors_of_meaning/resources/base.yaml"
COMMITTED_CONFIG_SETTINGS: Dict[str, Dict[str, Any]] = {
    "configs/agnews_full.yaml": {},
    "configs/agnews_run.yaml": {"dataset.max_samples": 400},
    "configs/base.yaml": {"dataset.max_samples": 12000},
    "configs/documents.yaml": {
        "training.epochs": 80,
        "distance.metric": "jensen_shannon",
        "dataset.max_samples": 30000,
        "dataset.paragraphs_per_work": 300,
        "supervised_mapper.num_classes": 22,
    },
    "configs/imdb_run.yaml": {
        "dataset.name": "imdb",
        "dataset.max_samples": 4000,
        "supervised_mapper.num_classes": 2,
    },
    "configs/interpretability.yaml": {
        "dataset.name": "imdb",
        "dataset.max_samples": 2000,
        "structured_mapper.sentiment_source": "labels",
    },
    "configs/interpretability_ag_news.yaml": {"dataset.max_samples": 2000},
    "configs/interpretability_newsgroups.yaml": {"dataset.name": "newsgroups", "dataset.max_samples": 2000},
    "configs/newsgroups_run.yaml": {
        "dataset.name": "newsgroups",
        "dataset.max_samples": 4000,
        "supervised_mapper.num_classes": 20,
    },
    "configs/structured.yaml": {
        "dataset.max_samples": 12000,
        "compass.drift_threshold": 48.2,
        "compass.min_beat_chars": 200,
    },
    "configs/supervised.yaml": {"dataset.max_samples": 12000},
    PACKAGED_BASE_CONFIG: {"dataset.max_samples": 12000},
}


def _typed_settings(settings: Mapping[str, Any]) -> Dict[str, Tuple[str, Any]]:
    return {path: (type(value).__name__, value) for path, value in settings.items()}


def _loaded_settings(config: SynestheticConfig) -> Dict[str, Any]:
    return {".".join(path): value for path, value in _flattened_settings(dataclasses.asdict(config)).items()}


def _committed_config_paths() -> Set[str]:
    committed = {str(path.relative_to(REPOSITORY_ROOT)) for path in CONFIGS_DIR.glob("*.yaml")}
    return committed | {PACKAGED_BASE_CONFIG}


class TestCommittedConfigs:
    def test_should_list_every_committed_config_when_pinning_their_values(self) -> None:
        assert set(COMMITTED_CONFIG_SETTINGS) == _committed_config_paths()

    @pytest.mark.parametrize("relative_path", sorted(COMMITTED_CONFIG_SETTINGS))
    def test_should_load_the_pinned_values_and_types_when_a_committed_config_is_loaded_strictly(
        self, relative_path: str
    ) -> None:
        expected = {**DEFAULT_SETTINGS, **COMMITTED_CONFIG_SETTINGS[relative_path]}

        config = SynestheticConfig.from_yaml(str(REPOSITORY_ROOT / relative_path))

        assert _typed_settings(_loaded_settings(config)) == _typed_settings(expected)

    @pytest.mark.parametrize("relative_path", sorted(COMMITTED_CONFIG_SETTINGS))
    def test_should_not_set_the_removed_output_dimension_when_a_committed_config_is_read(
        self, relative_path: str
    ) -> None:
        assert "output_dim" not in (REPOSITORY_ROOT / relative_path).read_text(encoding="utf-8")


ACCEPTED_SECTION_VALUES = [
    (DistanceConfig, {"metric": "wasserstein"}),
    (DistanceConfig, {"metric": "sinkhorn"}),
    (DistanceConfig, {"metric": "jensen_shannon"}),
    (DistanceConfig, {"metric": "cosine"}),
    (DatasetConfig, {"name": "imdb"}),
    (DatasetConfig, {"name": "newsgroups"}),
    (StructuredMapperConfig, {"sentiment_source": "labels"}),
    (GenerationConfig, {"effort": "xhigh"}),
    (TrainingConfig, {"seed": 0}),
    (TrainingConfig, {"seed": 2**32 - 1}),
    (CodebookConfig, {"bins_per_dimension": 2, "num_bins": 8}),
    (StructuredMapperConfig, {"num_clusters": 2}),
    (SupervisedMapperConfig, {"num_classes": 2}),
    (TrainingConfig, {"learning_rate": 1e-6}),
    (StructuredMapperConfig, {"max_chroma": 0.5}),
    (DistanceConfig, {"smoothing_epsilon": 1e-12}),
    (DistanceConfig, {"sinkhorn_reg": None}),
    (DistanceConfig, {"sinkhorn_reg": 0.05}),
    (ProjectorConfig, {"dropout_rate": 0.0}),
    (ProjectorConfig, {"dropout_rate": 0.99}),
    (GenerationConfig, {"retry_budget": 0}),
    (CompassConfig, {"min_beat_chars": 0}),
    (StructuredMapperConfig, {"alpha": 0.0}),
    (StructuredMapperConfig, {"beta": 0.0}),
    (StructuredMapperConfig, {"gamma": 0.0}),
    (SupervisedMapperConfig, {"classification_weight": 0.0}),
    (CompassConfig, {"drift_threshold": 0.0}),
    (GenerationConfig, {"drift_threshold": 0.0}),
    (GroundingConfig, {"threshold": 0.0}),
    (DatasetConfig, {"max_samples": None}),
    (DatasetConfig, {"max_samples": 1}),
    (ProjectorConfig, {"embedding_dim": 1}),
    (ProjectorConfig, {"hidden_dim_1": 1}),
    (ProjectorConfig, {"hidden_dim_2": 1}),
    (TrainingConfig, {"batch_size": 1}),
    (TrainingConfig, {"epochs": 1}),
    (DatasetConfig, {"paragraphs_per_work": 1}),
    (GenerationConfig, {"num_beats": 1}),
    (GenerationConfig, {"words_per_beat": 1}),
    (GenerationConfig, {"outline_max_tokens": 1}),
    (GenerationConfig, {"prose_max_tokens": 1}),
    (TrainingConfig, {"device": "cuda"}),
]
REJECTED_SECTION_VALUES = [
    (
        DistanceConfig,
        {"metric": "exact"},
        "distance.metric",
        "must be one of wasserstein, sinkhorn, jensen_shannon, cosine",
    ),
    (DatasetConfig, {"name": "custom_dataset"}, "dataset.name", "must be one of ag_news, imdb, newsgroups"),
    (
        StructuredMapperConfig,
        {"sentiment_source": "typo"},
        "structured_mapper.sentiment_source",
        "must be one of none, labels",
    ),
    (GenerationConfig, {"effort": "extreme"}, "generation.effort", "must be one of low, medium, high, xhigh, max"),
    (TrainingConfig, {"seed": -1}, "training.seed", "must be in [0, 2**32)"),
    (TrainingConfig, {"seed": 2**32}, "training.seed", "must be in [0, 2**32)"),
    (CodebookConfig, {"bins_per_dimension": 1, "num_bins": 1}, "codebook.bins_per_dimension", "must be at least 2"),
    (
        CodebookConfig,
        {"bins_per_dimension": 16, "num_bins": 4095},
        "codebook.num_bins",
        "must be bins_per_dimension cubed (4096)",
    ),
    (CodebookConfig, {"bins_per_dimension": 2}, "codebook.num_bins", "must be bins_per_dimension cubed (8)"),
    (StructuredMapperConfig, {"num_clusters": 1}, "structured_mapper.num_clusters", "must be at least 2"),
    (SupervisedMapperConfig, {"num_classes": 1}, "supervised_mapper.num_classes", "must be at least 2"),
    (TrainingConfig, {"learning_rate": 0.0}, "training.learning_rate", "must be positive"),
    (TrainingConfig, {"learning_rate": float("inf")}, "training.learning_rate", "must be finite"),
    (StructuredMapperConfig, {"max_chroma": 0.0}, "structured_mapper.max_chroma", "must be positive"),
    (StructuredMapperConfig, {"max_chroma": float("inf")}, "structured_mapper.max_chroma", "must be finite"),
    (DistanceConfig, {"smoothing_epsilon": 0.0}, "distance.smoothing_epsilon", "must be positive"),
    (DistanceConfig, {"smoothing_epsilon": float("inf")}, "distance.smoothing_epsilon", "must be finite"),
    (DistanceConfig, {"sinkhorn_reg": 0.0}, "distance.sinkhorn_reg", "must be positive"),
    (DistanceConfig, {"sinkhorn_reg": -0.05}, "distance.sinkhorn_reg", "must be positive"),
    (DistanceConfig, {"sinkhorn_reg": float("nan")}, "distance.sinkhorn_reg", "must be finite"),
    (DistanceConfig, {"sinkhorn_reg": float("inf")}, "distance.sinkhorn_reg", "must be finite"),
    (ProjectorConfig, {"dropout_rate": 1.0}, "projector.dropout_rate", "must be in [0, 1)"),
    (ProjectorConfig, {"dropout_rate": -0.1}, "projector.dropout_rate", "must be in [0, 1)"),
    (ProjectorConfig, {"dropout_rate": float("inf")}, "projector.dropout_rate", "must be finite"),
    (GenerationConfig, {"retry_budget": -1}, "generation.retry_budget", "must be at least 0"),
    (CompassConfig, {"min_beat_chars": -1}, "compass.min_beat_chars", "must be at least 0"),
    (StructuredMapperConfig, {"alpha": -0.5}, "structured_mapper.alpha", "must be at least 0"),
    (StructuredMapperConfig, {"alpha": float("inf")}, "structured_mapper.alpha", "must be finite"),
    (StructuredMapperConfig, {"beta": -0.5}, "structured_mapper.beta", "must be at least 0"),
    (StructuredMapperConfig, {"beta": float("inf")}, "structured_mapper.beta", "must be finite"),
    (StructuredMapperConfig, {"gamma": -0.5}, "structured_mapper.gamma", "must be at least 0"),
    (StructuredMapperConfig, {"gamma": float("inf")}, "structured_mapper.gamma", "must be finite"),
    (
        SupervisedMapperConfig,
        {"classification_weight": -0.1},
        "supervised_mapper.classification_weight",
        "must be at least 0",
    ),
    (
        SupervisedMapperConfig,
        {"classification_weight": float("inf")},
        "supervised_mapper.classification_weight",
        "must be finite",
    ),
    (CompassConfig, {"drift_threshold": -1.0}, "compass.drift_threshold", "must be at least 0"),
    (CompassConfig, {"drift_threshold": float("inf")}, "compass.drift_threshold", "must be finite"),
    (GenerationConfig, {"drift_threshold": -1.0}, "generation.drift_threshold", "must be at least 0"),
    (GenerationConfig, {"drift_threshold": float("inf")}, "generation.drift_threshold", "must be finite"),
    (GroundingConfig, {"threshold": -1.0}, "grounding.threshold", "must be at least 0"),
    (GroundingConfig, {"threshold": float("inf")}, "grounding.threshold", "must be finite"),
    (DatasetConfig, {"max_samples": 0}, "dataset.max_samples", "must be positive"),
    (ProjectorConfig, {"embedding_dim": 0}, "projector.embedding_dim", "must be positive"),
    (ProjectorConfig, {"hidden_dim_1": 0}, "projector.hidden_dim_1", "must be positive"),
    (ProjectorConfig, {"hidden_dim_2": 0}, "projector.hidden_dim_2", "must be positive"),
    (TrainingConfig, {"batch_size": 0}, "training.batch_size", "must be positive"),
    (TrainingConfig, {"epochs": 0}, "training.epochs", "must be positive"),
    (DatasetConfig, {"paragraphs_per_work": 0}, "dataset.paragraphs_per_work", "must be positive"),
    (GenerationConfig, {"num_beats": 0}, "generation.num_beats", "must be positive"),
    (GenerationConfig, {"words_per_beat": 0}, "generation.words_per_beat", "must be positive"),
    (GenerationConfig, {"outline_max_tokens": 0}, "generation.outline_max_tokens", "must be positive"),
    (GenerationConfig, {"prose_max_tokens": 0}, "generation.prose_max_tokens", "must be positive"),
    (TrainingConfig, {"batch_size": True}, "training.batch_size", "must be an integer"),
    (StructuredMapperConfig, {"alpha": False}, "structured_mapper.alpha", "must be a number"),
    (TrainingConfig, {"device": 0}, "training.device", "must be a string"),
    (DatasetConfig, {"train_split": None}, "dataset.train_split", "must be a string"),
    (DatasetConfig, {"test_split": 1}, "dataset.test_split", "must be a string"),
    (
        StructuredMapperConfig,
        {"concreteness_resource": None},
        "structured_mapper.concreteness_resource",
        "must be a string",
    ),
    (CompassConfig, {"report_path": None}, "compass.report_path", "must be a string"),
    (CompassConfig, {"figure_path": None}, "compass.figure_path", "must be a string"),
    (GenerationConfig, {"model": None}, "generation.model", "must be a string"),
    (GroundingConfig, {"sample_path": None}, "grounding.sample_path", "must be a string"),
    (GroundingConfig, {"report_path": None}, "grounding.report_path", "must be a string"),
]


def _case_id(section_type: Type[ConfigSection], settings: Mapping[str, Any]) -> str:
    return f"{section_type.section_name}-" + "-".join(f"{key}={value}" for key, value in settings.items())


class TestSectionRules:
    @pytest.mark.parametrize(
        ("section_type", "settings"),
        ACCEPTED_SECTION_VALUES,
        ids=[_case_id(*row) for row in ACCEPTED_SECTION_VALUES],
    )
    def test_should_keep_the_value_when_a_section_is_built_with_a_value_its_rule_accepts(
        self, section_type: Type[ConfigSection], settings: Dict[str, Any]
    ) -> None:
        section = section_type(**settings)

        assert {key: getattr(section, key) for key in settings} == settings

    @pytest.mark.parametrize(
        ("section_type", "settings", "key", "reason"),
        REJECTED_SECTION_VALUES,
        ids=[_case_id(*row[:2]) for row in REJECTED_SECTION_VALUES],
    )
    def test_should_raise_naming_the_key_and_reason_when_a_section_is_built_with_a_value_its_rule_rejects(
        self, section_type: Type[ConfigSection], settings: Dict[str, Any], key: str, reason: str
    ) -> None:
        with pytest.raises(ExperimentConfigurationError, match=f"^{re.escape(key)}: {re.escape(reason)} \\(got "):
            section_type(**settings)

    def test_should_reject_as_not_finite_when_a_float_field_is_given_an_integer_beyond_float_range(self) -> None:
        with pytest.raises(ExperimentConfigurationError, match="^training.learning_rate: must be finite "):
            TrainingConfig(learning_rate=10**400)

    def test_should_check_the_value_when_a_section_is_rebuilt_through_dataclasses_replace(self) -> None:
        with pytest.raises(ExperimentConfigurationError, match="^training.seed: "):
            dataclasses.replace(TrainingConfig(), seed=-1)

    def test_should_widen_an_integer_to_a_float_when_a_float_field_is_given_an_integer(self) -> None:
        learning_rate = TrainingConfig(learning_rate=1).learning_rate

        assert type(learning_rate) is float and learning_rate == 1.0

    def test_should_reject_assignment_when_a_section_is_frozen(self) -> None:
        training = TrainingConfig()

        with pytest.raises(dataclasses.FrozenInstanceError):
            training.seed = 7

    def test_should_reject_assignment_when_the_config_is_frozen(self) -> None:
        config = SynestheticConfig()

        with pytest.raises(dataclasses.FrozenInstanceError):
            config.training = TrainingConfig(seed=7)


class TestConfigSections:
    def test_should_name_every_config_field_when_listing_the_sections(self) -> None:
        assert list(CONFIG_SECTIONS) == [field.name for field in dataclasses.fields(SynestheticConfig)]

    def test_should_hold_a_default_instance_of_every_section_when_constructed_without_arguments(self) -> None:
        config = SynestheticConfig()

        assert [getattr(config, name) for name in CONFIG_SECTIONS] == [
            section_type() for section_type in CONFIG_SECTIONS.values()
        ]

    def test_should_return_an_equal_config_when_a_config_is_pickled_and_unpickled(self) -> None:
        config = SynestheticConfig.from_yaml(str(CONFIGS_DIR / "documents.yaml"))

        assert pickle.loads(pickle.dumps(config)) == config  # nosec B301  # nosemgrep


class TestWithOverrides:
    def test_should_replace_the_named_field_when_an_override_is_given(self) -> None:
        config = SynestheticConfig().with_overrides({"dataset.max_samples": 400})

        assert config.dataset.max_samples == 400

    def test_should_keep_the_other_fields_of_the_section_when_an_override_is_given(self) -> None:
        config = SynestheticConfig(dataset=DatasetConfig(name="imdb")).with_overrides({"dataset.max_samples": 400})

        assert config.dataset == DatasetConfig(name="imdb", max_samples=400)

    def test_should_set_none_when_the_override_value_is_none(self) -> None:
        config = SynestheticConfig(dataset=DatasetConfig(max_samples=400))

        assert config.with_overrides({"dataset.max_samples": None}).dataset.max_samples is None

    def test_should_apply_every_override_of_a_section_together_when_its_fields_depend_on_each_other(self) -> None:
        config = SynestheticConfig().with_overrides({"codebook.bins_per_dimension": 2, "codebook.num_bins": 8})

        assert config.codebook == CodebookConfig(bins_per_dimension=2, num_bins=8)

    def test_should_apply_overrides_to_several_sections_when_paths_name_different_sections(self) -> None:
        config = SynestheticConfig().with_overrides({"distance.metric": "cosine", "training.seed": 7})

        assert (config.distance.metric, config.training.seed) == ("cosine", 7)

    def test_should_leave_the_original_unchanged_when_overrides_are_applied(self) -> None:
        original = SynestheticConfig()

        original.with_overrides({"dataset.max_samples": 400, "distance.metric": "cosine"})

        assert original == SynestheticConfig()

    def test_should_return_an_equal_config_when_no_override_is_given(self) -> None:
        config = SynestheticConfig(training=TrainingConfig(seed=7))

        assert config.with_overrides({}) == config

    @pytest.mark.parametrize("path", ["datasets.max_samples", "dataset.max_sample", "dataset", "dataset.name.extra"])
    def test_should_raise_naming_the_path_when_an_override_path_is_unknown(self, path: str) -> None:
        with pytest.raises(ExperimentConfigurationError, match=f"^{re.escape(path)}: unknown config path"):
            SynestheticConfig().with_overrides({path: 1})

    def test_should_raise_naming_the_key_when_an_override_value_breaks_its_rule(self) -> None:
        with pytest.raises(ExperimentConfigurationError, match="^dataset.max_samples: must be positive"):
            SynestheticConfig().with_overrides({"dataset.max_samples": 0})
