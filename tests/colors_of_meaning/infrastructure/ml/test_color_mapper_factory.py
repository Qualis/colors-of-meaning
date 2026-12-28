from pathlib import Path
from typing import List

import numpy as np
import pytest
from unittest.mock import Mock

from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.infrastructure.ml.color_mapper_factory import create_color_mapper, load_color_mapper
from colors_of_meaning.infrastructure.ml.pytorch_color_mapper import PyTorchColorMapper
from colors_of_meaning.infrastructure.ml.structured_pytorch_color_mapper import (
    StructuredPyTorchColorMapper,
)
from colors_of_meaning.infrastructure.ml.supervised_pytorch_color_mapper import (
    SupervisedPyTorchColorMapper,
)
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig
from tests.colors_of_meaning.conftest import TrainingBatchSizes

MAPPER_TYPES = ["unconstrained", "structured", "supervised"]
MAPPER_CLASSES = {
    "unconstrained": PyTorchColorMapper,
    "structured": StructuredPyTorchColorMapper,
    "supervised": SupervisedPyTorchColorMapper,
}


def _small_projector_config(batch_size: int) -> SynestheticConfig:
    return SynestheticConfig().with_overrides(
        {
            "training.batch_size": batch_size,
            "projector.embedding_dim": 6,
            "projector.hidden_dim_1": 8,
            "projector.hidden_dim_2": 4,
        }
    )


def _trainable_mapper(mapper_type: str, config: SynestheticConfig, rows: int) -> ColorMapper:
    mapper = create_color_mapper(mapper_type, config)
    if isinstance(mapper, SupervisedPyTorchColorMapper):
        mapper.set_training_labels(np.arange(rows) % config.supervised_mapper.num_classes)
    return mapper


def _training_embeddings(rows: int) -> np.ndarray:
    return np.random.default_rng(0).standard_normal((rows, 6)).astype(np.float32)


def _saved_checkpoint(mapper_type: str, path: Path) -> ColorMapper:
    saved_mapper = create_color_mapper(mapper_type, _small_projector_config(32).with_overrides({"training.seed": 7}))
    saved_mapper.save_weights(str(path))
    return saved_mapper


def _batch_sizes_when_trained(
    mapper_type: str, batch_size: int, rows: int, training_batch_sizes: TrainingBatchSizes
) -> List[int]:
    mapper = _trainable_mapper(mapper_type, _small_projector_config(batch_size), rows)
    return training_batch_sizes(mapper, _training_embeddings(rows))


class TestCreateColorMapper:
    @pytest.fixture
    def config(self) -> Mock:
        mock_config = Mock()
        mock_config.projector.embedding_dim = 10
        mock_config.projector.hidden_dim_1 = 8
        mock_config.projector.hidden_dim_2 = 4
        mock_config.projector.dropout_rate = 0.1
        mock_config.training.device = "cpu"
        mock_config.training.seed = 42
        mock_config.structured_mapper.alpha = 1.0
        mock_config.structured_mapper.beta = 1.0
        mock_config.structured_mapper.gamma = 1.0
        mock_config.structured_mapper.num_clusters = 16
        mock_config.structured_mapper.max_chroma = 128.0
        mock_config.structured_mapper.concreteness_resource = "concreteness_placeholder.tsv"
        mock_config.supervised_mapper.classification_weight = 0.1
        mock_config.supervised_mapper.num_classes = 4
        return mock_config

    def test_should_construct_unconstrained_mapper_when_mapper_type_is_unconstrained(self, config: Mock) -> None:
        mapper = create_color_mapper("unconstrained", config)

        assert isinstance(mapper, PyTorchColorMapper)

    def test_should_construct_structured_mapper_when_mapper_type_is_structured(self, config: Mock) -> None:
        mapper = create_color_mapper("structured", config)

        assert isinstance(mapper, StructuredPyTorchColorMapper)

    def test_should_construct_supervised_mapper_when_mapper_type_is_supervised(self, config: Mock) -> None:
        mapper = create_color_mapper("supervised", config)

        assert isinstance(mapper, SupervisedPyTorchColorMapper)

    def test_should_raise_value_error_when_mapper_type_is_unknown(self, config: Mock) -> None:
        with pytest.raises(ValueError):
            create_color_mapper("nonexistent", config)

    def test_should_load_checkpoint_without_error_when_mapper_type_is_structured(
        self, config: Mock, tmp_path: Path
    ) -> None:
        checkpoint = StructuredPyTorchColorMapper(
            input_dim=10, hidden_dim_1=8, hidden_dim_2=4, dropout_rate=0.1, device="cpu"
        )
        path = str(tmp_path / "structured.pth")
        checkpoint.save_weights(path)

        mapper = create_color_mapper("structured", config)
        mapper.load_weights(path)

        assert isinstance(mapper, StructuredPyTorchColorMapper)

    def test_should_load_checkpoint_without_error_when_mapper_type_is_supervised(
        self, config: Mock, tmp_path: Path
    ) -> None:
        checkpoint = SupervisedPyTorchColorMapper(
            input_dim=10, hidden_dim_1=8, hidden_dim_2=4, dropout_rate=0.1, device="cpu", num_classes=4
        )
        path = str(tmp_path / "supervised.pth")
        checkpoint.save_weights(path)

        mapper = create_color_mapper("supervised", config)
        mapper.load_weights(path)

        assert isinstance(mapper, SupervisedPyTorchColorMapper)


@pytest.mark.usefixtures("isolated_torch_rng")
class TestConfiguredTrainingBatch:
    @pytest.mark.parametrize("mapper_type", MAPPER_TYPES)
    def test_should_train_in_batches_of_the_configured_size_when_the_config_sets_a_batch_size(
        self, mapper_type: str, training_batch_sizes: TrainingBatchSizes
    ) -> None:
        assert _batch_sizes_when_trained(mapper_type, 8, 20, training_batch_sizes) == [8, 8, 4]

    @pytest.mark.parametrize("mapper_type", MAPPER_TYPES)
    def test_should_train_the_whole_set_in_one_batch_when_the_set_is_smaller_than_the_configured_batch(
        self, mapper_type: str, training_batch_sizes: TrainingBatchSizes
    ) -> None:
        assert _batch_sizes_when_trained(mapper_type, 64, 40, training_batch_sizes) == [40]


@pytest.mark.usefixtures("isolated_torch_rng")
class TestLoadColorMapper:
    @pytest.mark.parametrize("mapper_type", MAPPER_TYPES)
    def test_should_reproduce_the_saved_projectors_colours_when_loading_its_checkpoint_as_its_type(
        self, mapper_type: str, tmp_path: Path
    ) -> None:
        checkpoint_path = tmp_path / f"{mapper_type}.pth"
        saved_mapper = _saved_checkpoint(mapper_type, checkpoint_path)

        loaded_mapper = load_color_mapper(mapper_type, _small_projector_config(32), str(checkpoint_path))

        embeddings = _training_embeddings(5)
        assert loaded_mapper.embed_batch_to_lab(embeddings) == saved_mapper.embed_batch_to_lab(embeddings)

    @pytest.mark.parametrize("mapper_type", MAPPER_TYPES)
    def test_should_build_the_mapper_class_of_the_requested_type_when_loading_a_checkpoint(
        self, mapper_type: str, tmp_path: Path
    ) -> None:
        checkpoint_path = tmp_path / f"{mapper_type}.pth"
        _saved_checkpoint(mapper_type, checkpoint_path)

        loaded_mapper = load_color_mapper(mapper_type, _small_projector_config(32), str(checkpoint_path))

        assert type(loaded_mapper) is MAPPER_CLASSES[mapper_type]

    def test_should_refuse_a_structured_checkpoint_when_loading_it_as_unconstrained(self, tmp_path: Path) -> None:
        checkpoint_path = tmp_path / "structured.pth"
        _saved_checkpoint("structured", checkpoint_path)

        with pytest.raises(RuntimeError):
            load_color_mapper("unconstrained", _small_projector_config(32), str(checkpoint_path))
