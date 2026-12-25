import logging
import re
from typing import Dict, List

import numpy as np
import torch
from pathlib import Path
from unittest.mock import patch

import pytest
from pytest_mock import MockerFixture

from colors_of_meaning.infrastructure.ml.supervised_pytorch_color_mapper import (
    SupervisedPyTorchColorMapper,
)
from colors_of_meaning.domain.model.lab_color import LabColor

pytestmark = pytest.mark.usefixtures("isolated_torch_rng")


def _combined_loss_on(mapper: SupervisedPyTorchColorMapper, embeddings: np.ndarray, labels: np.ndarray) -> float:
    label_tensor = torch.tensor(labels, dtype=torch.long)
    mapper.network.eval()
    with torch.no_grad():
        lab_output = mapper.network(torch.tensor(embeddings, dtype=torch.float32))
        return mapper._compute_combined_loss(lab_output, label_tensor).item()


def _seeded_embeddings(seed: int, rows: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((rows, 10)).astype(np.float32)


def _alternating_labels(rows: int) -> np.ndarray:
    return np.arange(rows) % 2


def _labelled_mapper(labels: np.ndarray, **overrides: float) -> SupervisedPyTorchColorMapper:
    mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=2, seed=3, **overrides)
    mapper.set_training_labels(labels)
    return mapper


def _saturated_mapper(output_bias: List[float]) -> SupervisedPyTorchColorMapper:
    mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", seed=4)
    with torch.no_grad():
        mapper.network.network[-1].bias.copy_(torch.tensor(output_bias))
    return mapper


def _projector_state(mapper: SupervisedPyTorchColorMapper) -> Dict[str, torch.Tensor]:
    return {key: value.clone() for key, value in mapper.network.state_dict().items()}


def _same_state(first: Dict[str, torch.Tensor], second: Dict[str, torch.Tensor]) -> bool:
    return first.keys() == second.keys() and all(torch.equal(first[key], second[key]) for key in first)


def _report_scripted_epoch_losses(
    mapper: SupervisedPyTorchColorMapper, mocker: MockerFixture, losses: List[float]
) -> None:
    real_train_epoch = mapper._train_epoch
    scripted_losses = iter(losses)

    def train_then_report_scripted_loss(*args: object) -> float:
        real_train_epoch(*args)
        return next(scripted_losses)

    mocker.patch.object(mapper, "_train_epoch", side_effect=train_then_report_scripted_loss)


class TestSupervisedPyTorchColorMapper:
    def test_should_initialize_with_default_parameters(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu")

        assert mapper.network is not None
        assert isinstance(mapper.device, torch.device)

    def test_should_initialize_classification_head_with_correct_dimensions(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=6)

        assert mapper.classification_head.in_features == 3
        assert mapper.classification_head.out_features == 6

    def test_should_embed_single_to_lab_color(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu")
        embedding = _seeded_embeddings(0, 1)[0]

        result = mapper.embed_to_lab(embedding)

        assert isinstance(result, LabColor)

    def test_should_embed_batch_to_lab_colors(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = _seeded_embeddings(0, 5)

        results = mapper.embed_batch_to_lab(embeddings)

        assert len(results) == 5
        assert all(isinstance(color, LabColor) for color in results)

    def test_should_take_lightness_from_the_projector_output_when_embedding_one_vector(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", seed=4)
        embedding = _seeded_embeddings(0, 1)[0]

        result = mapper.embed_to_lab(embedding)

        mapper.network.eval()
        with torch.no_grad():
            projector_lightness = mapper.network(torch.from_numpy(embedding).unsqueeze(0))[0, 0].item()
        assert result.l == pytest.approx(projector_lightness, abs=1e-5)

    def test_should_clip_a_to_127_when_the_projector_saturates_it_high(self) -> None:
        mapper = _saturated_mapper([0.0, 500.0, 0.0])

        result = mapper.embed_to_lab(_seeded_embeddings(0, 1)[0])

        assert result.a == 127.0

    def test_should_keep_b_at_minus_127_5_when_the_projector_saturates_it_low(self) -> None:
        mapper = _saturated_mapper([0.0, 0.0, -500.0])

        result = mapper.embed_to_lab(_seeded_embeddings(0, 1)[0])

        assert result.b == -127.5

    def test_should_use_cpu_when_cuda_not_available(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            mapper = SupervisedPyTorchColorMapper(device="cuda")

        assert mapper.device.type == "cpu"

    def test_should_initialize_with_contrastive_margin(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", contrastive_margin=2.5)

        assert mapper.contrastive_margin == 2.5

    def test_should_remove_generate_targets_from_supervised_mapper_when_refactored(self) -> None:
        assert not hasattr(SupervisedPyTorchColorMapper, "_generate_targets")


class TestSupervisedLabelHandling:
    def test_should_set_training_labels(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu")
        labels = np.array([0, 1, 2, 3])

        mapper.set_training_labels(labels)

        assert mapper._training_labels is not None
        assert len(mapper._training_labels) == 4

    def test_should_raise_when_training_without_labels(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = _seeded_embeddings(0, 10)

        with pytest.raises(ValueError, match="Training labels must be set"):
            mapper.train(embeddings, epochs=1, learning_rate=0.001)

    @pytest.mark.parametrize("label_count", [3, 8])
    def test_should_raise_when_the_label_count_differs_from_the_embedding_count(self, label_count: int) -> None:
        mapper = _labelled_mapper(_alternating_labels(label_count))

        with pytest.raises(ValueError, match=f"got {label_count} training labels for 6 embeddings"):
            mapper.train(_seeded_embeddings(0, 6), epochs=1, learning_rate=0.001)

    @pytest.mark.parametrize("outside_label", [-1, 2])
    def test_should_raise_when_a_label_lies_outside_the_classes(self, outside_label: int) -> None:
        mapper = _labelled_mapper(np.array([0, 1, outside_label, 0, 1, 0]))

        with pytest.raises(ValueError, match=rf"training labels must lie in \[0, 2\), got \[{outside_label}\]"):
            mapper.train(_seeded_embeddings(0, 6), epochs=1, learning_rate=0.001)


class TestSupervisedTrainingInputValidation:
    @pytest.mark.parametrize("epochs", [0, -1])
    def test_should_raise_when_epochs_is_below_one(self, epochs: int) -> None:
        mapper = _labelled_mapper(_alternating_labels(4))

        with pytest.raises(ValueError, match=f"epochs must be at least 1, got {epochs}"):
            mapper.train(_seeded_embeddings(0, 4), epochs=epochs, learning_rate=0.001)

    def test_should_raise_when_there_are_no_embeddings(self) -> None:
        mapper = _labelled_mapper(np.array([], dtype=np.int64))

        with pytest.raises(ValueError, match="at least one embedding"):
            mapper.train(np.empty((0, 10), dtype=np.float32), epochs=1, learning_rate=0.001)

    @pytest.mark.parametrize("non_finite", [float("nan"), float("inf"), float("-inf")])
    def test_should_raise_when_an_embedding_cell_is_not_finite(self, non_finite: float) -> None:
        mapper = _labelled_mapper(_alternating_labels(4))
        embeddings = _seeded_embeddings(0, 4)
        embeddings[1, 3] = non_finite

        expected_message = f"embeddings must be finite, got {non_finite} at index (1, 3); non-finite cells: 1"
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            mapper.train(embeddings, epochs=1, learning_rate=0.001)

    def test_should_raise_without_recording_a_checkpoint_when_an_epoch_loss_is_not_finite(self) -> None:
        mapper = _labelled_mapper(_alternating_labels(4), classification_weight=float("nan"))

        with pytest.raises(ValueError, match="epoch 1/2 mean loss is not finite"):
            mapper.train(_seeded_embeddings(0, 4), epochs=2, learning_rate=0.001)

        assert mapper.epoch_checkpoints() == []


class TestSupervisedTraining:
    def test_should_reduce_combined_loss_when_trained_on_seeded_batch(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=3, seed=0)
        embeddings = _seeded_embeddings(0, 30)
        labels = np.array([0, 1, 2] * 10)
        mapper.set_training_labels(labels)
        loss_before = _combined_loss_on(mapper, embeddings, labels)

        mapper.train(embeddings, epochs=50, learning_rate=0.01)

        loss_after = _combined_loss_on(mapper, embeddings, labels)
        assert loss_after < loss_before, f"training did not reduce combined loss: {loss_after} !< {loss_before}"

    def test_should_train_supervised_with_contrastive_objective_when_labels_set(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=3)
        embeddings = _seeded_embeddings(42, 30)
        labels = np.array([0, 1, 2] * 10)

        mapper.set_training_labels(labels)
        mapper.train(embeddings, epochs=5, learning_rate=0.001)

        result = mapper.embed_to_lab(embeddings[0])
        assert isinstance(result, LabColor)

    def test_should_handle_small_batch_training(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=2)
        embeddings = _seeded_embeddings(42, 5)
        labels = np.array([0, 1, 0, 1, 0])

        mapper.set_training_labels(labels)
        mapper.train(embeddings, epochs=2, learning_rate=0.001)

        result = mapper.embed_to_lab(embeddings[0])
        assert isinstance(result, LabColor)

    def test_should_handle_binary_classification(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=2)
        embeddings = _seeded_embeddings(42, 20)
        labels = np.array([0, 1] * 10)

        mapper.set_training_labels(labels)
        mapper.train(embeddings, epochs=2, learning_rate=0.001)

        assert mapper.classification_head.out_features == 2

    def test_should_handle_multi_class_classification(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=5)
        embeddings = _seeded_embeddings(42, 25)
        labels = np.array([0, 1, 2, 3, 4] * 5)

        mapper.set_training_labels(labels)
        mapper.train(embeddings, epochs=2, learning_rate=0.001)

        assert mapper.classification_head.out_features == 5

    def test_should_log_loss_when_epoch_count_reaches_ten(self, caplog: pytest.LogCaptureFixture) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=2)
        embeddings = _seeded_embeddings(42, 10)
        labels = np.array([0, 1] * 5)

        mapper.set_training_labels(labels)
        with caplog.at_level(logging.INFO):
            mapper.train(embeddings, epochs=10, learning_rate=0.001)

        assert "Epoch [10/10]" in caplog.text

    def test_should_reproduce_lab_output_when_same_seed(self) -> None:
        embedding = np.arange(10, dtype=np.float32)

        first = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", seed=77).embed_to_lab(embedding)
        second = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", seed=77).embed_to_lab(embedding)

        assert first.to_tuple() == second.to_tuple()

    def test_should_capture_one_checkpoint_per_epoch(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=2)
        embeddings = _seeded_embeddings(42, 20)
        labels = np.array([0, 1] * 10)

        mapper.set_training_labels(labels)
        mapper.train(embeddings, epochs=4, learning_rate=0.001)

        assert len(mapper.epoch_checkpoints()) == 4

    def test_should_restore_checkpoint_weights_deterministically(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=2, seed=9)
        embeddings = _seeded_embeddings(9, 20)
        labels = np.array([0, 1] * 10)
        mapper.set_training_labels(labels)
        mapper.train(embeddings, epochs=3, learning_rate=0.01)
        embedding = np.arange(10, dtype=np.float32)

        mapper.restore_checkpoint(mapper.epoch_checkpoints()[0])
        first = mapper.embed_to_lab(embedding)
        mapper.restore_checkpoint(mapper.epoch_checkpoints()[0])
        second = mapper.embed_to_lab(embedding)

        assert first.to_tuple() == second.to_tuple()


class TestSupervisedLoss:
    def test_should_compute_combined_loss(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=3)

        lab_output = torch.tensor([[50.0, 10.0, -20.0], [20.0, -5.0, 15.0]], requires_grad=True)
        labels = torch.tensor([1, 0])

        loss = mapper._compute_combined_loss(lab_output, labels)

        assert loss.item() > 0

    def test_should_weight_classification_loss_by_config(self) -> None:
        mapper_high = SupervisedPyTorchColorMapper(
            input_dim=10, device="cpu", num_classes=3, classification_weight=10.0
        )
        mapper_low = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=3, classification_weight=0.01)

        mapper_low.classification_head.load_state_dict(mapper_high.classification_head.state_dict())

        lab_output = torch.tensor([[50.0, 10.0, -20.0], [20.0, -5.0, 15.0]])
        labels = torch.tensor([1, 0])

        loss_high = mapper_high._compute_combined_loss(lab_output, labels)
        loss_low = mapper_low._compute_combined_loss(lab_output, labels)

        assert loss_high.item() > loss_low.item()

    def test_should_produce_zero_classification_loss_weight(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=3, classification_weight=0.0)

        lab_output = torch.tensor([[50.0, 10.0, -20.0], [20.0, -5.0, 15.0]])
        labels = torch.tensor([1, 0])

        loss = mapper._compute_combined_loss(lab_output, labels)
        contrastive_only = mapper._contrastive_loss(lab_output, labels)

        assert abs(loss.item() - contrastive_only.item()) < 1e-6

    def test_should_penalise_same_class_separation_when_contrastive(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=2)
        labels = torch.tensor([0, 0])
        colocated = torch.tensor([[50.0, 10.0, -20.0], [50.0, 10.0, -20.0]])
        separated = torch.tensor([[0.0, -127.5, -127.5], [100.0, 127.5, 127.5]])

        colocated_loss = mapper._contrastive_loss(colocated, labels)
        separated_loss = mapper._contrastive_loss(separated, labels)

        assert separated_loss.item() > colocated_loss.item()

    def test_should_repel_different_class_within_margin_when_contrastive(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=2)
        labels = torch.tensor([0, 1])
        colocated = torch.tensor([[50.0, 10.0, -20.0], [50.0, 10.0, -20.0]])

        loss = mapper._contrastive_loss(colocated, labels)

        assert loss.item() > 0.0

    def test_should_return_zero_contrastive_loss_when_single_sample(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=2)
        labels = torch.tensor([0])
        lab_output = torch.tensor([[50.0, 10.0, -20.0]])

        loss = mapper._contrastive_loss(lab_output, labels)

        assert loss.item() == 0.0

    def test_should_keep_classification_term_influential_when_losses_combined(self) -> None:
        torch.manual_seed(0)
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=3)
        lab_output = mapper.network(torch.randn(12, 10))
        labels = torch.tensor([0, 1, 2] * 4)

        structure = mapper._contrastive_loss(lab_output, labels).item()
        classification = (
            mapper.classification_weight
            * torch.nn.functional.cross_entropy(mapper.classification_head(lab_output), labels).item()
        )

        assert max(structure, classification) < 100.0 * min(structure, classification)

    def test_should_scale_normalise_lab_into_unit_range_when_normalising(self) -> None:
        lab_output = torch.tensor([[100.0, 127.5, -127.5], [0.0, -127.5, 127.5]])

        normalised = SupervisedPyTorchColorMapper._normalise_lab(lab_output)

        assert (
            torch.all(normalised[:, 0] >= 0.0)
            and torch.all(normalised[:, 0] <= 1.0)
            and torch.all(normalised[:, 1:].abs() <= 1.0)
        )


class TestSupervisedCheckpointing:
    def test_should_restore_the_lowest_loss_epoch_when_training_ends(self, mocker: MockerFixture) -> None:
        mapper = _labelled_mapper(_alternating_labels(20))
        _report_scripted_epoch_losses(mapper, mocker, [5.0, 3.0, 1.0, 2.0, 4.0, 6.0])

        mapper.train(_seeded_embeddings(5, 20), epochs=6, learning_rate=0.5)

        assert _same_state(_projector_state(mapper), mapper.epoch_checkpoints()[2])

    def test_should_restore_the_trained_weights_when_one_epoch_runs(self) -> None:
        mapper = _labelled_mapper(_alternating_labels(20))
        initial_state = _projector_state(mapper)

        mapper.train(_seeded_embeddings(6, 20), epochs=1, learning_rate=0.01)

        assert _same_state(_projector_state(mapper), mapper.epoch_checkpoints()[0])
        assert not _same_state(_projector_state(mapper), initial_state)

    def test_should_keep_previous_best_when_loss_not_improved(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=2)
        previous_best = {"marker": 1}

        result = mapper._checkpoint_if_improved(avg_loss=5.0, best_loss=1.0, best_state=previous_best)

        assert result == (1.0, previous_best)


class TestSupervisedWeightPersistence:
    def test_should_save_projector_weights_only(self, tmp_path: Path) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=4)
        save_path = tmp_path / "model.pth"

        mapper.save_weights(str(save_path))

        saved_state = torch.load(str(save_path), weights_only=True)  # nosemgrep
        assert all("classification" not in key for key in saved_state.keys())

    def test_should_reproduce_projector_outputs_when_weights_are_reloaded(self, tmp_path: Path) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=4, seed=1)
        embeddings = _seeded_embeddings(1, 4)
        save_path = tmp_path / "model.pth"
        mapper.save_weights(str(save_path))
        expected = [color.to_tuple() for color in mapper.embed_batch_to_lab(embeddings)]

        reloaded = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=4, seed=2)
        reloaded.load_weights(str(save_path))

        actual = [color.to_tuple() for color in reloaded.embed_batch_to_lab(embeddings)]
        assert actual == expected

    def test_should_not_include_classification_head_in_saved_weights(self, tmp_path: Path) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=4)
        save_path = tmp_path / "model.pth"

        mapper.save_weights(str(save_path))

        saved_state = torch.load(str(save_path), weights_only=True)  # nosemgrep
        classification_keys = [k for k in saved_state.keys() if "classification" in k]
        assert len(classification_keys) == 0
