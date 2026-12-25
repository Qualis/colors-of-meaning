import logging
import re
from typing import List

import numpy as np
import pytest
import torch
from pathlib import Path
from scipy.stats import spearmanr
from unittest.mock import patch

from colors_of_meaning.infrastructure.ml.pytorch_color_mapper import (
    PyTorchColorMapper,
    LabProjectorNetwork,
)
from colors_of_meaning.infrastructure.ml.structure_objectives import (
    StructureObjective,
    cosine_centred,
    delta_e_correlation,
)
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.shared.lab_utils import delta_e

pytestmark = pytest.mark.usefixtures("isolated_torch_rng")


def _structure_loss_on(mapper: PyTorchColorMapper, embeddings: np.ndarray) -> float:
    mapper.network.eval()
    with torch.no_grad():
        return mapper._structure_loss(torch.tensor(embeddings, dtype=torch.float32)).item()


def _projected_colors(mapper: PyTorchColorMapper, embeddings: np.ndarray) -> List[LabColor]:
    mapper.network.eval()
    with torch.no_grad():
        raw_lab = mapper.network(torch.tensor(embeddings, dtype=torch.float32)).cpu().numpy()
    return [
        LabColor(
            l=float(np.clip(row[0], 0.0, 100.0)),
            a=float(np.clip(row[1], -127.0, 127.0)),
            b=float(np.clip(row[2], -127.0, 127.0)),
        )
        for row in raw_lab
    ]


def _embedding_color_rank_correlation(mapper: PyTorchColorMapper, embeddings: np.ndarray) -> float:
    colors = _projected_colors(mapper, embeddings)
    unit_embeddings = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)
    cosine_similarities = []
    color_distances = []
    for first in range(len(embeddings)):
        for second in range(first + 1, len(embeddings)):
            cosine_similarities.append(float(unit_embeddings[first] @ unit_embeddings[second]))
            color_distances.append(delta_e(colors[first], colors[second]))
    return float(spearmanr(cosine_similarities, color_distances).statistic)


def _seeded_embeddings(seed: int, rows: int, dimensions: int = 10) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((rows, dimensions)).astype(np.float32)


def _constant_loss(value: float) -> StructureObjective:
    def objective(lab_output: torch.Tensor, teacher_embeddings: torch.Tensor) -> torch.Tensor:
        return lab_output.sum() * 0.0 + value

    return objective


class TestLabProjectorNetwork:
    def test_should_initialize_network(self) -> None:
        network = LabProjectorNetwork(input_dim=10, hidden_dim_1=8, hidden_dim_2=4, dropout_rate=0.2)

        assert isinstance(network, torch.nn.Module)
        assert network.network is not None

    def test_should_scale_the_lightness_logit_by_a_sigmoid_and_the_opponent_logits_by_a_tanh(self) -> None:
        network = LabProjectorNetwork(input_dim=10, hidden_dim_1=8, hidden_dim_2=4)
        network.eval()
        input_tensor = torch.randn(2, 10, generator=torch.Generator().manual_seed(0))

        with torch.no_grad():
            output = network.forward(input_tensor)
            logits = network.network(input_tensor)

        expected = torch.cat([torch.sigmoid(logits[:, :1]) * 100.0, torch.tanh(logits[:, 1:]) * 127.5], dim=1)
        torch.testing.assert_close(output, expected, rtol=0.0, atol=1e-5)


class TestUnconstrainedLabHead:
    def test_should_escape_the_lab_ranges_when_the_head_is_removed(self) -> None:
        network = LabProjectorNetwork(input_dim=4, hidden_dim_1=4, hidden_dim_2=3, constrain_to_lab=False)
        with torch.no_grad():
            network.network[-1].bias.fill_(500.0)

        output = network(torch.zeros(2, 4))

        assert torch.all(output > 127.5)

    def test_should_stay_inside_the_lab_ranges_when_the_head_is_kept(self) -> None:
        network = LabProjectorNetwork(input_dim=4, hidden_dim_1=4, hidden_dim_2=3, constrain_to_lab=True)
        with torch.no_grad():
            network.network[-1].bias.fill_(500.0)

        output = network(torch.zeros(2, 4))

        assert torch.all(output[:, 0] <= 100.0) and torch.all(output[:, 1:].abs() <= 127.5)

    def test_should_expose_unclamped_coordinates_when_the_mapper_head_is_removed(self) -> None:
        mapper = PyTorchColorMapper(input_dim=4, hidden_dim_1=4, hidden_dim_2=3, seed=4, constrain_to_lab=False)
        with torch.no_grad():
            mapper.network.network[-1].bias.fill_(500.0)

        coordinates = mapper.embed_batch_to_coordinates(np.zeros((2, 4), dtype=np.float32))

        assert np.all(coordinates > 127.5)


class TestInjectedStructureObjective:
    def test_should_default_to_the_cosine_centred_objective(self) -> None:
        mapper = PyTorchColorMapper(input_dim=4, device="cpu")

        assert mapper.structure_objective is cosine_centred

    def test_should_delegate_the_structure_loss_to_the_injected_objective(self) -> None:
        mapper = PyTorchColorMapper(input_dim=4, seed=6, structure_objective=delta_e_correlation)
        batch = torch.tensor(np.random.default_rng(2).normal(size=(5, 4)), dtype=torch.float32)
        mapper.network.eval()

        with torch.no_grad():
            loss = mapper._structure_loss(batch)
            expected = delta_e_correlation(mapper.network(batch), batch)

        assert loss.item() == pytest.approx(expected.item(), abs=1e-7)


class TestPyTorchColorMapper:
    def test_should_initialize_mapper(self) -> None:
        mapper = PyTorchColorMapper(input_dim=10, hidden_dim_1=8, hidden_dim_2=4, dropout_rate=0.2)

        assert mapper.network is not None
        assert isinstance(mapper.device, torch.device)

    def test_should_embed_to_the_network_output_clipped_to_the_lab_ranges(self) -> None:
        mapper = PyTorchColorMapper(input_dim=10, device="cpu", seed=3)
        with torch.no_grad():
            mapper.network.network[-1].bias[1] = 500.0
        embedding = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=np.float32)

        result = mapper.embed_to_lab(embedding)

        mapper.network.eval()
        with torch.no_grad():
            network_output = mapper.network(torch.from_numpy(embedding).unsqueeze(0))[0].numpy()
        expected = np.clip(network_output, [0.0, -128.0, -128.0], [100.0, 127.0, 127.0])
        assert result.to_tuple() == pytest.approx(tuple(expected), abs=1e-5)

    def test_should_embed_batch_to_lab(self) -> None:
        mapper = PyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = np.array(
            [
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
                [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
            ],
            dtype=np.float32,
        )

        results = mapper.embed_batch_to_lab(embeddings)

        assert len(results) == 2
        assert all(isinstance(color, LabColor) for color in results)

    def test_should_reduce_structure_loss_when_trained_on_seeded_batch(self) -> None:
        mapper = PyTorchColorMapper(input_dim=10, device="cpu", seed=0)
        embeddings = _seeded_embeddings(0, 50)
        loss_before = _structure_loss_on(mapper, embeddings)

        mapper.train(embeddings, epochs=100, learning_rate=0.01)

        loss_after = _structure_loss_on(mapper, embeddings)
        assert loss_after < loss_before, f"training did not reduce structure loss: {loss_after} !< {loss_before}"

    def test_should_save_weights(self, tmp_path: Path) -> None:
        mapper = PyTorchColorMapper(input_dim=10, device="cpu")
        save_path = tmp_path / "model.pth"

        mapper.save_weights(str(save_path))

        assert save_path.exists()

    def test_should_reproduce_saved_outputs_when_weights_are_reloaded(self, tmp_path: Path) -> None:
        mapper = PyTorchColorMapper(input_dim=10, device="cpu", seed=1)
        embeddings = _seeded_embeddings(1, 4)
        save_path = tmp_path / "model.pth"
        mapper.save_weights(str(save_path))
        expected = [color.to_tuple() for color in mapper.embed_batch_to_lab(embeddings)]

        reloaded = PyTorchColorMapper(input_dim=10, device="cpu", seed=2)
        reloaded.load_weights(str(save_path))

        actual = [color.to_tuple() for color in reloaded.embed_batch_to_lab(embeddings)]
        assert actual == expected

    def test_should_remove_generate_targets_when_objective_is_structure_preserving(self) -> None:
        assert not hasattr(PyTorchColorMapper, "_generate_targets")

    def test_should_map_near_duplicate_inputs_to_near_identical_lab_when_trained(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.standard_normal(16).astype(np.float32)
        near_duplicate = base + rng.standard_normal(16).astype(np.float32) * 0.01
        others = rng.standard_normal((10, 16)).astype(np.float32)
        embeddings = np.vstack([base, near_duplicate, others]).astype(np.float32)
        mapper = PyTorchColorMapper(input_dim=16, device="cpu")

        mapper.train(embeddings, epochs=300, learning_rate=0.01)

        first = mapper.embed_to_lab(embeddings[0])
        second = mapper.embed_to_lab(embeddings[1])
        assert delta_e(first, second) < 5.0

    def test_should_separate_dissimilar_inputs_when_trained(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.standard_normal(16).astype(np.float32)
        near_duplicate = base + rng.standard_normal(16).astype(np.float32) * 0.01
        others = rng.standard_normal((10, 16)).astype(np.float32)
        embeddings = np.vstack([base, near_duplicate, others]).astype(np.float32)
        mapper = PyTorchColorMapper(input_dim=16, device="cpu")

        mapper.train(embeddings, epochs=300, learning_rate=0.01)

        anchor = mapper.embed_to_lab(embeddings[0])
        dissimilar = mapper.embed_to_lab(embeddings[5])
        assert delta_e(anchor, dissimilar) > 20.0

    def test_should_produce_finite_structure_loss_when_batch_is_typical(self) -> None:
        torch.manual_seed(0)
        mapper = PyTorchColorMapper(input_dim=10, device="cpu")
        batch = torch.randn(8, 10)

        loss = mapper._structure_loss(batch)

        assert torch.isfinite(loss) and loss.item() >= 0.0

    def test_should_return_zero_structure_loss_when_batch_has_single_sample(self) -> None:
        mapper = PyTorchColorMapper(input_dim=10, device="cpu")
        batch = torch.randn(1, 10)

        loss = mapper._structure_loss(batch)

        assert loss.item() == 0.0

    def test_should_use_cpu_when_cuda_not_available(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            mapper = PyTorchColorMapper(device="cuda")

        assert mapper.device.type == "cpu"

    def test_should_produce_valid_color_when_trained_on_small_batch(self) -> None:
        mapper = PyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = _seeded_embeddings(42, 5)

        mapper.train(embeddings, epochs=1, learning_rate=0.001)

        assert isinstance(mapper.embed_to_lab(embeddings[0]), LabColor)

    def test_should_log_loss_when_epoch_count_reaches_ten(self, caplog: pytest.LogCaptureFixture) -> None:
        mapper = PyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = _seeded_embeddings(42, 20)

        with caplog.at_level(logging.INFO):
            mapper.train(embeddings, epochs=10, learning_rate=0.001)

        assert "Epoch [10/10]" in caplog.text

    def test_should_correlate_embedding_similarity_with_color_proximity_when_trained(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.standard_normal(16).astype(np.float32)
        near_duplicate = base + rng.standard_normal(16).astype(np.float32) * 0.01
        others = rng.standard_normal((10, 16)).astype(np.float32)
        embeddings = np.vstack([base, near_duplicate, others]).astype(np.float32)
        mapper = PyTorchColorMapper(input_dim=16, device="cpu", seed=0)

        mapper.train(embeddings, epochs=300, learning_rate=0.01)

        correlation = _embedding_color_rank_correlation(mapper, embeddings)
        assert abs(correlation) >= 0.5, f"structure preservation too weak: |rho|={abs(correlation)} < 0.5"

    def test_should_reproduce_lab_output_when_same_seed(self) -> None:
        embedding = np.arange(10, dtype=np.float32)

        first = PyTorchColorMapper(input_dim=10, device="cpu", seed=123).embed_to_lab(embedding)
        second = PyTorchColorMapper(input_dim=10, device="cpu", seed=123).embed_to_lab(embedding)

        assert first.to_tuple() == second.to_tuple()

    def test_should_reproduce_batch_lab_outputs_when_same_mapper_maps_twice(self) -> None:
        mapper = PyTorchColorMapper(input_dim=10, device="cpu", seed=123)
        batch = np.random.default_rng(0).standard_normal((3, 10)).astype(np.float32)

        first = [color.to_tuple() for color in mapper.embed_batch_to_lab(batch)]
        second = [color.to_tuple() for color in mapper.embed_batch_to_lab(batch)]

        assert first == second

    def test_should_capture_one_checkpoint_per_epoch(self) -> None:
        mapper = PyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = _seeded_embeddings(42, 12)

        mapper.train(embeddings, epochs=3, learning_rate=0.001)

        assert len(mapper.epoch_checkpoints()) == 3

    def test_should_restore_checkpoint_weights_deterministically(self) -> None:
        mapper = PyTorchColorMapper(input_dim=10, device="cpu", seed=5)
        embeddings = _seeded_embeddings(5, 12)
        mapper.train(embeddings, epochs=2, learning_rate=0.05)
        embedding = np.arange(10, dtype=np.float32)

        mapper.restore_checkpoint(mapper.epoch_checkpoints()[0])
        first = mapper.embed_to_lab(embedding)
        mapper.restore_checkpoint(mapper.epoch_checkpoints()[0])
        second = mapper.embed_to_lab(embedding)

        assert first.to_tuple() == second.to_tuple()


class TestTrainingInputValidation:
    @pytest.mark.parametrize("epochs", [0, -1])
    def test_should_raise_when_epochs_is_below_one(self, epochs: int) -> None:
        mapper = PyTorchColorMapper(input_dim=10, device="cpu")

        with pytest.raises(ValueError, match=f"epochs must be at least 1, got {epochs}"):
            mapper.train(_seeded_embeddings(0, 4), epochs=epochs, learning_rate=0.001)

    def test_should_raise_when_there_are_no_embeddings(self) -> None:
        mapper = PyTorchColorMapper(input_dim=10, device="cpu")

        with pytest.raises(ValueError, match="at least one embedding"):
            mapper.train(np.empty((0, 10), dtype=np.float32), epochs=1, learning_rate=0.001)

    @pytest.mark.parametrize("non_finite", [float("nan"), float("inf"), float("-inf")])
    def test_should_raise_when_an_embedding_cell_is_not_finite(self, non_finite: float) -> None:
        mapper = PyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = _seeded_embeddings(0, 4)
        embeddings[2, 7] = non_finite

        expected_message = f"embeddings must be finite, got {non_finite} at index (2, 7); non-finite cells: 1"
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            mapper.train(embeddings, epochs=1, learning_rate=0.001)

    @pytest.mark.parametrize("non_finite_loss", [float("nan"), float("inf"), float("-inf")])
    def test_should_raise_without_recording_a_checkpoint_when_an_epoch_loss_is_not_finite(
        self, non_finite_loss: float
    ) -> None:
        mapper = PyTorchColorMapper(input_dim=10, device="cpu", structure_objective=_constant_loss(non_finite_loss))

        with pytest.raises(ValueError, match="epoch 1/2 mean loss is not finite"):
            mapper.train(_seeded_embeddings(0, 4), epochs=2, learning_rate=0.001)

        assert mapper.epoch_checkpoints() == []
