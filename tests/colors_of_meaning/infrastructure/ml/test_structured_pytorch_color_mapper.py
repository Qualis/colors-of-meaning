import logging
import math
import re
import warnings

import numpy as np
import pytest
import torch
from pathlib import Path
from pytest_mock import MockerFixture
from sklearn.exceptions import ConvergenceWarning
from typing import Dict, List
from unittest.mock import patch

from colors_of_meaning.infrastructure.ml.structured_pytorch_color_mapper import (
    StructuredPyTorchColorMapper,
)
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.concreteness_lexicon import ConcretenessLexicon

pytestmark = pytest.mark.usefixtures("isolated_torch_rng")


class _StubLexicon(ConcretenessLexicon):
    def __init__(self, scores: Dict[str, float]) -> None:
        self._scores = scores

    def score(self, text: str) -> float:
        return self._scores.get(text, 3.0)


def _circular_distance(first: float, second: float) -> float:
    delta = abs(first - second) % (2.0 * np.pi)
    return min(delta, 2.0 * np.pi - delta)


def _structured_loss_on(mapper: StructuredPyTorchColorMapper, embeddings: np.ndarray) -> float:
    hue_targets, lightness_targets, chroma_targets = mapper._prepare_targets(embeddings)
    mapper.network.eval()
    with torch.no_grad():
        pred_lightness, pred_hue, pred_chroma = mapper.network.forward_structured(
            torch.tensor(embeddings, dtype=torch.float32)
        )
        loss = mapper._compute_loss(
            pred_lightness, pred_hue, pred_chroma, lightness_targets, hue_targets, chroma_targets
        )
    return loss.item()


def _seeded_embeddings(seed: int, rows: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((rows, 10)).astype(np.float32)


def _projector_state(mapper: StructuredPyTorchColorMapper) -> Dict[str, torch.Tensor]:
    return {key: value.clone() for key, value in mapper.network.state_dict().items()}


def _same_state(first: Dict[str, torch.Tensor], second: Dict[str, torch.Tensor]) -> bool:
    return first.keys() == second.keys() and all(torch.equal(first[key], second[key]) for key in first)


def _report_scripted_epoch_losses(
    mapper: StructuredPyTorchColorMapper, mocker: MockerFixture, losses: List[float]
) -> None:
    real_train_epoch = mapper._train_epoch
    scripted_losses = iter(losses)

    def train_then_report_scripted_loss(*args: object) -> float:
        real_train_epoch(*args)
        return next(scripted_losses)

    mocker.patch.object(mapper, "_train_epoch", side_effect=train_then_report_scripted_loss)


def _scaled_copies_of_two_rows() -> np.ndarray:
    first, second = _seeded_embeddings(11, 2)
    return np.vstack([first, 2.0 * first, 4.0 * first, 0.5 * first, second, 8.0 * second]).astype(np.float32)


class TestStructuredPyTorchColorMapper:
    def test_should_initialize_mapper(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")

        assert mapper.network is not None
        assert isinstance(mapper.device, torch.device)

    def test_should_embed_to_lab(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        embedding = _seeded_embeddings(42, 1)[0]

        result = mapper.embed_to_lab(embedding)

        assert isinstance(result, LabColor)

    def test_should_embed_to_the_network_output_clipped_to_the_lab_ranges(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", seed=3)
        with torch.no_grad():
            mapper.network.chroma_head[0].bias.fill_(500.0)
            mapper.network.hue_head.bias.copy_(torch.tensor([500.0, 0.0]))
        embedding = _seeded_embeddings(0, 1)[0]

        result = mapper.embed_to_lab(embedding)

        mapper.network.eval()
        with torch.no_grad():
            network_output = mapper.network(torch.from_numpy(embedding).unsqueeze(0))[0].numpy()
        expected = np.clip(network_output, [0.0, -128.0, -128.0], [100.0, 127.0, 127.0])
        assert result.to_tuple() == pytest.approx(tuple(expected), abs=1e-5)

    def test_should_embed_batch_to_lab(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = _seeded_embeddings(42, 5)

        results = mapper.embed_batch_to_lab(embeddings)

        assert len(results) == 5

    def test_should_return_lab_colors_for_batch(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = _seeded_embeddings(42, 3)

        results = mapper.embed_batch_to_lab(embeddings)

        assert all(isinstance(color, LabColor) for color in results)

    def test_should_reduce_structured_loss_when_trained_on_seeded_batch(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=3, seed=0)
        embeddings = _seeded_embeddings(42, 20)
        loss_before = _structured_loss_on(mapper, embeddings)

        mapper.train(embeddings, epochs=30, learning_rate=0.01)

        loss_after = _structured_loss_on(mapper, embeddings)
        assert loss_after < loss_before, f"training did not reduce structured loss: {loss_after} !< {loss_before}"

    def test_should_save_weights(self, tmp_path: Path) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        save_path = tmp_path / "model.pth"

        mapper.save_weights(str(save_path))

        assert save_path.exists()

    def test_should_reproduce_saved_outputs_when_weights_are_reloaded(self, tmp_path: Path) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", seed=1)
        embeddings = _seeded_embeddings(42, 4)
        save_path = tmp_path / "model.pth"
        mapper.save_weights(str(save_path))
        expected = [color.to_tuple() for color in mapper.embed_batch_to_lab(embeddings)]

        reloaded = StructuredPyTorchColorMapper(input_dim=10, device="cpu", seed=2)
        reloaded.load_weights(str(save_path))

        actual = [color.to_tuple() for color in reloaded.embed_batch_to_lab(embeddings)]
        assert actual == expected

    def test_should_use_cpu_when_cuda_not_available(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            mapper = StructuredPyTorchColorMapper(device="cuda")

        assert mapper.device.type == "cpu"

    def test_should_store_loss_weights(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, alpha=2.0, beta=0.5, gamma=1.5, device="cpu")

        assert (mapper.alpha, mapper.beta, mapper.gamma) == (2.0, 0.5, 1.5)

    def test_should_store_num_clusters(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, num_clusters=32, device="cpu")

        assert mapper.num_clusters == 32

    def test_should_produce_valid_color_when_trained_on_small_batch(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=2)
        embeddings = _seeded_embeddings(42, 5)

        mapper.train(embeddings, epochs=1, learning_rate=0.001)

        assert isinstance(mapper.embed_to_lab(embeddings[0]), LabColor)

    def test_should_log_loss_when_epoch_count_reaches_ten(self, caplog: pytest.LogCaptureFixture) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=3)
        embeddings = _seeded_embeddings(42, 20)

        with caplog.at_level(logging.INFO):
            mapper.train(embeddings, epochs=10, learning_rate=0.001)

        assert "Epoch [10/10]" in caplog.text

    def test_should_restore_the_trained_weights_when_one_epoch_runs(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=3, seed=5)
        initial_state = _projector_state(mapper)

        mapper.train(_seeded_embeddings(5, 20), epochs=1, learning_rate=0.01)

        assert _same_state(_projector_state(mapper), mapper.epoch_checkpoints()[0])
        assert not _same_state(_projector_state(mapper), initial_state)

    def test_should_reproduce_lab_output_when_same_seed(self) -> None:
        embedding = np.arange(10, dtype=np.float32)

        first = StructuredPyTorchColorMapper(input_dim=10, device="cpu", seed=321).embed_to_lab(embedding)
        second = StructuredPyTorchColorMapper(input_dim=10, device="cpu", seed=321).embed_to_lab(embedding)

        assert first.to_tuple() == second.to_tuple()

    def test_should_capture_one_checkpoint_per_epoch(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=3)
        embeddings = _seeded_embeddings(42, 20)

        mapper.train(embeddings, epochs=4, learning_rate=0.001)

        assert len(mapper.epoch_checkpoints()) == 4

    def test_should_restore_checkpoint_weights_deterministically(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=3, seed=8)
        embeddings = _seeded_embeddings(42, 20)
        mapper.train(embeddings, epochs=3, learning_rate=0.01)
        embedding = np.arange(10, dtype=np.float32)

        mapper.restore_checkpoint(mapper.epoch_checkpoints()[0])
        first = mapper.embed_to_lab(embedding)
        mapper.restore_checkpoint(mapper.epoch_checkpoints()[0])
        second = mapper.embed_to_lab(embedding)

        assert first.to_tuple() == second.to_tuple()


class TestStructuredTargetDerivation:
    def test_should_derive_hue_targets(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=3)
        embeddings = _seeded_embeddings(42, 20)

        targets = mapper._derive_hue_targets(embeddings)

        assert targets.shape == (20, 1)

    def test_should_derive_hue_targets_in_valid_range(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=3)
        embeddings = _seeded_embeddings(42, 20)

        targets = mapper._derive_hue_targets(embeddings)

        assert torch.all(targets >= 0)
        assert torch.all(targets < 2 * np.pi)

    def test_should_derive_lightness_targets(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = _seeded_embeddings(42, 20)

        targets = mapper._derive_lightness_targets(embeddings)

        assert targets.shape == (20, 1)

    def test_should_derive_lightness_targets_in_valid_range(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = _seeded_embeddings(42, 20)

        targets = mapper._derive_lightness_targets(embeddings)

        assert torch.all(targets >= 0)
        assert torch.all(targets <= 100)

    def test_should_derive_chroma_targets(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", max_chroma=128.0)
        embeddings = _seeded_embeddings(42, 20)

        targets = mapper._derive_chroma_targets(embeddings)

        assert targets.shape == (20, 1)

    def test_should_derive_chroma_targets_in_valid_range(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", max_chroma=128.0)
        embeddings = _seeded_embeddings(42, 20)

        targets = mapper._derive_chroma_targets(embeddings)

        assert torch.all(targets >= 0)
        assert torch.all(targets <= 128.0)

    def test_should_handle_constant_embeddings_for_lightness(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = np.ones((20, 10), dtype=np.float32)

        targets = mapper._derive_lightness_targets(embeddings)

        assert torch.all(targets == 50.0)

    def test_should_handle_constant_embeddings_for_chroma(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", max_chroma=128.0)
        embeddings = np.ones((20, 10), dtype=np.float32)

        targets = mapper._derive_chroma_targets(embeddings)

        assert torch.all(targets == 64.0)

    def test_should_derive_the_hue_target_first_when_deriving_all_targets(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=3)
        embeddings = _seeded_embeddings(0, 20)

        hue, _, _ = mapper._derive_targets(embeddings)

        assert torch.equal(hue, mapper._derive_hue_targets(embeddings))

    def test_should_derive_neutral_lightness_then_half_chroma_when_no_side_information_is_set(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=3, max_chroma=128.0)

        _, lightness, chroma = mapper._derive_targets(_seeded_embeddings(0, 20))

        assert (lightness.squeeze(1).tolist(), chroma.squeeze(1).tolist()) == ([50.0] * 20, [64.0] * 20)

    def test_should_limit_clusters_to_sample_count(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=100)
        embeddings = _seeded_embeddings(0, 5)

        targets = mapper._derive_hue_targets(embeddings)

        assert targets.shape == (5, 1)

    def test_should_use_one_cluster_per_distinct_direction_when_rows_are_scaled_copies(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=3)

        targets = mapper._derive_hue_targets(_scaled_copies_of_two_rows()).squeeze(1)

        assert sorted(set(targets.tolist())) == pytest.approx([0.0, math.pi])

    def test_should_train_without_a_convergence_warning_when_rows_are_scaled_copies(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=3)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            mapper.train(_scaled_copies_of_two_rows(), epochs=1, learning_rate=0.001)

        assert ConvergenceWarning not in {warning.category for warning in caught}


class TestStructuredLossComputation:
    def test_should_sum_the_hue_lightness_and_chroma_terms_when_weights_are_one(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")

        pred_l = torch.tensor([[50.0]])
        pred_hue = torch.tensor([[1.0]])
        pred_chroma = torch.tensor([[64.0]])
        target_l = torch.tensor([[60.0]])
        target_hue = torch.tensor([[1.5]])
        target_chroma = torch.tensor([[70.0]])

        loss = mapper._compute_loss(pred_l, pred_hue, pred_chroma, target_l, target_hue, target_chroma)

        assert loss.item() == pytest.approx(136.12242, rel=1e-5)

    def test_should_return_zero_loss_for_matching_values(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")

        pred_l = torch.tensor([[50.0]])
        pred_hue = torch.tensor([[1.0]])
        pred_chroma = torch.tensor([[64.0]])

        loss = mapper._compute_loss(pred_l, pred_hue, pred_chroma, pred_l, pred_hue, pred_chroma)

        assert loss.item() < 1e-6

    def test_should_weight_loss_components(self) -> None:
        mapper_high_alpha = StructuredPyTorchColorMapper(input_dim=10, device="cpu", alpha=10.0, beta=0.0, gamma=0.0)
        mapper_low_alpha = StructuredPyTorchColorMapper(input_dim=10, device="cpu", alpha=1.0, beta=0.0, gamma=0.0)

        pred_l = torch.tensor([[50.0]])
        pred_hue = torch.tensor([[0.0]])
        pred_chroma = torch.tensor([[64.0]])
        target_l = torch.tensor([[50.0]])
        target_hue = torch.tensor([[1.0]])
        target_chroma = torch.tensor([[64.0]])

        loss_high = mapper_high_alpha._compute_loss(pred_l, pred_hue, pred_chroma, target_l, target_hue, target_chroma)
        loss_low = mapper_low_alpha._compute_loss(pred_l, pred_hue, pred_chroma, target_l, target_hue, target_chroma)

        assert loss_high.item() > loss_low.item()


class TestStructuredCheckpointing:
    def test_should_keep_previous_best_when_loss_not_improved(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        previous_best = {"marker": 1}

        result = mapper._checkpoint_if_improved(avg_loss=5.0, best_loss=1.0, best_state=previous_best)

        assert result == (1.0, previous_best)

    def test_should_restore_the_lowest_loss_epoch_when_training_ends(self, mocker: MockerFixture) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=3, seed=5)
        _report_scripted_epoch_losses(mapper, mocker, [5.0, 3.0, 1.0, 2.0, 4.0, 6.0])

        mapper.train(_seeded_embeddings(5, 20), epochs=6, learning_rate=0.02)

        assert _same_state(_projector_state(mapper), mapper.epoch_checkpoints()[2])


class TestStructuredSideInformation:
    def test_should_store_sentiment_scores_when_set(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")

        mapper.set_sentiment_scores(np.array([0.0, 1.0]))

        assert mapper._sentiment_scores is not None

    def test_should_store_training_texts_when_set(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")

        mapper.set_training_texts(["hello", "world"])

        assert mapper._training_texts == ["hello", "world"]

    def test_should_default_lexicon_when_not_injected(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")

        assert mapper._concreteness_lexicon is not None

    def test_should_raise_when_sentiment_length_mismatches_embeddings(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=2)
        embeddings = _seeded_embeddings(42, 4)
        mapper.set_sentiment_scores(np.array([0.0, 1.0]))

        with pytest.raises(ValueError):
            mapper.train(embeddings, epochs=1, learning_rate=0.001)

    def test_should_raise_when_text_length_mismatches_embeddings(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=2)
        embeddings = _seeded_embeddings(42, 4)
        mapper.set_training_texts(["a", "b"])

        with pytest.raises(ValueError):
            mapper.train(embeddings, epochs=1, learning_rate=0.001)

    def test_should_train_when_sentiment_and_texts_match_embeddings(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=2)
        embeddings = _seeded_embeddings(42, 4)
        mapper.set_sentiment_scores(np.array([0.0, 1.0, 0.0, 1.0]))
        mapper.set_training_texts(["a", "b", "c", "d"])

        mapper.train(embeddings, epochs=1, learning_rate=0.001)

        assert isinstance(mapper.embed_to_lab(embeddings[0]), LabColor)


class TestSentimentDrivenLightness:
    def test_should_increase_lightness_when_sentiment_is_more_positive(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = np.zeros((4, 10), dtype=np.float32)

        mapper.set_sentiment_scores(np.array([0.1, 0.2, 0.1, 0.2]))
        low = mapper._derive_lightness_targets(embeddings).mean().item()
        mapper.set_sentiment_scores(np.array([0.8, 0.9, 0.8, 0.9]))
        high = mapper._derive_lightness_targets(embeddings).mean().item()

        assert high > low

    def test_should_map_negative_and_positive_labels_to_distinct_bands_when_sentiment_is_binary(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = np.zeros((4, 10), dtype=np.float32)
        mapper.set_sentiment_scores(np.array([0, 1, 0, 1]))

        targets = mapper._derive_lightness_targets(embeddings).squeeze(1)

        assert torch.all(targets[[0, 2]] < 50.0) and torch.all(targets[[1, 3]] > 50.0)
        assert torch.all(targets >= 0) and torch.all(targets <= 100.0)

    def test_should_return_neutral_lightness_when_no_sentiment_is_set(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = _seeded_embeddings(42, 5)

        targets = mapper._derive_lightness_targets(embeddings)

        assert torch.all(targets == 50.0)

    def test_should_keep_lightness_in_valid_range_when_sentiment_is_extreme(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = np.zeros((3, 10), dtype=np.float32)
        mapper.set_sentiment_scores(np.array([-5.0, 0.5, 9.0]))

        targets = mapper._derive_lightness_targets(embeddings)

        assert torch.all(targets >= 0) and torch.all(targets <= 100.0)

    def test_should_not_use_embedding_mean_for_lightness_when_sentiment_is_set(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        embeddings = np.vstack([np.full(10, -3.0, dtype=np.float32), np.full(10, 7.0, dtype=np.float32)])
        mapper.set_sentiment_scores(np.array([0.5, 0.5]))

        targets = mapper._derive_lightness_targets(embeddings).squeeze(1)

        assert torch.allclose(targets[0], targets[1])


class TestConcretenessDrivenChroma:
    def test_should_give_higher_chroma_to_concrete_text_than_abstract_text_when_scored(self) -> None:
        lexicon = _StubLexicon({"concrete": 5.0, "abstract": 1.0})
        mapper = StructuredPyTorchColorMapper(
            input_dim=10, device="cpu", max_chroma=128.0, concreteness_lexicon=lexicon
        )
        embeddings = np.zeros((2, 10), dtype=np.float32)
        mapper.set_training_texts(["concrete", "abstract"])

        targets = mapper._derive_chroma_targets(embeddings).squeeze(1)

        assert targets[0] > targets[1]

    def test_should_return_neutral_chroma_when_text_is_out_of_vocabulary(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", max_chroma=128.0)
        embeddings = np.zeros((1, 10), dtype=np.float32)
        mapper.set_training_texts(["zzqqx vvwwk"])

        targets = mapper._derive_chroma_targets(embeddings)

        assert torch.all(targets == 64.0)

    def test_should_return_neutral_chroma_when_no_text_is_set(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", max_chroma=128.0)
        embeddings = _seeded_embeddings(42, 5)

        targets = mapper._derive_chroma_targets(embeddings)

        assert torch.all(targets == 64.0)

    def test_should_keep_chroma_in_valid_range_when_concreteness_is_extreme(self) -> None:
        lexicon = _StubLexicon({"a": 99.0, "b": -7.0})
        mapper = StructuredPyTorchColorMapper(
            input_dim=10, device="cpu", max_chroma=128.0, concreteness_lexicon=lexicon
        )
        embeddings = np.zeros((2, 10), dtype=np.float32)
        mapper.set_training_texts(["a", "b"])

        targets = mapper._derive_chroma_targets(embeddings)

        assert torch.all(targets >= 0) and torch.all(targets <= 128.0)


class TestSemanticHueOrdering:
    def test_should_assign_adjacent_hues_to_nearest_centroid_clusters_when_ordering_by_centroid(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        centers = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)

        ranks = mapper._order_clusters_by_centroid(centers)
        angles = 2.0 * np.pi * ranks / len(centers)

        assert _circular_distance(angles[0], angles[1]) < _circular_distance(angles[0], angles[2])

    def test_should_order_clusters_deterministically_when_seed_is_fixed(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        centers = np.random.default_rng(42).standard_normal((5, 4)).astype(np.float32)

        first = mapper._order_clusters_by_centroid(centers)
        second = mapper._order_clusters_by_centroid(centers)

        assert np.array_equal(first, second)

    def test_should_assign_single_rank_when_one_cluster(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu")
        centers = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)

        ranks = mapper._order_clusters_by_centroid(centers)

        assert np.array_equal(ranks, np.zeros(1, dtype=np.int64))


class TestStructuredTrainingInputValidation:
    @pytest.mark.parametrize("epochs", [0, -1])
    def test_should_raise_when_epochs_is_below_one(self, epochs: int) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=2)

        with pytest.raises(ValueError, match=f"epochs must be at least 1, got {epochs}"):
            mapper.train(_seeded_embeddings(0, 4), epochs=epochs, learning_rate=0.001)

    def test_should_raise_when_there_are_no_embeddings(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=2)

        with pytest.raises(ValueError, match="at least one embedding"):
            mapper.train(np.empty((0, 10), dtype=np.float32), epochs=1, learning_rate=0.001)

    @pytest.mark.parametrize("non_finite", [float("nan"), float("inf"), float("-inf")])
    def test_should_raise_when_an_embedding_cell_is_not_finite(self, non_finite: float) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=2)
        embeddings = _seeded_embeddings(0, 4)
        embeddings[3, 0] = non_finite

        expected_message = f"embeddings must be finite, got {non_finite} at index (3, 0); non-finite cells: 1"
        with pytest.raises(ValueError, match=re.escape(expected_message)):
            mapper.train(embeddings, epochs=1, learning_rate=0.001)

    def test_should_raise_without_recording_a_checkpoint_when_an_epoch_loss_is_not_finite(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=10, device="cpu", num_clusters=2, alpha=float("nan"))

        with pytest.raises(ValueError, match="epoch 1/2 mean loss is not finite"):
            mapper.train(_seeded_embeddings(0, 4), epochs=2, learning_rate=0.001)

        assert mapper.epoch_checkpoints() == []
