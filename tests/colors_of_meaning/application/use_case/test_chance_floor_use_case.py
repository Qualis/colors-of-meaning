import logging
from typing import List

import pytest
from unittest.mock import Mock, call

from colors_of_meaning.application.use_case.chance_floor_use_case import ChanceFloorUseCase
from colors_of_meaning.domain.model.chance_floor import ChanceFloor
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample

USE_CASE_LOGGER = "colors_of_meaning.application.use_case.chance_floor_use_case"


def _samples(labels: List[int], split: str) -> List[EvaluationSample]:
    return [EvaluationSample(text=f"{split}-{index}", label=label, split=split) for index, label in enumerate(labels)]


def _repository() -> Mock:
    repository = Mock()
    repository.get_samples.side_effect = [_samples([0, 0, 1, 1], "train"), _samples([0, 1, 1], "test")]
    return repository


def _floor_records(caplog: pytest.LogCaptureFixture) -> List[logging.LogRecord]:
    return [record for record in caplog.records if record.getMessage() == "Computed chance floor"]


class TestChanceFloorUseCase:
    def test_should_load_both_splits_with_the_given_budget_and_seed_when_executed(self) -> None:
        repository = _repository()

        ChanceFloorUseCase(repository).execute(k_values=[1, 5], max_samples=600, seed=42)

        assert repository.get_samples.call_args_list == [
            call(split="train", max_samples=600, seed=42),
            call(split="test", max_samples=600, seed=42),
        ]

    def test_should_draw_the_given_split_names_when_the_use_case_is_built_with_them(self) -> None:
        repository = _repository()

        ChanceFloorUseCase(repository, train_split="validation", test_split="train").execute(
            k_values=[1], max_samples=600, seed=42
        )

        assert repository.get_samples.call_args_list == [
            call(split="validation", max_samples=600, seed=42),
            call(split="train", max_samples=600, seed=42),
        ]

    def test_should_return_the_floor_of_the_reference_and_query_labels_when_executed(self) -> None:
        floor = ChanceFloorUseCase(_repository()).execute(k_values=[1, 5], max_samples=600, seed=42)

        assert floor == ChanceFloor.from_labels([0, 0, 1, 1], [0, 1, 1], [1, 5])

    def test_should_log_the_floor_with_a_correlation_id_when_executed(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.INFO, logger=USE_CASE_LOGGER):
            ChanceFloorUseCase(_repository()).execute(k_values=[1], max_samples=None, seed=None)

        assert vars(_floor_records(caplog)[0]).get("correlation_id")

    def test_should_log_the_reference_and_query_counts_when_executed(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.INFO, logger=USE_CASE_LOGGER):
            ChanceFloorUseCase(_repository()).execute(k_values=[1], max_samples=None, seed=None)

        record = vars(_floor_records(caplog)[0])
        assert (record["reference_count"], record["query_count"]) == (4, 3)
