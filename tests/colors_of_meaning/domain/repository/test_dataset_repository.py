from typing import List, Optional

import pytest
from assertpy import assert_that

from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository


class SeededStubDatasetRepository(DatasetRepository):
    def get_samples(
        self,
        split: str,
        max_samples: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> List[EvaluationSample]:
        return [EvaluationSample(text=f"{split}-{seed}", label=0, split=split)]

    def get_label_names(self) -> List[str]:
        return ["class_0"]

    def get_num_classes(self) -> int:
        return 1


class TestDatasetRepositoryPort:
    def test_should_accept_seed_keyword_when_get_samples_is_called(self) -> None:
        repository = SeededStubDatasetRepository()

        result = repository.get_samples("train", max_samples=1, seed=7)

        assert_that(result[0].text).is_equal_to("train-7")

    def test_should_refuse_instantiation_when_the_port_is_used_directly(self) -> None:
        with pytest.raises(TypeError, match="abstract"):
            DatasetRepository()  # type: ignore

    def test_should_declare_the_three_dataset_queries_as_abstract_when_the_port_is_inspected(self) -> None:
        assert_that(DatasetRepository.__abstractmethods__).is_equal_to(
            frozenset({"get_samples", "get_label_names", "get_num_classes"})
        )
