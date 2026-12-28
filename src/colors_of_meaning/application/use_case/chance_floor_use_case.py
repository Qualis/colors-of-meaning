import logging
from typing import List, Optional

from colors_of_meaning.domain.model.chance_floor import ChanceFloor
from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository
from colors_of_meaning.shared.correlation_id import current_correlation_id

logger = logging.getLogger(__name__)


class ChanceFloorUseCase:
    def __init__(
        self, dataset_repository: DatasetRepository, train_split: str = "train", test_split: str = "test"
    ) -> None:
        self.dataset_repository = dataset_repository
        self.train_split = train_split
        self.test_split = test_split

    def execute(
        self,
        k_values: List[int],
        max_samples: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> ChanceFloor:
        train_samples = self.dataset_repository.get_samples(split=self.train_split, max_samples=max_samples, seed=seed)
        test_samples = self.dataset_repository.get_samples(split=self.test_split, max_samples=max_samples, seed=seed)
        reference_labels = [sample.label for sample in train_samples]
        query_labels = [sample.label for sample in test_samples]

        floor = ChanceFloor.from_labels(reference_labels, query_labels, k_values)

        logger.info(
            "Computed chance floor",
            extra={
                "correlation_id": current_correlation_id(),
                "dataset": type(self.dataset_repository).__name__,
                "reference_count": len(reference_labels),
                "query_count": len(query_labels),
                "accuracy": floor.accuracy,
                "majority_class_accuracy": floor.majority_class_accuracy,
                "mrr": floor.mrr,
                "recall_at_k": floor.recall_at_k,
            },
        )
        return floor
