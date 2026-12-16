from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class EvaluationResult:
    accuracy: float
    macro_f1: float
    recall_at_k: Dict[int, float]
    mrr: float
    bits_per_token: Optional[float] = None
    representation_bits_per_document: Optional[float] = None

    def __post_init__(self) -> None:
        self._validate_metric("accuracy", self.accuracy)
        self._validate_metric("macro_f1", self.macro_f1)
        self._validate_metric("mrr", self.mrr)
        self._validate_recall_at_k()
        self._validate_non_negative("bits_per_token", self.bits_per_token)
        self._validate_non_negative("representation_bits_per_document", self.representation_bits_per_document)

    def _validate_metric(self, name: str, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1, got {value}")

    def _validate_recall_at_k(self) -> None:
        for k, recall in self.recall_at_k.items():
            if k <= 0:
                raise ValueError(f"k must be positive, got {k}")
            self._validate_metric(f"recall@{k}", recall)

    def _validate_non_negative(self, name: str, value: Optional[float]) -> None:
        if value is not None and value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")
