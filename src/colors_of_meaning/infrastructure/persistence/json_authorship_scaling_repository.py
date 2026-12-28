import json
from pathlib import Path
from typing import Any, Dict, List

from colors_of_meaning.domain.model.authorship_report import AuthorshipScalingPoint
from colors_of_meaning.domain.repository.authorship_scaling_repository import (
    AuthorshipScalingRepository,
)


class JsonAuthorshipScalingRepository(AuthorshipScalingRepository):
    def __init__(self, manifest_path: str, distance: str) -> None:
        self.manifest_path = Path(manifest_path)
        self.distance = distance

    def load(self) -> List[AuthorshipScalingPoint]:
        payload = self._read_payload()
        self._reject_another_distance(payload)
        return [self._to_point(entry) for entry in payload["points"]]

    def recorded_distance(self) -> str:
        return self._distance_of(self._read_payload())

    def save(self, points: List[AuthorshipScalingPoint]) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"distance": self.distance, "points": [self._to_entry(point) for point in points]}
        self.manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def _read_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return payload

    def _distance_of(self, payload: Dict[str, Any]) -> str:
        if "distance" not in payload:
            raise ValueError(f"{self.manifest_path}: malformed scaling manifest: it records no distance")
        return str(payload["distance"])

    def _reject_another_distance(self, payload: Dict[str, Any]) -> None:
        recorded_distance = self._distance_of(payload)
        if recorded_distance != self.distance:
            raise ValueError(
                f"{self.manifest_path} was computed with {recorded_distance}, not {self.distance}, "
                "so its points cannot be reused"
            )

    @staticmethod
    def _to_point(entry: Dict[str, Any]) -> AuthorshipScalingPoint:
        return AuthorshipScalingPoint(
            paragraphs_per_work=int(entry["paragraphs_per_work"]),
            train_paragraphs=int(entry["train_paragraphs"]),
            mean_accuracy=float(entry["mean_accuracy"]),
            std_accuracy=float(entry["std_accuracy"]),
        )

    @staticmethod
    def _to_entry(point: AuthorshipScalingPoint) -> Dict[str, Any]:
        return {
            "paragraphs_per_work": point.paragraphs_per_work,
            "train_paragraphs": point.train_paragraphs,
            "mean_accuracy": point.mean_accuracy,
            "std_accuracy": point.std_accuracy,
        }
