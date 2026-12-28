import json
from pathlib import Path

import pytest

from colors_of_meaning.domain.model.authorship_report import AuthorshipScalingPoint
from colors_of_meaning.infrastructure.persistence.json_authorship_scaling_repository import (
    JsonAuthorshipScalingRepository,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
COMMITTED_MANIFEST = REPOSITORY_ROOT / "reports" / "data" / "authorship_scaling.json"
COMMITTED_MANIFEST_DISTANCE = "jensen_shannon"


def _point() -> AuthorshipScalingPoint:
    return AuthorshipScalingPoint(
        paragraphs_per_work=60, train_paragraphs=5340, mean_accuracy=0.092, std_accuracy=0.016
    )


def _write_manifest(manifest: Path, payload: dict) -> Path:
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    return manifest


class TestJsonAuthorshipScalingRepository:
    def test_should_load_points_from_a_committed_manifest(self, tmp_path: Path) -> None:
        manifest = _write_manifest(
            tmp_path / "scaling.json", {"distance": "jensen_shannon", "points": [_to_entry(_point())]}
        )

        points = JsonAuthorshipScalingRepository(str(manifest), "jensen_shannon").load()

        assert points == [_point()]

    def test_should_write_points_the_manifest_reader_can_load(self, tmp_path: Path) -> None:
        manifest = tmp_path / "nested" / "scaling.json"
        repository = JsonAuthorshipScalingRepository(str(manifest), "wasserstein")

        repository.save([_point()])

        assert repository.load() == [_point()]

    def test_should_record_the_distance_it_was_computed_with_when_saving(self, tmp_path: Path) -> None:
        manifest = tmp_path / "scaling.json"
        JsonAuthorshipScalingRepository(str(manifest), "cosine").save([_point()])

        recorded = JsonAuthorshipScalingRepository(str(manifest), "jensen_shannon").recorded_distance()

        assert recorded == "cosine"

    def test_should_create_the_manifest_parent_directory_on_save(self, tmp_path: Path) -> None:
        manifest = tmp_path / "reports" / "data" / "scaling.json"

        JsonAuthorshipScalingRepository(str(manifest), "jensen_shannon").save([_point()])

        assert manifest.exists()

    def test_should_refuse_to_load_a_manifest_computed_with_another_distance(self, tmp_path: Path) -> None:
        manifest = _write_manifest(
            tmp_path / "scaling.json", {"distance": "jensen_shannon", "points": [_to_entry(_point())]}
        )

        with pytest.raises(ValueError, match="computed with jensen_shannon, not wasserstein"):
            JsonAuthorshipScalingRepository(str(manifest), "wasserstein").load()

    def test_should_report_a_manifest_without_a_distance_as_malformed_when_loading(self, tmp_path: Path) -> None:
        manifest = _write_manifest(tmp_path / "scaling.json", {"points": [_to_entry(_point())]})

        with pytest.raises(ValueError, match="malformed scaling manifest: it records no distance"):
            JsonAuthorshipScalingRepository(str(manifest), "jensen_shannon").load()

    def test_should_report_a_manifest_without_a_distance_as_malformed_when_reading_its_distance(
        self, tmp_path: Path
    ) -> None:
        manifest = _write_manifest(tmp_path / "scaling.json", {"points": [_to_entry(_point())]})

        with pytest.raises(ValueError, match="malformed scaling manifest: it records no distance"):
            JsonAuthorshipScalingRepository(str(manifest), "jensen_shannon").recorded_distance()

    def test_should_record_jensen_shannon_in_the_committed_manifest(self) -> None:
        repository = JsonAuthorshipScalingRepository(str(COMMITTED_MANIFEST), COMMITTED_MANIFEST_DISTANCE)

        assert repository.recorded_distance() == COMMITTED_MANIFEST_DISTANCE

    def test_should_rewrite_the_committed_manifest_byte_for_byte_when_saving_the_points_it_loads(
        self, tmp_path: Path
    ) -> None:
        rewritten = tmp_path / "authorship_scaling.json"
        points = JsonAuthorshipScalingRepository(str(COMMITTED_MANIFEST), COMMITTED_MANIFEST_DISTANCE).load()

        JsonAuthorshipScalingRepository(str(rewritten), COMMITTED_MANIFEST_DISTANCE).save(points)

        assert rewritten.read_bytes() == COMMITTED_MANIFEST.read_bytes()


def _to_entry(point: AuthorshipScalingPoint) -> dict:
    return {
        "paragraphs_per_work": point.paragraphs_per_work,
        "train_paragraphs": point.train_paragraphs,
        "mean_accuracy": point.mean_accuracy,
        "std_accuracy": point.std_accuracy,
    }
