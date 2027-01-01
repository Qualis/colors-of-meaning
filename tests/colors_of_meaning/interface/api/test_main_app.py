import contextvars
import logging
import sys
import os
import json
import math
from importlib.metadata import version as installed_version
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Type, Union

import numpy as np
import ot
import pytest
from assertpy import assert_that
from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi
from fastapi.testclient import TestClient
from lagom import Container
from pydantic import BaseModel, ValidationError
from scipy.spatial.distance import jensenshannon  # type: ignore
from unittest.mock import MagicMock, create_autospec, patch, Mock, mock_open

import colors_of_meaning.interface.api.main as main_module
from colors_of_meaning.interface.api.main import (
    app,
    get_container,
    create_app,
    with_non_finite_numbers_as_strings,
    main,
    run,
)
from colors_of_meaning.application.use_case.compare_documents_use_case import CompareDocumentsUseCase
from colors_of_meaning.application.use_case.health_use_case import HealthUseCase
from colors_of_meaning.application.use_case.query_by_palette_use_case import QueryByPaletteUseCase
from colors_of_meaning.domain.health.health_checker import HealthChecker
from colors_of_meaning.domain.health.health_status import HealthResult, HealthStatus
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from colors_of_meaning.infrastructure.ml.jensen_shannon_distance_calculator import JensenShannonDistanceCalculator
from colors_of_meaning.infrastructure.ml.wasserstein_distance_calculator import WassersteinDistanceCalculator
from colors_of_meaning.infrastructure.persistence.file_color_codebook_repository import FileColorCodebookRepository
from colors_of_meaning.interface.api.controller.health_controller import create_health_controller
from colors_of_meaning.interface.api.controller.query_controller import create_query_controller
from colors_of_meaning.interface.api.data_transfer_object.health_dto import (
    LivenessResponseDataTransferObject,
    ReadinessResponseDataTransferObject,
)
from colors_of_meaning.interface.api.data_transfer_object.palette_query_dto import (
    PaletteQueryResponseDTO,
    QueryUnavailableDTO,
)
from colors_of_meaning.interface.api.correlation_id_middleware import CORRELATION_HEADER
from colors_of_meaning.shared.correlation_id import bind_correlation_id
from colors_of_meaning.shared.configuration import (
    ArtifactPaths,
    ExperimentRuntimeContext,
)
from colors_of_meaning.shared.synesthetic_config import (
    ExperimentConfigurationError,
    SynestheticConfig,
    ProjectorConfig,
    CodebookConfig,
    TrainingConfig,
    DistanceConfig,
    DatasetConfig,
)

OPENAPI_JSON_FILE_PATH = "build/openapi.json"
OPENAPI_JSON_FILE_PATH_OPEN_FLAG = "w"

VALID_PALETTE_REQUEST = {"colors": [{"l": 50, "a": 0, "b": 0, "weight": 1.0}], "k": 5}
EMPTY_PALETTE_REQUEST = {"colors": [], "k": 5}


def _tiny_codebook() -> ColorCodebook:
    return ColorCodebook.create_uniform_grid(bins_per_dimension=2)


def _tiny_corpus() -> list:
    return [
        ColoredDocument(histogram=np.ones(8, dtype=np.float64) / 8, document_id="doc_a"),
        ColoredDocument(
            histogram=np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
            document_id="doc_b",
        ),
    ]


def _build_query_client(corpus: list, raise_server_exceptions: bool = True) -> TestClient:
    with patch.object(main_module, "_load_query_codebook", return_value=_tiny_codebook()):
        with patch.object(main_module, "_load_corpus", return_value=corpus):
            return TestClient(create_app(), raise_server_exceptions=raise_server_exceptions)


def _in_memory_runtime_context() -> ExperimentRuntimeContext:
    config = SynestheticConfig(
        projector=ProjectorConfig(),
        codebook=CodebookConfig(),
        training=TrainingConfig(),
        distance=DistanceConfig(),
        dataset=DatasetConfig(),
    )
    return ExperimentRuntimeContext(
        experiment_config_path="configs/base.yaml",
        synesthetic_config=config,
        artifact_paths=ArtifactPaths(),
    )


API_LOGGER = "colors_of_meaning.interface.api.main"
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
DOCUMENTS_CONFIG_PATH = REPOSITORY_ROOT / "configs" / "documents.yaml"
EXPERIMENT_CONFIG_INVALID_EVENT = "experiment_config_invalid"
CODEBOOK_SIZE_MISMATCH_EVENT = "codebook_size_mismatch"
QUERY_READINESS_MESSAGE = "Query API wiring complete"
SAVED_CODEBOOK_NAME = "saved_tiny_book"
RUNTIME_CODEBOOK_NAME = "runtime_book"
RUNTIME_MODEL_FILE = "runtime_projector.pth"
ARTIFACT_READINESS_COMPONENTS = ("codebook", "model")
HARD_CODED_FALLBACK_BINS_PER_DIMENSION = 16
TINY_GRID_CONFIG = CodebookConfig(bins_per_dimension=2, num_bins=8)
EIGHT_BINS_PER_AXIS_CONFIG = CodebookConfig(bins_per_dimension=8, num_bins=512)
TINY_GRID_SYNESTHETIC_CONFIG = SynestheticConfig(codebook=TINY_GRID_CONFIG)
SOLVER_TOLERANCE = 1e-6
CONFIGURED_SMOOTHING_EPSILON = 0.05
CONFIGURED_SINKHORN_REGULARISATION = 100.0
TINY_GRID_SOURCE = np.array([0.6, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0])
TINY_GRID_TARGET = np.array([0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5])
TINY_GRID_YAML = "codebook:\n  bins_per_dimension: 2\n  num_bins: 8\n"
SMOOTHED_JENSEN_SHANNON_YAML = (
    f"{TINY_GRID_YAML}distance:\n  metric: jensen_shannon\n  smoothing_epsilon: {CONFIGURED_SMOOTHING_EPSILON}\n"
)
REGULARISED_SINKHORN_YAML = (
    f"{TINY_GRID_YAML}distance:\n  metric: sinkhorn\n  sinkhorn_reg: {CONFIGURED_SINKHORN_REGULARISATION}\n"
)
UNKNOWN_METRIC_YAML = "distance:\n  metric: exact\n"


def _histogram_over(num_bins: int, masses: Dict[int, float]) -> np.ndarray:
    histogram = np.zeros(num_bins, dtype=np.float64)
    histogram[list(masses)] = list(masses.values())
    return histogram


PACKAGED_GRID_SOURCE = _histogram_over(HARD_CODED_FALLBACK_BINS_PER_DIMENSION**3, {0: 0.5, 1365: 0.3, 4095: 0.2})
PACKAGED_GRID_TARGET = _histogram_over(HARD_CODED_FALLBACK_BINS_PER_DIMENSION**3, {17: 0.6, 2048: 0.4})


def _runtime_context(config: SynestheticConfig, artifact_paths: ArtifactPaths) -> ExperimentRuntimeContext:
    return ExperimentRuntimeContext(
        experiment_config_path="in-memory",
        synesthetic_config=config,
        artifact_paths=artifact_paths,
    )


def _absent_artifact_paths(tmp_path: Path) -> ArtifactPaths:
    return ArtifactPaths(
        model_path=str(tmp_path / "models" / "absent.pth"),
        codebook_base_path=str(tmp_path / "codebooks"),
        codebook_name="absent_book",
        corpus_path=str(tmp_path / "absent.pkl"),
    )


def _saved_tiny_codebook_paths(tmp_path: Path) -> ArtifactPaths:
    codebooks_path = tmp_path / "codebooks"
    FileColorCodebookRepository(str(codebooks_path)).save(_tiny_codebook(), SAVED_CODEBOOK_NAME)
    return ArtifactPaths(codebook_base_path=str(codebooks_path), codebook_name=SAVED_CODEBOOK_NAME)


def _present_runtime_artifact_paths(tmp_path: Path) -> ArtifactPaths:
    runtime_root = tmp_path / "runtime"
    FileColorCodebookRepository(str(runtime_root / "codebooks")).save(_tiny_codebook(), RUNTIME_CODEBOOK_NAME)
    (runtime_root / "models").mkdir()
    (runtime_root / "models" / RUNTIME_MODEL_FILE).write_bytes(b"")
    return ArtifactPaths(
        model_path=str(runtime_root / "models" / RUNTIME_MODEL_FILE),
        codebook_base_path=str(runtime_root / "codebooks"),
        codebook_name=RUNTIME_CODEBOOK_NAME,
        corpus_path=str(runtime_root / "absent.pkl"),
    )


def _write_default_artifacts(root: Path) -> None:
    default_paths = ArtifactPaths()
    FileColorCodebookRepository(str(root / default_paths.codebook_base_path)).save(
        _tiny_codebook(), default_paths.codebook_name
    )
    model_path = root / default_paths.model_path
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"")


def _artifact_statuses(readiness: HealthResult) -> Dict[str, bool]:
    return {component: readiness.details[component]["status"] for component in ARTIFACT_READINESS_COMPONENTS}


def _written_config(tmp_path: Path, text: str) -> Path:
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(text, encoding="utf-8")
    return config_path


def _packaged_container(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Container:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("APP_EXPERIMENT_CONFIG", raising=False)
    return get_container()


def _container_for_config_file(config_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Container:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APP_EXPERIMENT_CONFIG", str(config_path))
    return get_container()


def _hard_coded_fallback_grid() -> ColorCodebook:
    return ColorCodebook.create_uniform_grid(HARD_CODED_FALLBACK_BINS_PER_DIMENSION)


def _calculator_registered_before_the_factory() -> DistanceCalculator:
    return WassersteinDistanceCalculator(codebook=_hard_coded_fallback_grid(), sinkhorn_reg=None)


def _distance_between(calculator: DistanceCalculator, source: np.ndarray, target: np.ndarray) -> float:
    return calculator.compute_distance(ColoredDocument(histogram=source), ColoredDocument(histogram=target))


def _packaged_grid_distance(calculator: DistanceCalculator) -> float:
    return _distance_between(calculator, PACKAGED_GRID_SOURCE, PACKAGED_GRID_TARGET)


def _tiny_grid_distance(calculator: DistanceCalculator) -> float:
    return _distance_between(calculator, TINY_GRID_SOURCE, TINY_GRID_TARGET)


def _palette_coordinates(codebook: ColorCodebook) -> np.ndarray:
    return np.array([color.to_tuple() for color in codebook.colors], dtype=np.float64)


def _support_cost(codebook: ColorCodebook, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    coordinates = _palette_coordinates(codebook)
    return np.asarray(
        ot.dist(coordinates[np.flatnonzero(source)], coordinates[np.flatnonzero(target)], metric="euclidean"),
        dtype=np.float64,
    )


def _inline_exact_earth_mover(codebook: ColorCodebook, source: np.ndarray, target: np.ndarray) -> float:
    support_cost = _support_cost(codebook, source, target)
    return float(ot.emd2(source[np.flatnonzero(source)], target[np.flatnonzero(target)], support_cost))


def _inline_sinkhorn_over_the_tiny_grid(regularisation: float) -> float:
    support_cost = _support_cost(_tiny_codebook(), TINY_GRID_SOURCE, TINY_GRID_TARGET)
    return float(
        ot.sinkhorn2(
            TINY_GRID_SOURCE[np.flatnonzero(TINY_GRID_SOURCE)],
            TINY_GRID_TARGET[np.flatnonzero(TINY_GRID_TARGET)],
            support_cost,
            regularisation,
            method="sinkhorn_log",
        )
    )


def _smoothed(histogram: np.ndarray, epsilon: float) -> np.ndarray:
    shifted = histogram + epsilon
    return shifted / shifted.sum()


def _api_records(caplog: pytest.LogCaptureFixture, level: int) -> List[logging.LogRecord]:
    return [record for record in caplog.records if record.name == API_LOGGER and record.levelno == level]


def _size_mismatch_events(caplog: pytest.LogCaptureFixture) -> List[tuple]:
    return [
        (
            record.getMessage(),
            vars(record).get("codebook_name"),
            vars(record).get("codebook_num_bins"),
            vars(record).get("configured_num_bins"),
        )
        for record in _api_records(caplog, logging.WARNING)
    ]


def _error_events(caplog: pytest.LogCaptureFixture) -> List[tuple]:
    return [
        (record.getMessage(), vars(record).get("experiment_config_path"))
        for record in _api_records(caplog, logging.ERROR)
    ]


def _readiness_events(caplog: pytest.LogCaptureFixture) -> List[tuple]:
    return [
        (vars(record).get("distance_metric"), vars(record).get("codebook_name"))
        for record in _api_records(caplog, logging.INFO)
        if record.getMessage() == QUERY_READINESS_MESSAGE
    ]


def create_openapi_json(app):
    os.makedirs(os.path.dirname(OPENAPI_JSON_FILE_PATH), exist_ok=True)

    with open(OPENAPI_JSON_FILE_PATH, OPENAPI_JSON_FILE_PATH_OPEN_FLAG) as json_output_file:
        json.dump(
            get_openapi(
                title=app.title,
                version=app.version,
                openapi_version=app.openapi_version,
                description=app.description,
                routes=app.routes,
            ),
            json_output_file,
        )


def test_should_create_openapi_json_file():
    if os.path.exists(OPENAPI_JSON_FILE_PATH):
        os.remove(OPENAPI_JSON_FILE_PATH)

    from colors_of_meaning.interface.api.main import app as rest

    create_openapi_json(rest)

    assert_that(OPENAPI_JSON_FILE_PATH).exists()


class TestMainApp:
    def test_should_have_application_title(self):
        assert_that(app.title).is_equal_to("Colors of Meaning API")

    def test_should_report_the_installed_package_version_when_reading_the_application_version(self):
        assert_that(app.version).is_equal_to(installed_version("colors-of-meaning"))

    def test_should_have_container(self):
        container = get_container()

        assert_that(container).is_not_none()

    def test_should_expose_query_palette_route_when_app_is_built(self):
        paths = app.openapi().get("paths", {})

        assert_that(paths.get("/query/palette", {})).contains("post")

    def test_should_not_expose_create_coconut_route_when_app_is_built(self):
        paths = app.openapi().get("paths", {})

        assert_that(paths).does_not_contain_key("/coconut/")

    def test_should_not_expose_get_coconut_route_when_app_is_built(self):
        paths = app.openapi().get("paths", {})

        assert_that(paths).does_not_contain_key("/coconut/{id}")

    @patch("uvicorn.run")
    @patch("colors_of_meaning.interface.api.main.get_application_setting_provider")
    def test_should_run_uvicorn_with_the_configured_reload_and_host_when_main_is_called(
        self, mock_get_provider, mock_run
    ):
        from colors_of_meaning.shared.configuration import ApplicationSettingProvider

        mock_provider = Mock(spec=ApplicationSettingProvider)
        mock_provider.get.side_effect = lambda key: True if key == "reload" else "0.0.0.0" if key == "host" else None
        mock_get_provider.return_value = mock_provider

        test_args = []
        main(test_args)

        mock_run.assert_called_once_with(
            "colors_of_meaning.interface.api.main:app",
            reload=True,
            host="0.0.0.0",
        )

    @patch("colors_of_meaning.interface.api.main.main")
    def test_should_pass_the_command_line_arguments_to_main_when_run_is_called(self, mock_main):
        with patch.object(sys, "argv", ["script_name", "arg1", "arg2"]):
            run()

            mock_main.assert_called_once_with(["arg1", "arg2"])


class TestQueryContainerWiring:
    @patch("colors_of_meaning.interface.api.main._load_query_codebook")
    def test_should_resolve_color_codebook_when_container_built(self, mock_load):
        mock_load.return_value = _tiny_codebook()

        container = get_container()

        assert_that(container[ColorCodebook]).is_instance_of(ColorCodebook)

    @patch("colors_of_meaning.interface.api.main._load_query_codebook")
    def test_should_resolve_distance_calculator_when_container_built(self, mock_load):
        mock_load.return_value = _tiny_codebook()

        container = get_container()

        assert_that(container[DistanceCalculator]).is_instance_of(DistanceCalculator)

    @patch("colors_of_meaning.interface.api.main._load_query_codebook")
    def test_should_resolve_compare_documents_use_case_when_container_built(self, mock_load):
        mock_load.return_value = _tiny_codebook()

        container = get_container()

        assert_that(container[CompareDocumentsUseCase]).is_instance_of(CompareDocumentsUseCase)

    @patch("colors_of_meaning.interface.api.main._load_query_codebook")
    def test_should_resolve_query_by_palette_use_case_when_container_built(self, mock_load):
        mock_load.return_value = _tiny_codebook()

        container = get_container()

        assert_that(container[QueryByPaletteUseCase]).is_instance_of(QueryByPaletteUseCase)


class TestQueryArtifactLoaders:
    @patch("colors_of_meaning.interface.api.main.FileColorCodebookRepository.load")
    def test_should_load_codebook_when_artifact_present(self, mock_load, tmp_path):
        expected = _tiny_codebook()
        mock_load.return_value = expected

        assert_that(main_module._load_query_codebook(_absent_artifact_paths(tmp_path), CodebookConfig())).is_same_as(
            expected
        )

    def test_should_fall_back_to_the_configured_uniform_grid_when_codebook_artifact_absent(self, tmp_path):
        codebook = main_module._load_query_codebook(_absent_artifact_paths(tmp_path), EIGHT_BINS_PER_AXIS_CONFIG)

        assert_that(codebook.num_bins).is_equal_to(EIGHT_BINS_PER_AXIS_CONFIG.num_bins)

    def test_should_serve_the_loaded_codebook_when_its_size_differs_from_the_config(self, tmp_path):
        codebook = main_module._load_query_codebook(_saved_tiny_codebook_paths(tmp_path), CodebookConfig())

        assert_that(codebook.num_bins).is_equal_to(_tiny_codebook().num_bins)

    def test_should_warn_with_both_sizes_when_the_loaded_codebook_differs_from_the_config(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING, logger=API_LOGGER):
            main_module._load_query_codebook(_saved_tiny_codebook_paths(tmp_path), CodebookConfig())

        assert_that(_size_mismatch_events(caplog)).is_equal_to(
            [(CODEBOOK_SIZE_MISMATCH_EVENT, SAVED_CODEBOOK_NAME, _tiny_codebook().num_bins, CodebookConfig().num_bins)]
        )

    def test_should_not_warn_when_the_loaded_codebook_matches_the_config(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING, logger=API_LOGGER):
            main_module._load_query_codebook(_saved_tiny_codebook_paths(tmp_path), TINY_GRID_CONFIG)

        assert_that(_size_mismatch_events(caplog)).is_empty()

    def test_should_load_corpus_when_artifact_present(self):
        corpus = _tiny_corpus()

        with patch("builtins.open", mock_open(read_data=b"")):
            with patch.object(main_module.pickle, "load", return_value=corpus):
                loaded = main_module._load_corpus()

        assert_that(loaded).is_length(2)

    def test_should_return_none_when_corpus_artifact_absent(self, tmp_path):
        missing = tmp_path / "absent.pkl"

        with patch.object(main_module, "CORPUS_ARTIFACT_PATH", str(missing)):
            loaded = main_module._load_corpus()

        assert_that(loaded).is_none()

    def test_should_load_codebook_named_by_artifact_paths_when_paths_supplied(self, tmp_path):
        paths = ArtifactPaths(codebook_base_path=str(tmp_path), codebook_name="experiment_book")

        with patch.object(main_module, "FileColorCodebookRepository") as repository_class:
            repository_class.return_value.load.return_value = _tiny_codebook()
            main_module._load_query_codebook(paths, TINY_GRID_CONFIG)

        repository_class.return_value.load.assert_called_once_with("experiment_book")

    def test_should_read_supplied_corpus_path_when_path_provided(self, tmp_path):
        missing = tmp_path / "supplied.pkl"

        loaded = main_module._load_corpus(str(missing))

        assert_that(loaded).is_none()


class TestQueryDistanceFromExperimentConfig:
    def test_should_register_the_class_and_name_registered_before_the_factory_when_the_packaged_config_is_loaded(
        self, tmp_path, monkeypatch
    ):
        calculator = _packaged_container(tmp_path, monkeypatch)[DistanceCalculator]
        reference = _calculator_registered_before_the_factory()

        assert_that((type(calculator), calculator.metric_name())).is_equal_to(
            (type(reference), reference.metric_name())
        )

    def test_should_compute_the_distance_computed_before_the_factory_when_the_packaged_config_is_loaded(
        self, tmp_path, monkeypatch
    ):
        calculator = _packaged_container(tmp_path, monkeypatch)[DistanceCalculator]

        assert _packaged_grid_distance(calculator) == _packaged_grid_distance(
            _calculator_registered_before_the_factory()
        )

    def test_should_compute_exact_earth_mover_over_the_packaged_grid_when_the_packaged_config_is_loaded(
        self, tmp_path, monkeypatch
    ):
        calculator = _packaged_container(tmp_path, monkeypatch)[DistanceCalculator]

        assert _packaged_grid_distance(calculator) == pytest.approx(
            _inline_exact_earth_mover(_hard_coded_fallback_grid(), PACKAGED_GRID_SOURCE, PACKAGED_GRID_TARGET),
            abs=SOLVER_TOLERANCE,
        )

    def test_should_fall_back_to_the_hard_coded_grid_size_when_the_packaged_config_is_loaded(
        self, tmp_path, monkeypatch
    ):
        assert_that(_packaged_container(tmp_path, monkeypatch)[ColorCodebook].num_bins).is_equal_to(
            _hard_coded_fallback_grid().num_bins
        )

    def test_should_serve_jensen_shannon_when_app_experiment_config_names_the_documents_config(
        self, tmp_path, monkeypatch
    ):
        container = _container_for_config_file(DOCUMENTS_CONFIG_PATH, tmp_path, monkeypatch)

        assert type(container[DistanceCalculator]) is JensenShannonDistanceCalculator

    def test_should_smooth_with_the_configured_epsilon_when_the_config_names_jensen_shannon(
        self, tmp_path, monkeypatch
    ):
        config_path = _written_config(tmp_path, SMOOTHED_JENSEN_SHANNON_YAML)

        calculator = _container_for_config_file(config_path, tmp_path, monkeypatch)[DistanceCalculator]

        assert _tiny_grid_distance(calculator) == pytest.approx(
            float(
                jensenshannon(
                    _smoothed(TINY_GRID_SOURCE, CONFIGURED_SMOOTHING_EPSILON),
                    _smoothed(TINY_GRID_TARGET, CONFIGURED_SMOOTHING_EPSILON),
                )
            ),
            abs=SOLVER_TOLERANCE,
        )

    def test_should_regularise_with_the_configured_value_when_the_config_names_sinkhorn(self, tmp_path, monkeypatch):
        config_path = _written_config(tmp_path, REGULARISED_SINKHORN_YAML)

        calculator = _container_for_config_file(config_path, tmp_path, monkeypatch)[DistanceCalculator]

        assert _tiny_grid_distance(calculator) == pytest.approx(
            _inline_sinkhorn_over_the_tiny_grid(CONFIGURED_SINKHORN_REGULARISATION), abs=SOLVER_TOLERANCE
        )


class TestQueryReadinessLog:
    def test_should_log_the_configured_metric_and_the_served_codebook_name_when_wiring_completes(self, caplog):
        context = _runtime_context(
            SynestheticConfig(distance=DistanceConfig(metric="jensen_shannon")),
            ArtifactPaths(codebook_name="experiment_book"),
        )

        with caplog.at_level(logging.INFO, logger=API_LOGGER):
            main_module._log_query_readiness(context, _tiny_codebook(), None)

        assert_that(_readiness_events(caplog)).is_equal_to([("jensen_shannon", "experiment_book")])


class TestRuntimeHealthChecker:
    def test_should_check_readiness_against_the_runtime_artifact_paths_when_the_container_is_built(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        context = _runtime_context(TINY_GRID_SYNESTHETIC_CONFIG, _present_runtime_artifact_paths(tmp_path))

        readiness = get_container(context)[HealthChecker].check_readiness()

        assert_that(_artifact_statuses(readiness)).is_equal_to({"codebook": True, "model": True})

    def test_should_check_readiness_against_the_default_artifact_paths_when_the_runtime_paths_are_the_defaults(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        _write_default_artifacts(tmp_path)

        readiness = get_container(_in_memory_runtime_context())[HealthChecker].check_readiness()

        assert_that(_artifact_statuses(readiness)).is_equal_to({"codebook": True, "model": True})

    def test_should_report_both_artifacts_missing_when_the_default_paths_hold_nothing(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        readiness = get_container(_in_memory_runtime_context())[HealthChecker].check_readiness()

        assert_that(_artifact_statuses(readiness)).is_equal_to({"codebook": False, "model": False})


class TestExperimentRuntimeWiring:
    def test_should_resolve_runtime_context_from_container_when_built(self):
        context = _in_memory_runtime_context()

        container = get_container(context)

        assert_that(container[ExperimentRuntimeContext]).is_same_as(context)

    def test_should_resolve_synesthetic_config_from_container_when_built(self):
        context = _in_memory_runtime_context()

        container = get_container(context)

        assert_that(container[SynestheticConfig]).is_same_as(context.synesthetic_config)

    def test_should_resolve_artifact_paths_from_container_when_built(self):
        context = _in_memory_runtime_context()

        container = get_container(context)

        assert_that(container[ArtifactPaths]).is_same_as(context.artifact_paths)


class TestServiceStartsOutsideRepository:
    def test_should_answer_liveness_with_200_when_app_is_created_from_an_empty_working_directory(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("APP_EXPERIMENT_CONFIG", raising=False)

        response = TestClient(create_app()).get("/health/live")

        assert_that(response.status_code).is_equal_to(200)

    def test_should_report_up_from_liveness_when_app_is_created_from_an_empty_working_directory(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("APP_EXPERIMENT_CONFIG", raising=False)

        response = TestClient(create_app()).get("/health/live")

        assert_that(response.json()).is_equal_to({"status": "up"})


class TestRuntimeContextResolution:
    def test_should_return_context_when_experiment_config_resolves(self):
        context = main_module._resolve_runtime_context()

        assert_that(context).is_instance_of(ExperimentRuntimeContext)

    def test_should_reraise_when_experiment_config_cannot_be_resolved(self):
        with patch.object(
            main_module,
            "build_experiment_runtime_context",
            side_effect=ExperimentConfigurationError("boom"),
        ):
            with pytest.raises(ExperimentConfigurationError):
                main_module._resolve_runtime_context()

    def test_should_log_experiment_config_invalid_once_with_the_path_when_the_app_starts_on_an_invalid_config(
        self, tmp_path, monkeypatch, caplog
    ):
        config_path = _written_config(tmp_path, UNKNOWN_METRIC_YAML)
        monkeypatch.setenv("APP_EXPERIMENT_CONFIG", str(config_path))

        with caplog.at_level(logging.INFO, logger=API_LOGGER):
            with pytest.raises(ExperimentConfigurationError):
                create_app()

        assert_that(_error_events(caplog)).is_equal_to([(EXPERIMENT_CONFIG_INVALID_EVENT, str(config_path))])


STARTUP_CORRELATION_ID = "startup-known"
PRE_EXISTING_CORRELATION_ID = "pre-existing"


def _startup_correlation_ids(caplog: pytest.LogCaptureFixture) -> Set[str]:
    bind_correlation_id(PRE_EXISTING_CORRELATION_ID)
    with patch.object(
        main_module, "bind_correlation_id", side_effect=lambda: bind_correlation_id(STARTUP_CORRELATION_ID)
    ):
        with caplog.at_level(logging.INFO, logger="colors_of_meaning.interface.api.main"):
            create_app()
    return {vars(record)["correlation_id"] for record in caplog.records if record.name.endswith("api.main")}


class TestCreateAppCorrelation:
    def test_should_echo_correlation_header_when_app_answers_a_request(self):
        response = TestClient(create_app()).get("/health/live", headers={CORRELATION_HEADER: "probe-7"})

        assert_that(response.headers[CORRELATION_HEADER]).is_equal_to("probe-7")

    def test_should_tag_startup_records_with_the_id_create_app_binds_when_app_is_created(self, caplog):
        assert_that(contextvars.Context().run(_startup_correlation_ids, caplog)).is_equal_to({STARTUP_CORRELATION_ID})


CONTRACT_SNAPSHOT_PATH = Path(__file__).parent / "openapi_contract.json"
CONTRACT_SNAPSHOT_COPY_TARGET = "tests/colors_of_meaning/interface/api/openapi_contract.json"
CONTRACT_REPLACEMENT_PATH = Path("build/openapi_contract.json")
FASTAPI_BUILT_IN_SCHEMAS = frozenset({"HTTPValidationError", "ValidationError"})
SCHEMA_REFERENCE_PREFIX = "#/components/schemas/"
JSON_MEDIA_TYPE = "application/json"
MISSING_CODEBOOK_DETAILS = {"codebook": {"status": False, "message": "Codebook artifact is missing"}}


class _ValidationErrorItemMirror(BaseModel):
    loc: List[Union[str, int]]
    msg: str
    type: str


class _HTTPValidationErrorMirror(BaseModel):
    detail: List[_ValidationErrorItemMirror]


DECLARED_MODELS: Dict[str, Type[BaseModel]] = {
    SCHEMA_REFERENCE_PREFIX + "PaletteQueryResponseDTO": PaletteQueryResponseDTO,
    SCHEMA_REFERENCE_PREFIX + "QueryUnavailableDTO": QueryUnavailableDTO,
    SCHEMA_REFERENCE_PREFIX + "LivenessResponseDataTransferObject": LivenessResponseDataTransferObject,
    SCHEMA_REFERENCE_PREFIX + "ReadinessResponseDataTransferObject": ReadinessResponseDataTransferObject,
    SCHEMA_REFERENCE_PREFIX + "HTTPValidationError": _HTTPValidationErrorMirror,
}


def _schema_reference(body: Dict[str, Any]) -> Optional[str]:
    return body.get("content", {}).get("application/json", {}).get("schema", {}).get("$ref")


def _project_responses(responses: Dict[str, Any]) -> Dict[str, Optional[str]]:
    return {status_code: _schema_reference(response) for status_code, response in responses.items()}


def _project_parameters(operation: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {
            "name": parameter["name"],
            "in": parameter["in"],
            "required": parameter.get("required", False),
            "schema": parameter.get("schema"),
        }
        for parameter in operation.get("parameters", [])
    ]


def _project_operation(operation: Dict[str, Any]) -> Dict[str, Any]:
    request_body = operation.get("requestBody", {})
    return {
        "operation_id": operation["operationId"],
        "parameters": _project_parameters(operation),
        "request": _schema_reference(request_body),
        "request_required": request_body.get("required", False),
        "responses": _project_responses(operation["responses"]),
    }


def _project_paths(paths: Dict[str, Any]) -> Dict[str, Any]:
    return {
        path: {method: _project_operation(operation) for method, operation in operations.items()}
        for path, operations in paths.items()
    }


def _own_schemas(openapi: Dict[str, Any]) -> Dict[str, Any]:
    schemas = openapi.get("components", {}).get("schemas", {})
    return {name: schema for name, schema in schemas.items() if name not in FASTAPI_BUILT_IN_SCHEMAS}


def _openapi_projection(openapi: Dict[str, Any]) -> Dict[str, Any]:
    return {"paths": _project_paths(openapi["paths"]), "schemas": _own_schemas(openapi)}


def _write_replacement_snapshot(projection: Dict[str, Any], replacement_path: Path) -> str:
    replacement_path.parent.mkdir(parents=True, exist_ok=True)
    replacement_path.write_text(json.dumps(projection, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return (
        "The OpenAPI contract differs from the committed snapshot. If the change is intended, run: "
        f"cp {replacement_path} {CONTRACT_SNAPSHOT_COPY_TARGET}"
    )


def _openapi_document(corpus: Optional[list]) -> Dict[str, Any]:
    document: Dict[str, Any] = _build_query_client(corpus).app.openapi()
    return document


def _snapshot_mismatch(
    corpus: Optional[list],
    snapshot_path: Path = CONTRACT_SNAPSHOT_PATH,
    replacement_path: Path = CONTRACT_REPLACEMENT_PATH,
) -> Optional[str]:
    projection = _openapi_projection(_openapi_document(corpus))
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    return None if projection == snapshot else _write_replacement_snapshot(projection, replacement_path)


def _stale_snapshot(directory: Path) -> Path:
    stale_snapshot = directory / "openapi_contract.json"
    stale_snapshot.write_text("{}", encoding="utf-8")
    return stale_snapshot


def _status_violations(response: Any, expected_status: int) -> List[str]:
    if response.status_code == expected_status:
        return []
    return [f"answered {response.status_code} where this interaction must answer {expected_status}"]


def _media_type_violations(response: Any) -> List[str]:
    media_type = response.headers.get("content-type", "").split(";")[0]
    return [] if media_type == JSON_MEDIA_TYPE else [f"answered {media_type!r}, not {JSON_MEDIA_TYPE}"]


def _body_violations(model: Type[BaseModel], response: Any) -> List[str]:
    try:
        model.model_validate_json(response.text, strict=True)
    except ValidationError as error:
        return [f"body does not validate strictly against {model.__name__}: {error}"]
    return []


def _declared_response_violations(declared_responses: Dict[str, Any], response: Any) -> List[str]:
    status_code = str(response.status_code)
    if status_code not in declared_responses:
        return [f"answered {status_code}, which the route does not declare"]
    model = DECLARED_MODELS[_schema_reference(declared_responses[status_code])]
    return _media_type_violations(response) + _body_violations(model, response)


def _conformance_violations(
    openapi: Dict[str, Any], method: str, path: str, response: Any, expected_status: int
) -> List[str]:
    declared_responses = openapi["paths"][path][method]["responses"]
    return _status_violations(response, expected_status) + _declared_response_violations(declared_responses, response)


def _health_client(liveness: HealthResult, readiness: HealthResult) -> TestClient:
    health_use_case = MagicMock(spec=HealthUseCase)
    health_use_case.check_liveness.return_value = liveness
    health_use_case.check_readiness.return_value = readiness
    application = FastAPI()
    application.include_router(create_health_controller(health_use_case))
    return TestClient(application)


def _query_violations(corpus: Optional[list], request: Dict[str, Any], expected_status: int) -> List[str]:
    client = _build_query_client(corpus)
    response = client.post("/query/palette", json=request)
    return _conformance_violations(client.app.openapi(), "post", "/query/palette", response, expected_status)


def _health_violations(path: str, liveness: HealthResult, readiness: HealthResult, expected_status: int) -> List[str]:
    client = _health_client(liveness, readiness)
    return _conformance_violations(client.app.openapi(), "get", path, client.get(path), expected_status)


def _json_response(status_code: int, body: str, media_type: str = JSON_MEDIA_TYPE) -> Mock:
    return Mock(status_code=status_code, text=body, headers={"content-type": media_type})


HEALTHY = HealthResult(HealthStatus.HEALTHY)
UNHEALTHY = HealthResult(HealthStatus.UNHEALTHY)
UNREADY = HealthResult(HealthStatus.UNHEALTHY, MISSING_CODEBOOK_DETAILS)


class TestOpenApiContractSnapshot:
    def test_should_match_committed_snapshot_when_corpus_is_present(self):
        assert_that(_snapshot_mismatch(_tiny_corpus())).is_none()

    def test_should_match_committed_snapshot_when_corpus_is_absent(self):
        assert_that(_snapshot_mismatch(None)).is_none()

    def test_should_publish_the_same_document_when_corpus_is_present_or_absent(self):
        assert_that(_openapi_document(_tiny_corpus())).is_equal_to(_openapi_document(None))

    def test_should_write_replacement_snapshot_when_projection_differs(self, tmp_path):
        replacement_path = tmp_path / "build" / "openapi_contract.json"

        _snapshot_mismatch(None, _stale_snapshot(tmp_path), replacement_path)

        assert_that(json.loads(replacement_path.read_text(encoding="utf-8"))).contains_key("paths")

    def test_should_name_the_copy_command_when_projection_differs(self, tmp_path):
        replacement_path = tmp_path / "build" / "openapi_contract.json"

        mismatch = _snapshot_mismatch(None, _stale_snapshot(tmp_path), replacement_path)

        assert_that(mismatch).contains(f"cp {replacement_path} {CONTRACT_SNAPSHOT_COPY_TARGET}")


class TestApiConformance:
    def test_should_conform_to_declared_contract_when_query_is_served(self):
        assert_that(_query_violations(_tiny_corpus(), VALID_PALETTE_REQUEST, 200)).is_empty()

    def test_should_conform_to_declared_contract_when_query_is_invalid(self):
        assert_that(_query_violations(_tiny_corpus(), EMPTY_PALETTE_REQUEST, 422)).is_empty()

    def test_should_conform_to_declared_contract_when_corpus_is_unavailable(self):
        assert_that(_query_violations(None, VALID_PALETTE_REQUEST, 503)).is_empty()

    def test_should_conform_to_declared_contract_when_service_is_ready(self):
        assert_that(_health_violations("/health/ready", HEALTHY, HEALTHY, 200)).is_empty()

    def test_should_conform_to_declared_contract_when_service_is_not_ready(self):
        assert_that(_health_violations("/health/ready", HEALTHY, UNREADY, 503)).is_empty()

    def test_should_conform_to_declared_contract_when_service_is_live(self):
        assert_that(_health_violations("/health/live", HEALTHY, HEALTHY, 200)).is_empty()

    def test_should_conform_to_declared_contract_when_service_is_not_live(self):
        assert_that(_health_violations("/health/live", UNHEALTHY, HEALTHY, 503)).is_empty()


def _degraded_query_violations(response: Mock, expected_status: int) -> List[str]:
    return _conformance_violations(_openapi_document(None), "post", "/query/palette", response, expected_status)


class TestConformanceViolations:
    def test_should_report_undeclared_status_when_route_answers_it(self):
        assert_that(_degraded_query_violations(_json_response(418, "{}"), 418)).is_length(1)

    def test_should_report_unexpected_status_when_interaction_answers_another_declared_one(self):
        assert_that(_degraded_query_violations(_json_response(422, '{"detail": []}'), 503)).is_length(1)

    def test_should_report_body_violation_when_body_misses_declared_fields(self):
        assert_that(_degraded_query_violations(_json_response(503, '{"matches": []}'), 503)).is_length(1)

    def test_should_report_body_violation_when_a_number_arrives_as_a_string(self):
        body = '{"matches": [{"document_id": "doc_a", "distance": "0.5"}], "query_colors": 1}'

        violations = _conformance_violations(
            _openapi_document(_tiny_corpus()), "post", "/query/palette", _json_response(200, body), 200
        )

        assert_that(violations).is_length(1)

    def test_should_report_media_type_violation_when_body_is_not_json(self):
        response = _json_response(503, '{"detail": "down"}', media_type="text/plain")

        assert_that(_degraded_query_violations(response, 503)).is_length(1)


NON_FINITE_JSON_VALUES = ("NaN", "Infinity", "-Infinity", "1e400", "-1e400", '"NaN"', '"inf"', '"Infinity"')
FINITE_JSON_VALUES = {"l": "50", "a": "0", "b": "0", "weight": "1.0", "k": "5"}
PALETTE_COLOR_FIELDS = ("l", "a", "b", "weight")
PALETTE_POSITIONS = (0, 1)
RAW_VALUE_PLACEHOLDER = "raw-json-value"
LARGEST_FLOAT = sys.float_info.max
SEVEN_TENTHS_OF_THE_LARGEST_FLOAT_SPACING = 0.7 * math.ulp(LARGEST_FLOAT)
UNIT_WEIGHTS_REQUEST = {
    "colors": [{"l": 10, "a": -100, "b": -100, "weight": 1.0}, {"l": 10, "a": -100, "b": 100, "weight": 1.0}],
    "k": 5,
}
OVERFLOWING_WEIGHTS_REQUEST = {
    "colors": [{"l": 10, "a": -100, "b": -100, "weight": 1e308}, {"l": 10, "a": -100, "b": 100, "weight": 1e308}],
    "k": 5,
}
HISTOGRAM_ORDER_OVERFLOW_REQUEST = {
    "colors": [
        {"l": 0, "a": -128, "b": 127, "weight": SEVEN_TENTHS_OF_THE_LARGEST_FLOAT_SPACING},
        {"l": 0, "a": 127, "b": -128, "weight": SEVEN_TENTHS_OF_THE_LARGEST_FLOAT_SPACING},
        {"l": 0, "a": -128, "b": -128, "weight": LARGEST_FLOAT - math.ulp(LARGEST_FLOAT)},
    ],
    "k": 5,
}
NON_FINITE_LIGHTNESS_ERROR = {
    "type": "finite_number",
    "loc": ["body", "colors", 0, "l"],
    "msg": "Input should be a finite number",
}
ECHOED_NON_FINITE_LIGHTNESS = {"NaN": "NaN", "Infinity": "Infinity", "-Infinity": "-Infinity", "1e400": "Infinity"}
PLAIN_TEXT_MEDIA_TYPE = "text/plain"
FINITE_INVALID_REQUESTS = {
    "lightness-above-range": ('{"colors": [{"l": 500, "a": 0, "b": 0, "weight": 1.0}], "k": 5}', JSON_MEDIA_TYPE),
    "lightness-missing": ('{"colors": [{"a": 0, "b": 0, "weight": 1.0}], "k": 5}', JSON_MEDIA_TYPE),
    "empty-palette": ('{"colors": [], "k": 5}', JSON_MEDIA_TYPE),
    "k-below-range": ('{"colors": [{"l": 50, "a": 0, "b": 0, "weight": 1.0}], "k": 0}', JSON_MEDIA_TYPE),
    "malformed-json": ('{"colors": [', JSON_MEDIA_TYPE),
    "json-sent-as-plain-text": (json.dumps(VALID_PALETTE_REQUEST), PLAIN_TEXT_MEDIA_TYPE),
}


def _field_placements() -> List[tuple]:
    return [(field, position) for field in PALETTE_COLOR_FIELDS for position in PALETTE_POSITIONS] + [("k", 0)]


def _raw_palette_body(field: str, position: int, raw_value: str) -> str:
    request: Dict[str, Any] = {"colors": [{"l": 50, "a": 0, "b": 0, "weight": 1.0} for _ in PALETTE_POSITIONS], "k": 5}
    target = request if field == "k" else request["colors"][position]
    target[field] = RAW_VALUE_PLACEHOLDER
    return json.dumps(request).replace(json.dumps(RAW_VALUE_PLACEHOLDER), raw_value)


def _non_finite_bodies() -> List[Any]:
    return [
        pytest.param(_raw_palette_body(field, position, value), id=f"{field}[{position}]={value}")
        for field, position in _field_placements()
        for value in NON_FINITE_JSON_VALUES
    ]


def _finite_control_bodies() -> List[Any]:
    return [
        pytest.param(_raw_palette_body(field, position, FINITE_JSON_VALUES[field]), id=f"{field}[{position}]")
        for field, position in _field_placements()
    ]


def _reject_non_finite_token(token: str) -> None:
    raise ValueError(f"body carries the non-finite JSON token {token}")


def _non_finite_token_violations(response: Any) -> List[str]:
    try:
        json.loads(response.text, parse_constant=_reject_non_finite_token)
    except ValueError as error:
        return [str(error)]
    return []


def _raw_query_response(client: TestClient, raw_body: str, media_type: str = JSON_MEDIA_TYPE) -> Any:
    return client.post("/query/palette", content=raw_body, headers={"content-type": media_type})


def _raw_query_violations(corpus: Optional[list], raw_body: str, expected_status: int) -> List[str]:
    client = _build_query_client(corpus, raise_server_exceptions=False)
    response = _raw_query_response(client, raw_body)
    conformance = _conformance_violations(client.app.openapi(), "post", "/query/palette", response, expected_status)
    return conformance + _non_finite_token_violations(response)


def _status_and_body(request: Dict[str, Any]) -> tuple:
    response = _build_query_client(_tiny_corpus()).post("/query/palette", json=request)
    return response.status_code, response.json()


def _raw_status_and_body(raw_body: str) -> tuple:
    response = _raw_query_response(_build_query_client(_tiny_corpus(), raise_server_exceptions=False), raw_body)
    return response.status_code, response.json()


def _default_handler_query_client(corpus: list) -> TestClient:
    application = FastAPI()
    application.include_router(create_query_controller(create_autospec(QueryByPaletteUseCase, instance=True), corpus))
    return TestClient(application, raise_server_exceptions=False)


def _raw_status_and_content(client: TestClient, raw_body: str, media_type: str) -> tuple:
    response = _raw_query_response(client, raw_body, media_type)
    return response.status_code, response.content


def _finite_invalid_requests() -> List[Any]:
    return [
        pytest.param(raw_body, media_type, id=request_name)
        for request_name, (raw_body, media_type) in FINITE_INVALID_REQUESTS.items()
    ]


class TestNonFiniteRequestConformance:
    @pytest.mark.parametrize("raw_body", _non_finite_bodies())
    def test_should_answer_422_when_a_palette_query_carries_a_non_finite_number(self, raw_body):
        assert_that(_raw_query_violations(_tiny_corpus(), raw_body, 422)).is_empty()

    @pytest.mark.parametrize("raw_body", _non_finite_bodies())
    def test_should_answer_422_before_503_when_a_non_finite_number_arrives_without_a_corpus(self, raw_body):
        assert_that(_raw_query_violations(None, raw_body, 422)).is_empty()

    @pytest.mark.parametrize("raw_body", _finite_control_bodies())
    def test_should_answer_200_when_the_raw_body_carries_a_finite_number_in_place_of_the_non_finite_one(self, raw_body):
        assert_that(_raw_query_violations(_tiny_corpus(), raw_body, 200)).is_empty()

    def test_should_answer_overflowing_weights_as_their_shares_when_the_weights_sum_past_the_largest_float(self):
        assert_that(_status_and_body(OVERFLOWING_WEIGHTS_REQUEST)).is_equal_to(_status_and_body(UNIT_WEIGHTS_REQUEST))

    def test_should_serve_the_query_when_the_weights_overflow_only_in_histogram_order(self):
        assert_that(_query_violations(_tiny_corpus(), HISTOGRAM_ORDER_OVERFLOW_REQUEST, 200)).is_empty()


class TestValidationErrorBody:
    @pytest.mark.parametrize(("raw_value", "echoed_input"), list(ECHOED_NON_FINITE_LIGHTNESS.items()))
    def test_should_echo_the_non_finite_number_as_its_json_token_in_a_string_when_a_lightness_is_not_finite(
        self, raw_value, echoed_input
    ):
        status_and_body = _raw_status_and_body(_raw_palette_body("l", 0, raw_value))

        assert_that(status_and_body).is_equal_to(
            (422, {"detail": [{**NON_FINITE_LIGHTNESS_ERROR, "input": echoed_input}]})
        )

    @pytest.mark.parametrize(("raw_body", "media_type"), _finite_invalid_requests())
    def test_should_answer_byte_for_byte_as_fastapis_default_handler_when_an_invalid_request_has_only_finite_numbers(
        self, raw_body, media_type
    ):
        answer = _raw_status_and_content(
            _build_query_client(_tiny_corpus(), raise_server_exceptions=False), raw_body, media_type
        )

        assert_that(answer).is_equal_to(
            _raw_status_and_content(_default_handler_query_client(_tiny_corpus()), raw_body, media_type)
        )


class TestNonFiniteNumbersAsStrings:
    def test_should_echo_each_non_finite_number_as_its_json_token_when_the_payload_carries_one(self):
        payload = [{"loc": ["body", "k"], "input": [math.nan, math.inf, -math.inf]}]

        assert_that(with_non_finite_numbers_as_strings(payload)).is_equal_to(
            [{"loc": ["body", "k"], "input": ["NaN", "Infinity", "-Infinity"]}]
        )

    def test_should_leave_the_payload_unchanged_when_every_number_is_finite(self):
        payload = [{"loc": ["body", "colors", 1, "l"], "input": 100.5, "ctx": {"le": 100.0}, "msg": "too light"}]

        assert_that(with_non_finite_numbers_as_strings(payload)).is_equal_to(payload)
