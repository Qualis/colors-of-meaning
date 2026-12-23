import contextvars
import logging
import sys
import os
import json
import importlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Type, Union

import numpy as np
import pytest
from assertpy import assert_that
from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi
from fastapi.testclient import TestClient
from lagom import Container
from pydantic import BaseModel, ValidationError
from unittest.mock import MagicMock, patch, Mock, mock_open

import colors_of_meaning.interface.api.main as main_module
from colors_of_meaning.interface.api.main import (
    app,
    get_container,
    get_global_container,
    create_app,
    main,
    run,
)
from colors_of_meaning.application.use_case.compare_documents_use_case import CompareDocumentsUseCase
from colors_of_meaning.application.use_case.health_use_case import HealthUseCase
from colors_of_meaning.application.use_case.query_by_palette_use_case import QueryByPaletteUseCase
from colors_of_meaning.domain.health.health_status import HealthResult, HealthStatus
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from colors_of_meaning.infrastructure.ml.jensen_shannon_distance_calculator import JensenShannonDistanceCalculator
from colors_of_meaning.infrastructure.ml.wasserstein_distance_calculator import WassersteinDistanceCalculator
from colors_of_meaning.interface.api.controller.health_controller import create_health_controller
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
    ExperimentConfigurationError,
    ExperimentRuntimeContext,
)
from colors_of_meaning.shared.synesthetic_config import (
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


def _build_query_client(corpus: list) -> TestClient:
    with patch.object(main_module, "_load_query_codebook", return_value=_tiny_codebook()):
        with patch.object(main_module, "_load_corpus", return_value=corpus):
            return TestClient(create_app())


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

    def test_should_have_application_version(self):
        assert_that(app.version).is_equal_to("1.0.0")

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
    def test_main_function(self, mock_get_provider, mock_run):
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
    def test_run_function(self, mock_main):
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
    def test_should_load_codebook_when_artifact_present(self, mock_load):
        expected = _tiny_codebook()
        mock_load.return_value = expected

        assert_that(main_module._load_query_codebook()).is_same_as(expected)

    @patch("colors_of_meaning.interface.api.main.FileColorCodebookRepository.load")
    def test_should_fall_back_to_uniform_grid_when_codebook_artifact_absent(self, mock_load):
        mock_load.return_value = None

        codebook = main_module._load_query_codebook()

        assert_that(codebook.num_bins).is_equal_to(main_module.FALLBACK_BINS_PER_DIMENSION**3)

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

    def test_should_load_codebook_named_by_artifact_paths_when_paths_supplied(self):
        paths = ArtifactPaths(codebook_base_path="artifacts/codebooks", codebook_name="experiment_book")

        with patch.object(main_module, "FileColorCodebookRepository") as repository_class:
            repository_class.return_value.load.return_value = _tiny_codebook()
            main_module._load_query_codebook(paths)

        repository_class.return_value.load.assert_called_once_with("experiment_book")

    def test_should_read_supplied_corpus_path_when_path_provided(self, tmp_path):
        missing = tmp_path / "supplied.pkl"

        loaded = main_module._load_corpus(str(missing))

        assert_that(loaded).is_none()


class TestDistanceCalculatorSelection:
    def test_should_select_wasserstein_when_metric_is_wasserstein(self):
        calculator = main_module._select_distance_calculator("wasserstein", _tiny_codebook())

        assert_that(calculator).is_instance_of(WassersteinDistanceCalculator)

    def test_should_select_jensen_shannon_when_metric_is_not_wasserstein(self):
        calculator = main_module._select_distance_calculator("jensen_shannon", _tiny_codebook())

        assert_that(calculator).is_instance_of(JensenShannonDistanceCalculator)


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


class TestContainerConstruction:
    def test_should_build_container_once_when_module_is_imported(self):
        importlib.reload(main_module)

        assert_that(main_module._global_container).is_none()

    def test_should_return_usable_container_from_get_global_container(self):
        main_module._global_container = None

        assert_that(get_global_container()).is_instance_of(Container)

    def test_should_cache_global_container_across_calls(self):
        main_module._global_container = None

        first = get_global_container()
        second = get_global_container()

        assert_that(first).is_same_as(second)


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
