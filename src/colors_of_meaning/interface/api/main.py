import json
import logging
import pickle  # nosec B403
import sys
from pathlib import Path
from typing import Any, List, Optional, cast

import uvicorn
from fastapi import APIRouter, FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from lagom import Container

from colors_of_meaning.application.use_case.compare_documents_use_case import CompareDocumentsUseCase
from colors_of_meaning.application.use_case.health_use_case import HealthUseCase
from colors_of_meaning.application.use_case.query_by_palette_use_case import QueryByPaletteUseCase
from colors_of_meaning.domain.health.health_checker import HealthChecker
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from colors_of_meaning.infrastructure.ml.distance_calculator_factory import create_distance_calculator
from colors_of_meaning.infrastructure.observability.json_logging import configure_logging
from colors_of_meaning.infrastructure.persistence.file_color_codebook_repository import (
    FileColorCodebookRepository,
)
from colors_of_meaning.infrastructure.system.health_factory import create_health_checker
from colors_of_meaning.interface.api.controller.health_controller import create_health_controller
from colors_of_meaning.interface.api.correlation_id_middleware import CorrelationIdMiddleware
from colors_of_meaning.interface.api.controller.query_controller import (
    create_query_controller,
    create_unavailable_query_controller,
)
from colors_of_meaning.shared.configuration import (
    DEFAULT_CORPUS_PATH,
    ArtifactPaths,
    ExperimentRuntimeContext,
    build_experiment_runtime_context,
    get_application_setting_provider,
)
from colors_of_meaning.shared.synesthetic_config import (
    CodebookConfig,
    ExperimentConfigurationError,
    SynestheticConfig,
)
from colors_of_meaning.shared.correlation_id import bind_correlation_id, current_correlation_id
from colors_of_meaning import __version__

logger = logging.getLogger(__name__)

APPLICATION_TITLE = "Colors of Meaning API"
APPLICATION_VERSION = __version__
CORPUS_ARTIFACT_PATH = DEFAULT_CORPUS_PATH
CORPUS_UNAVAILABLE_DETAIL = "Color retrieval is unavailable: encoded corpus artifact is missing"


def _warn_when_codebook_size_differs(
    codebook: ColorCodebook, codebook_config: CodebookConfig, codebook_name: str
) -> None:
    if codebook.num_bins == codebook_config.num_bins:
        return

    logger.warning(
        "codebook_size_mismatch",
        extra={
            "correlation_id": current_correlation_id(),
            "codebook_name": codebook_name,
            "codebook_num_bins": codebook.num_bins,
            "configured_num_bins": codebook_config.num_bins,
        },
    )


def _load_query_codebook(artifact_paths: ArtifactPaths, codebook_config: CodebookConfig) -> ColorCodebook:
    repository = FileColorCodebookRepository(artifact_paths.codebook_base_path)
    codebook = repository.load(artifact_paths.codebook_name)
    if codebook is not None:
        _warn_when_codebook_size_differs(codebook, codebook_config, artifact_paths.codebook_name)
        return codebook

    logger.warning(
        "Codebook artifact absent; falling back to uniform grid",
        extra={"correlation_id": current_correlation_id(), "expected_codebook": artifact_paths.codebook_name},
    )
    return ColorCodebook.create_uniform_grid(codebook_config.bins_per_dimension)


def _load_corpus(corpus_path: Optional[str] = None) -> Optional[List[ColoredDocument]]:
    resolved_path = corpus_path or CORPUS_ARTIFACT_PATH
    try:
        with open(resolved_path, "rb") as artifact:
            return cast(List[ColoredDocument], pickle.load(artifact))  # nosec B301  # nosemgrep
    except FileNotFoundError:
        logger.warning(
            "Encoded corpus artifact absent; query endpoint degraded",
            extra={"correlation_id": current_correlation_id(), "expected_corpus": resolved_path},
        )
        return None


def _log_experiment_resolution(runtime_context: ExperimentRuntimeContext) -> None:
    artifact_paths = runtime_context.artifact_paths
    logger.info(
        "Experiment configuration resolved",
        extra={
            "correlation_id": current_correlation_id(),
            "experiment_config_path": runtime_context.experiment_config_path,
            "model_path": artifact_paths.model_path,
            "codebook_name": artifact_paths.codebook_name,
            "corpus_path": artifact_paths.corpus_path,
        },
    )


def _resolve_runtime_context() -> ExperimentRuntimeContext:
    settings_provider = get_application_setting_provider()
    try:
        runtime_context = build_experiment_runtime_context(settings_provider)
    except ExperimentConfigurationError as error:
        logger.error(
            "experiment_config_invalid",
            extra={
                "correlation_id": current_correlation_id(),
                "experiment_config_path": settings_provider.get("experiment_config"),
                "reason": str(error),
            },
        )
        raise

    _log_experiment_resolution(runtime_context)
    return runtime_context


def _create_runtime_health_checker(artifact_paths: ArtifactPaths) -> HealthChecker:
    model_path = Path(artifact_paths.model_path)
    return create_health_checker(
        codebook_base_path=artifact_paths.codebook_base_path,
        codebook_name=artifact_paths.codebook_name,
        models_path=str(model_path.parent),
        model_file=model_path.name,
    )


def get_container(runtime_context: Optional[ExperimentRuntimeContext] = None) -> Container:
    container = Container()

    context = runtime_context if runtime_context is not None else _resolve_runtime_context()
    container[ExperimentRuntimeContext] = lambda: context
    container[SynestheticConfig] = lambda: context.synesthetic_config
    container[ArtifactPaths] = lambda: context.artifact_paths

    distance_config = context.synesthetic_config.distance
    codebook = _load_query_codebook(context.artifact_paths, context.synesthetic_config.codebook)

    container[ColorCodebook] = lambda: codebook
    container[DistanceCalculator] = lambda: create_distance_calculator(  # type: ignore
        distance_config.metric, codebook, distance_config
    )
    container[CompareDocumentsUseCase] = CompareDocumentsUseCase
    container[QueryByPaletteUseCase] = QueryByPaletteUseCase

    health_checker = _create_runtime_health_checker(context.artifact_paths)
    container[HealthChecker] = lambda: health_checker  # type: ignore
    container[HealthUseCase] = HealthUseCase

    return container


def _build_query_router(container: Container, corpus: Optional[List[ColoredDocument]]) -> APIRouter:
    if corpus is None:
        return create_unavailable_query_controller(CORPUS_UNAVAILABLE_DETAIL)
    return create_query_controller(container[QueryByPaletteUseCase], corpus)


def _log_query_readiness(
    runtime_context: ExperimentRuntimeContext, codebook: ColorCodebook, corpus: Optional[List[ColoredDocument]]
) -> None:
    logger.info(
        "Query API wiring complete",
        extra={
            "correlation_id": current_correlation_id(),
            "codebook_name": runtime_context.artifact_paths.codebook_name,
            "codebook_num_bins": codebook.num_bins,
            "corpus_documents": len(corpus) if corpus is not None else "absent",
            "distance_metric": runtime_context.synesthetic_config.distance.metric,
        },
    )


def with_non_finite_numbers_as_strings(payload: Any) -> Any:
    return json.loads(json.dumps(payload), parse_constant=str)


async def finite_request_validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": with_non_finite_numbers_as_strings(jsonable_encoder(exc.errors()))},
    )


def create_app() -> FastAPI:
    configure_logging()
    bind_correlation_id()
    application = FastAPI(
        title=APPLICATION_TITLE,
        version=APPLICATION_VERSION,
        exception_handlers={RequestValidationError: finite_request_validation_exception_handler},
    )
    application.add_middleware(CorrelationIdMiddleware)

    container = get_container()
    codebook = container[ColorCodebook]
    corpus = _load_corpus(container[ArtifactPaths].corpus_path)

    application.include_router(_build_query_router(container, corpus))
    application.include_router(create_health_controller(container[HealthUseCase]))

    _log_query_readiness(container[ExperimentRuntimeContext], codebook, corpus)

    return application


app = create_app()


def main(args: list) -> None:
    settings_provider = get_application_setting_provider()
    reload_setting = settings_provider.get("reload")
    host_setting = settings_provider.get("host")

    uvicorn.run(
        "colors_of_meaning.interface.api.main:app",
        reload=reload_setting,
        host=host_setting,
    )


def run() -> None:
    main(sys.argv[1:])
