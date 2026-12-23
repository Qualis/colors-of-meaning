import asyncio
import logging
from typing import List

import pytest
from assertpy import assert_that
from fastapi import FastAPI, Response, status
from fastapi.testclient import TestClient
from pydantic import ValidationError
from unittest.mock import MagicMock

from colors_of_meaning.application.use_case.health_use_case import HealthUseCase
from colors_of_meaning.domain.health.health_status import HealthResult, HealthStatus
from colors_of_meaning.interface.api.controller.health_controller import create_health_controller
from colors_of_meaning.interface.api.data_transfer_object.health_dto import (
    LivenessResponseDataTransferObject,
    ReadinessResponseDataTransferObject,
)


@pytest.fixture
def mock_health_use_case():
    health_use_case = MagicMock(spec=HealthUseCase)

    liveness_result = HealthResult(HealthStatus.HEALTHY)
    health_use_case.check_liveness.return_value = liveness_result

    readiness_result = HealthResult(HealthStatus.HEALTHY)
    health_use_case.check_readiness.return_value = readiness_result

    return health_use_case


@pytest.fixture
def app(mock_health_use_case):
    app = FastAPI()
    health_controller = create_health_controller(mock_health_use_case)
    app.include_router(health_controller)
    return app


@pytest.fixture
def client(app):
    return TestClient(app)


def _route_endpoint(controller, path):
    return next(route.endpoint for route in controller.routes if route.path == path)


HEALTH_CONTROLLER_LOGGER = "colors_of_meaning.interface.api.controller.health_controller"


def _probe_levels(caplog: pytest.LogCaptureFixture) -> List[int]:
    return [record.levelno for record in caplog.records if record.name == HEALTH_CONTROLLER_LOGGER]


class TestHealthController:
    def test_should_create_health_controller(self, mock_health_use_case):
        controller = create_health_controller(mock_health_use_case)

        assert_that(controller).is_not_none()

    def test_should_return_200_for_liveness_endpoint(self, client):
        response = client.get("/health/live")

        assert_that(response.status_code).is_equal_to(status.HTTP_200_OK)

    def test_should_return_up_status_for_healthy_liveness(self, client):
        response = client.get("/health/live")

        assert_that(response.json()).contains_entry({"status": "up"})

    def test_should_return_200_for_readiness_endpoint_when_healthy(self, client):
        response = client.get("/health/ready")

        assert_that(response.status_code).is_equal_to(status.HTTP_200_OK)

    def test_should_return_ready_status_for_healthy_readiness(self, client):
        response = client.get("/health/ready")

        assert_that(response.json()).contains_entry({"status": "ready"})

    def test_should_include_empty_checks_for_healthy_readiness(self, client, mock_health_use_case):
        mock_health_use_case.check_readiness.return_value = HealthResult(HealthStatus.HEALTHY, {})

        response = client.get("/health/ready")

        assert_that(response.json()).contains_entry({"checks": {}})

    def test_should_include_detailed_checks_for_readiness(self, client, mock_health_use_case):
        details = {"storage": {"status": True, "message": "Storage is available"}}
        mock_health_use_case.check_readiness.return_value = HealthResult(HealthStatus.HEALTHY, details)

        response = client.get("/health/ready")

        assert_that(response.json()).contains_entry({"checks": details})

    def test_should_return_503_for_unhealthy_readiness(self, client, mock_health_use_case):
        mock_health_use_case.check_readiness.return_value = HealthResult(HealthStatus.UNHEALTHY)

        response = client.get("/health/ready")

        assert_that(response.status_code).is_equal_to(status.HTTP_503_SERVICE_UNAVAILABLE)

    def test_should_return_not_ready_status_for_unhealthy_readiness(self, client, mock_health_use_case):
        mock_health_use_case.check_readiness.return_value = HealthResult(HealthStatus.UNHEALTHY)

        response = client.get("/health/ready")

        assert_that(response.json()).contains_entry({"status": "not_ready"})

    def test_should_report_missing_codebook_component_when_readiness_unhealthy(self, client, mock_health_use_case):
        details = {"codebook": {"status": False, "message": "Codebook artifact is missing"}}
        mock_health_use_case.check_readiness.return_value = HealthResult(HealthStatus.UNHEALTHY, details)

        response = client.get("/health/ready")

        assert_that(response.json()["checks"]["codebook"]["message"]).is_equal_to("Codebook artifact is missing")

    def test_should_return_down_status_for_unhealthy_liveness(self, client, mock_health_use_case):
        mock_health_use_case.check_liveness.return_value = HealthResult(HealthStatus.UNHEALTHY)

        response = client.get("/health/live")

        assert_that(response.json()).contains_entry({"status": "down"})

    def test_should_return_503_when_liveness_is_unhealthy(self, client, mock_health_use_case):
        mock_health_use_case.check_liveness.return_value = HealthResult(HealthStatus.UNHEALTHY)

        response = client.get("/health/live")

        assert_that(response.status_code).is_equal_to(status.HTTP_503_SERVICE_UNAVAILABLE)

    def test_should_set_503_on_passed_response_when_liveness_is_unhealthy(self, mock_health_use_case):
        mock_health_use_case.check_liveness.return_value = HealthResult(HealthStatus.UNHEALTHY)
        liveness_handler = _route_endpoint(create_health_controller(mock_health_use_case), "/health/live")
        response = Response()

        liveness_handler(response)

        assert_that(response.status_code).is_equal_to(status.HTTP_503_SERVICE_UNAVAILABLE)

    def test_should_return_liveness_dto_instance(self, mock_health_use_case):
        controller = create_health_controller(mock_health_use_case)
        liveness_handler = _route_endpoint(controller, "/health/live")

        result = liveness_handler(Response())

        assert_that(result).is_instance_of(LivenessResponseDataTransferObject)

    def test_should_return_readiness_dto_instance(self, mock_health_use_case):
        controller = create_health_controller(mock_health_use_case)
        readiness_handler = _route_endpoint(controller, "/health/ready")

        result = asyncio.run(readiness_handler(Response()))

        assert_that(result).is_instance_of(ReadinessResponseDataTransferObject)


class TestHealthProbeLogging:
    def test_should_log_healthy_probe_at_debug_when_liveness_is_healthy(self, client, caplog):
        with caplog.at_level(logging.DEBUG, logger=HEALTH_CONTROLLER_LOGGER):
            client.get("/health/live")

        assert_that(_probe_levels(caplog)).is_equal_to([logging.DEBUG])

    def test_should_log_unhealthy_probe_at_warning_when_readiness_is_unhealthy(
        self, client, mock_health_use_case, caplog
    ):
        mock_health_use_case.check_readiness.return_value = HealthResult(HealthStatus.UNHEALTHY)

        with caplog.at_level(logging.DEBUG, logger=HEALTH_CONTROLLER_LOGGER):
            client.get("/health/ready")

        assert_that(_probe_levels(caplog)).is_equal_to([logging.WARNING])


class TestHealthStatusVocabulary:
    def test_should_reject_unknown_liveness_status_when_building_response(self):
        with pytest.raises(ValidationError):
            LivenessResponseDataTransferObject(status="dwn")

    def test_should_reject_unknown_readiness_status_when_building_response(self):
        with pytest.raises(ValidationError):
            ReadinessResponseDataTransferObject(status="notready")
