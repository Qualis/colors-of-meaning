import threading
from typing import Any, Callable, List
from unittest.mock import ANY, Mock, create_autospec
import numpy as np

from fastapi import FastAPI
from fastapi.testclient import TestClient

from colors_of_meaning.application.use_case.health_use_case import HealthUseCase
from colors_of_meaning.application.use_case.query_by_palette_use_case import QueryByPaletteUseCase
from colors_of_meaning.domain.health.health_status import HealthResult, HealthStatus
from colors_of_meaning.interface.api.controller.health_controller import create_health_controller
from colors_of_meaning.interface.api.controller.query_controller import (
    create_query_controller,
)
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.lab_color import LabColor

SINGLE_COLOR_PALETTE_QUERY = {"colors": [{"l": 50, "a": 0, "b": 0, "weight": 1.0}], "k": 5}
QUERY_HOLD_TIMEOUT_SECONDS = 5
LIVENESS_DEADLINE_SECONDS = 1


def _single_document_corpus() -> List[ColoredDocument]:
    return [
        ColoredDocument(
            histogram=np.ones(8, dtype=np.float64) / 8,
            document_id="doc_1",
        )
    ]


def _create_test_app(mock_use_case: Mock) -> FastAPI:
    app = FastAPI()
    router = create_query_controller(mock_use_case, _single_document_corpus())
    app.include_router(router)
    return app


def _create_query_and_health_app(query_use_case: Mock, health_use_case: Mock) -> FastAPI:
    app = FastAPI()
    app.include_router(create_query_controller(query_use_case, _single_document_corpus()))
    app.include_router(create_health_controller(health_use_case))
    return app


def _healthy_liveness_use_case() -> Mock:
    health_use_case = Mock(spec=HealthUseCase)
    health_use_case.check_liveness.return_value = HealthResult(HealthStatus.HEALTHY)
    return health_use_case


def _query_held_until_released(started: threading.Event, release: threading.Event) -> Callable[..., List[Any]]:
    def execute(**_: Any) -> List[Any]:
        started.set()
        release.wait(timeout=QUERY_HOLD_TIMEOUT_SECONDS)
        return []

    return execute


def _record_liveness_status(client: TestClient, status_codes: List[int]) -> None:
    status_codes.append(client.get("/health/live").status_code)


def _finished_with_ok(thread: threading.Thread, status_codes: List[int]) -> bool:
    return not thread.is_alive() and status_codes == [200]


class TestQueryController:
    def test_should_return_200_for_valid_palette_query(self) -> None:
        mock_use_case = Mock()
        mock_use_case.execute.return_value = [("doc_1", 0.5)]

        app = _create_test_app(mock_use_case)
        client = TestClient(app)

        response = client.post(
            "/query/palette",
            json={
                "colors": [{"l": 50, "a": 0, "b": 0, "weight": 1.0}],
                "k": 5,
            },
        )

        assert response.status_code == 200

    def test_should_return_matches(self) -> None:
        mock_use_case = Mock()
        mock_use_case.execute.return_value = [("doc_1", 0.5)]

        app = _create_test_app(mock_use_case)
        client = TestClient(app)

        response = client.post(
            "/query/palette",
            json={
                "colors": [{"l": 50, "a": 0, "b": 0, "weight": 1.0}],
                "k": 5,
            },
        )

        assert len(response.json()["matches"]) == 1

    def test_should_return_query_colors_count(self) -> None:
        mock_use_case = Mock()
        mock_use_case.execute.return_value = []

        app = _create_test_app(mock_use_case)
        client = TestClient(app)

        response = client.post(
            "/query/palette",
            json={
                "colors": [
                    {"l": 50, "a": 0, "b": 0, "weight": 1.0},
                    {"l": 75, "a": 10, "b": -10, "weight": 0.5},
                ],
                "k": 5,
            },
        )

        assert response.json()["query_colors"] == 2

    def test_should_return_422_for_empty_colors(self) -> None:
        mock_use_case = Mock()

        app = _create_test_app(mock_use_case)
        client = TestClient(app)

        response = client.post(
            "/query/palette",
            json={"colors": [], "k": 5},
        )

        assert response.status_code == 422

    def test_should_pass_each_color_with_its_weight_and_k_to_the_use_case_when_a_palette_is_queried(self) -> None:
        query_use_case = create_autospec(QueryByPaletteUseCase, instance=True)
        query_use_case.execute.return_value = []
        client = TestClient(_create_test_app(query_use_case))

        client.post("/query/palette", json={"colors": [{"l": 10, "a": -100, "b": 100, "weight": 3.0}], "k": 3})

        query_use_case.execute.assert_called_once_with(
            palette=[(LabColor(l=10, a=-100, b=100), 3.0)], corpus_docs=ANY, k=3
        )

    def test_should_answer_liveness_when_a_palette_query_is_in_progress(self) -> None:
        started = threading.Event()
        release = threading.Event()
        query_use_case = Mock()
        query_use_case.execute.side_effect = _query_held_until_released(started, release)
        app = _create_query_and_health_app(query_use_case, _healthy_liveness_use_case())
        liveness_status_codes: List[int] = []

        with TestClient(app) as client:
            query_thread = threading.Thread(
                target=client.post,
                args=("/query/palette",),
                kwargs={"json": SINGLE_COLOR_PALETTE_QUERY},
                daemon=True,
            )
            liveness_thread = threading.Thread(
                target=_record_liveness_status,
                args=(client, liveness_status_codes),
                daemon=True,
            )
            query_thread.start()
            query_in_progress = started.wait(timeout=QUERY_HOLD_TIMEOUT_SECONDS)
            liveness_thread.start()
            liveness_thread.join(timeout=LIVENESS_DEADLINE_SECONDS)
            liveness_answered_during_query = query_in_progress and _finished_with_ok(
                liveness_thread, liveness_status_codes
            )
            release.set()
            query_thread.join(timeout=QUERY_HOLD_TIMEOUT_SECONDS)
            liveness_thread.join(timeout=QUERY_HOLD_TIMEOUT_SECONDS)

        assert liveness_answered_during_query
