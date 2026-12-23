from typing import Any, Callable, Dict, List, Tuple, Union

from fastapi import APIRouter, status

from colors_of_meaning.application.use_case.query_by_palette_use_case import (
    QueryByPaletteUseCase,
)
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.interface.api.data_transfer_object.palette_query_dto import (
    PaletteQueryRequestDTO,
    PaletteQueryResponseDTO,
    PaletteMatchDTO,
    QueryUnavailableDTO,
)

QUERY_PALETTE_PATH = "/query/palette"
QUERY_PALETTE_ROUTE_NAME = "query_by_palette"
QUERY_PALETTE_SUMMARY = "Query documents by color palette"
QUERY_PALETTE_DESCRIPTION = (
    "Find documents matching a specified color distribution; answers 503 until the encoded corpus artifact "
    "is provisioned"
)
QUERY_PALETTE_RESPONSES: Dict[Union[int, str], Dict[str, Any]] = {
    status.HTTP_200_OK: {
        "model": PaletteQueryResponseDTO,
        "description": "Documents nearest the palette, closest first",
    },
    status.HTTP_503_SERVICE_UNAVAILABLE: {
        "model": QueryUnavailableDTO,
        "description": "The encoded corpus artifact is not provisioned",
    },
}


def _add_query_palette_route(router: APIRouter, endpoint: Callable[..., Any], status_code: int) -> None:
    router.add_api_route(
        QUERY_PALETTE_PATH,
        endpoint,
        methods=["POST"],
        name=QUERY_PALETTE_ROUTE_NAME,
        summary=QUERY_PALETTE_SUMMARY,
        description=QUERY_PALETTE_DESCRIPTION,
        status_code=status_code,
        response_model=QUERY_PALETTE_RESPONSES[status_code]["model"],
        response_description=QUERY_PALETTE_RESPONSES[status_code]["description"],
        responses=QUERY_PALETTE_RESPONSES,
    )


def create_query_controller(
    query_use_case: QueryByPaletteUseCase,
    corpus_docs: List[ColoredDocument],
) -> APIRouter:
    router = APIRouter(tags=["query"])

    def query_by_palette(request: PaletteQueryRequestDTO) -> PaletteQueryResponseDTO:
        palette: List[Tuple[LabColor, float]] = [(LabColor(l=c.l, a=c.a, b=c.b), c.weight) for c in request.colors]

        results = query_use_case.execute(
            palette=palette,
            corpus_docs=corpus_docs,
            k=request.k,
        )

        matches = [PaletteMatchDTO(document_id=doc_id, distance=distance) for doc_id, distance in results]

        return PaletteQueryResponseDTO(
            matches=matches,
            query_colors=len(request.colors),
        )

    _add_query_palette_route(router, query_by_palette, status.HTTP_200_OK)

    return router


def create_unavailable_query_controller(detail: str) -> APIRouter:
    router = APIRouter(tags=["query"])

    async def query_by_palette_unavailable(request: PaletteQueryRequestDTO) -> QueryUnavailableDTO:
        return QueryUnavailableDTO(detail=detail)

    _add_query_palette_route(router, query_by_palette_unavailable, status.HTTP_503_SERVICE_UNAVAILABLE)

    return router
