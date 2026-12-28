import json
import pickle  # nosec B403
from dataclasses import dataclass
from typing import List

from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.infrastructure.ml.distance_calculator_factory import create_distance_calculator
from colors_of_meaning.application.use_case.compare_documents_use_case import (
    CompareDocumentsUseCase,
)
from colors_of_meaning.application.use_case.query_by_palette_use_case import (
    QueryByPaletteUseCase,
)
from colors_of_meaning.interface.cli.codebook_loading import load_codebook
from colors_of_meaning.interface.cli.entry_point import run_cli
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig


@dataclass
class QueryArgs:
    config: str = "configs/base.yaml"
    palette_json: str = '[{"l": 50, "a": 0, "b": 0, "weight": 1.0}]'
    encoded_documents: str = "artifacts/encoded/test_documents.pkl"
    codebook_name: str = "codebook_4096"
    k: int = 5


def _parse_palette(palette_json: str) -> list:
    raw = json.loads(palette_json)
    palette = []
    for entry in raw:
        color = LabColor(
            l=float(entry["l"]),
            a=float(entry["a"]),
            b=float(entry["b"]),
        )
        weight = float(entry.get("weight", 1.0))
        palette.append((color, weight))
    return palette


def main(args: QueryArgs) -> None:
    print(f"Loading encoded documents from {args.encoded_documents}...")
    with open(args.encoded_documents, "rb") as f:
        documents: List[ColoredDocument] = pickle.load(f)  # nosec B301  # nosemgrep

    print(f"Loading codebook {args.codebook_name}...")
    codebook = load_codebook(args.codebook_name)

    palette = _parse_palette(args.palette_json)
    print(f"Querying with {len(palette)} colors, k={args.k}...")

    distance_config = SynestheticConfig.from_yaml(args.config).distance
    distance_calculator = create_distance_calculator(distance_config.metric, codebook, distance_config)
    compare_use_case = CompareDocumentsUseCase(distance_calculator=distance_calculator)
    query_use_case = QueryByPaletteUseCase(
        compare_use_case=compare_use_case,
        codebook=codebook,
    )

    results = query_use_case.execute(
        palette=palette,
        corpus_docs=documents,
        k=args.k,
    )

    print(f"\nTop {args.k} matches:")
    print("-" * 40)
    for rank, (doc_id, distance) in enumerate(results, 1):
        print(f"  {rank}. {doc_id} (distance: {distance:.4f})")


if __name__ == "__main__":
    run_cli(main, QueryArgs)
