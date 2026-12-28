from dataclasses import dataclass

from colors_of_meaning.shared.configuration import DEFAULT_CODEBOOK_NAME, DEFAULT_CORPUS_PATH
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig
from colors_of_meaning.infrastructure.ml.distance_calculator_factory import create_distance_calculator
from colors_of_meaning.application.use_case.compare_documents_use_case import (
    CompareDocumentsUseCase,
)
from colors_of_meaning.interface.cli.codebook_loading import load_codebook, load_encoded_documents
from colors_of_meaning.interface.cli.entry_point import run_cli


@dataclass
class CompareArgs:
    config: str = "configs/base.yaml"
    encoded_documents: str = DEFAULT_CORPUS_PATH
    codebook_name: str = DEFAULT_CODEBOOK_NAME
    k: int = 5
    query_index: int = 0


def main(args: CompareArgs) -> None:
    config = SynestheticConfig.from_yaml(args.config)

    print(f"Loading encoded documents from {args.encoded_documents}...")
    documents = load_encoded_documents(args.encoded_documents)

    if args.query_index >= len(documents):
        raise ValueError(f"Query index {args.query_index} out of range")

    distance_calculator = create_distance_calculator(
        config.distance.metric, load_codebook(args.codebook_name), config.distance
    )
    use_case = CompareDocumentsUseCase(distance_calculator)

    query_doc = documents[args.query_index]
    print(f"\nQuery document: {query_doc.document_id}")

    nearest_neighbors = use_case.find_nearest_neighbors(query_doc, documents, k=args.k)

    print(f"\nTop {args.k} nearest neighbors:")
    for rank, (doc_id, distance) in enumerate(nearest_neighbors, 1):
        print(f"{rank}. {doc_id}: distance = {distance:.4f}")


if __name__ == "__main__":
    run_cli(main, CompareArgs)
