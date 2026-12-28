from dataclasses import dataclass

from colors_of_meaning.shared.configuration import DEFAULT_CODEBOOK_NAME, DEFAULT_MODEL_PATH
from colors_of_meaning.shared.synesthetic_config import MapperType, SynestheticConfig
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import (
    SentenceEmbeddingAdapter,
)
from colors_of_meaning.infrastructure.ml.color_mapper_factory import load_color_mapper
from colors_of_meaning.infrastructure.visualization.pillow_document_image_renderer import (
    PillowDocumentImageRenderer,
)
from colors_of_meaning.domain.service.color_mapper import QuantizedColorMapper
from colors_of_meaning.domain.service.document_image_renderer import DocumentImageLayout
from colors_of_meaning.application.use_case.encode_document_use_case import (
    EncodeDocumentUseCase,
)
from colors_of_meaning.application.use_case.encode_document_to_image_use_case import (
    EncodeDocumentToImageUseCase,
)
from colors_of_meaning.interface.cli.codebook_loading import load_codebook, load_text_lines
from colors_of_meaning.interface.cli.entry_point import run_cli


@dataclass
class EncodeImageArgs:
    text: str = ""
    dataset_path: str = "data/sample_test.txt"
    index: int = 0
    layout: DocumentImageLayout = "score"
    dpi: int = 300
    config: str = "configs/base.yaml"
    model_path: str = DEFAULT_MODEL_PATH
    mapper_type: MapperType = "unconstrained"
    codebook_name: str = DEFAULT_CODEBOOK_NAME
    output_path: str = "reports/figures/document_a4.png"


def _resolve_text(args: EncodeImageArgs) -> str:
    if args.text:
        return args.text
    return load_text_lines(args.dataset_path)[args.index]


def _build_encode_use_case(args: EncodeImageArgs, config: SynestheticConfig) -> EncodeDocumentUseCase:
    color_mapper = load_color_mapper(args.mapper_type, config, args.model_path)
    codebook = load_codebook(args.codebook_name)
    return EncodeDocumentUseCase(QuantizedColorMapper(color_mapper, codebook))


def main(args: EncodeImageArgs) -> None:
    config = SynestheticConfig.from_yaml(args.config)
    document_text = _resolve_text(args)

    encode_use_case = _build_encode_use_case(args, config)
    use_case = EncodeDocumentToImageUseCase(encode_use_case, PillowDocumentImageRenderer())

    embeddings = SentenceEmbeddingAdapter().encode_document_sentences(document_text)
    document = use_case.execute(
        embeddings,
        document_id=f"encoded_{args.index}",
        layout=args.layout,
        output_path=args.output_path,
        dpi=args.dpi,
    )

    sentences = len(document.color_sequence or [])
    print(f"Saved {args.output_path} ({args.layout} layout, {args.dpi} DPI, {sentences} sentences)")


if __name__ == "__main__":
    run_cli(main, EncodeImageArgs)
