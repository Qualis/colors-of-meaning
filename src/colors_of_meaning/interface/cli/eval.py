import math
from dataclasses import dataclass, field
from typing import Annotated, List, Literal

from colors_of_meaning.shared.configuration import DEFAULT_CODEBOOK_NAME, DEFAULT_MODEL_PATH
from colors_of_meaning.shared.synesthetic_config import DatasetName, DistanceMetric, MapperType, SynestheticConfig
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import (
    SentenceEmbeddingAdapter,
)
from colors_of_meaning.infrastructure.ml.color_mapper_factory import load_color_mapper
from colors_of_meaning.infrastructure.ml.distance_calculator_factory import create_distance_calculator
from colors_of_meaning.infrastructure.dataset.dataset_registry import (
    DATASET_DISPLAY_NAMES,
    DocumentCorpusOptions,
    create_dataset_repository,
    create_document_corpus,
)
from colors_of_meaning.infrastructure.evaluation.sklearn_metrics_calculator import (
    SklearnMetricsCalculator,
)
from colors_of_meaning.infrastructure.evaluation.color_histogram_classifier import (
    ColorHistogramClassifier,
)
from colors_of_meaning.infrastructure.evaluation.color_histogram_retriever import (
    ColorHistogramRetriever,
)
from colors_of_meaning.infrastructure.evaluation.embedding_retriever import (
    EmbeddingRetriever,
)
from colors_of_meaning.infrastructure.evaluation.tfidf_classifier import (
    TFIDFClassifier,
)
from colors_of_meaning.infrastructure.evaluation.hnsw_classifier import (
    HNSWClassifier,
)
from colors_of_meaning.application.use_case.encode_document_use_case import (
    EncodeDocumentUseCase,
)
from colors_of_meaning.application.use_case.evaluate_use_case import (
    EvaluateUseCase,
)
from colors_of_meaning.application.use_case.retrieval_evaluate_use_case import (
    RetrievalEvaluateUseCase,
)
from colors_of_meaning.domain.model.evaluation_result import EvaluationResult
from colors_of_meaning.domain.model.retrieval_evaluation import RetrievalEvaluation
from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository
from colors_of_meaning.domain.service.retriever import Retriever
from colors_of_meaning.interface.cli.codebook_loading import load_codebook
from colors_of_meaning.interface.cli.entry_point import run_cli
from colors_of_meaning.interface.cli.flag_resolution import ConfigPath, FromConfig, SampleCap, resolve_flags

DOCUMENT_CORPUS_LABEL = "documents"


@dataclass
class EvalArgs:
    config: str = "configs/base.yaml"
    dataset: Annotated[FromConfig[DatasetName], ConfigPath("dataset.name")] = None
    method: Literal["color", "tfidf", "hnsw"] = "color"
    task: Literal["classification", "retrieval"] = "classification"
    distance: Annotated[FromConfig[DistanceMetric], ConfigPath("distance.metric")] = None
    model_path: str = DEFAULT_MODEL_PATH
    codebook_name: str = DEFAULT_CODEBOOK_NAME
    k_neighbors: int = 5
    k_values: List[int] = field(default_factory=lambda: [1, 5, 10])
    mapper_type: MapperType = "unconstrained"
    max_samples: Annotated[SampleCap, ConfigPath("dataset.max_samples")] = None
    source: Literal["dataset", "documents"] = "dataset"
    documents_dir: str = "./documents"
    min_paragraph_chars: int = 200
    paragraphs_per_work: Annotated[FromConfig[int], ConfigPath("dataset.paragraphs_per_work")] = None
    split_strategy: Literal["work", "paragraph"] = "work"
    validation_fraction: float = 0.2
    test_fraction: float = 0.2


def _setup_dataset(dataset_name: DatasetName) -> DatasetRepository:
    print(f"Loading {DATASET_DISPLAY_NAMES[dataset_name]} dataset...")
    return create_dataset_repository(dataset_name)


def _build_dataset_repository(args: EvalArgs, config: SynestheticConfig) -> DatasetRepository:
    if args.source == "documents":
        return _build_document_corpus(args, config)
    return _setup_dataset(config.dataset.name)


def _build_document_corpus(args: EvalArgs, config: SynestheticConfig) -> DatasetRepository:
    print(f"Loading document corpus from {args.documents_dir}...")
    return create_document_corpus(
        DocumentCorpusOptions(
            documents_dir=args.documents_dir,
            min_paragraph_chars=args.min_paragraph_chars,
            paragraphs_per_work=config.dataset.paragraphs_per_work,
            split_strategy=args.split_strategy,
            validation_fraction=args.validation_fraction,
            test_fraction=args.test_fraction,
        )
    )


def _build_color_components(args: EvalArgs, config: SynestheticConfig) -> tuple:
    from colors_of_meaning.domain.service.color_mapper import QuantizedColorMapper

    embedding_adapter = SentenceEmbeddingAdapter()
    color_mapper = load_color_mapper(args.mapper_type, config, args.model_path)
    codebook = load_codebook(args.codebook_name)
    quantized_mapper = QuantizedColorMapper(color_mapper, codebook)
    encode_use_case = EncodeDocumentUseCase(quantized_mapper)
    distance_calculator = create_distance_calculator(config.distance.metric, codebook, config.distance)
    return embedding_adapter, encode_use_case, distance_calculator, math.log2(codebook.num_bins)


def _create_color_classifier(args: EvalArgs, config: SynestheticConfig) -> tuple:
    print("Using color histogram classifier...")
    embedding_adapter, encode_use_case, distance_calculator, bits_per_token = _build_color_components(args, config)
    classifier = ColorHistogramClassifier(embedding_adapter, encode_use_case, distance_calculator, k=args.k_neighbors)
    return classifier, bits_per_token


def _create_color_retriever(args: EvalArgs, config: SynestheticConfig) -> tuple:
    print("Using color histogram retriever...")
    embedding_adapter, encode_use_case, distance_calculator, bits_per_token = _build_color_components(args, config)
    retriever = ColorHistogramRetriever(embedding_adapter, encode_use_case, distance_calculator)
    return retriever, bits_per_token


def _create_classifier(args: EvalArgs, config: SynestheticConfig) -> tuple:
    if args.method == "color":
        return _create_color_classifier(args, config)
    elif args.method == "tfidf":
        print("Using TF-IDF baseline...")
        return TFIDFClassifier(), None
    elif args.method == "hnsw":
        print("Using HNSW baseline...")
        return HNSWClassifier(SentenceEmbeddingAdapter(), k=args.k_neighbors), None
    else:
        raise ValueError(f"Unknown method: {args.method}")


def _create_retriever(args: EvalArgs, config: SynestheticConfig) -> tuple:
    if args.method == "color":
        return _create_color_retriever(args, config)
    if args.method == "hnsw":
        print("Using embedding retriever...")
        return EmbeddingRetriever(SentenceEmbeddingAdapter()), None
    if args.method == "tfidf":
        raise ValueError("Retrieval not supported for method 'tfidf' (classification-only baseline)")
    raise ValueError(f"Unknown method: {args.method}")


def _dataset_label(args: EvalArgs, config: SynestheticConfig) -> str:
    if args.source == "documents":
        return DOCUMENT_CORPUS_LABEL
    return config.dataset.name


def _print_results(args: EvalArgs, config: SynestheticConfig, result: EvaluationResult) -> None:
    print("\n=== Evaluation Results ===")
    print(f"Dataset: {_dataset_label(args, config)}")
    print(f"Method: {args.method}")
    if args.method == "color":
        print(f"Distance: {config.distance.metric}")
    print(f"Accuracy: {result.accuracy:.4f}")
    print(f"Macro F1: {result.macro_f1:.4f}")
    if result.recall_at_k:
        for k, recall in sorted(result.recall_at_k.items()):
            print(f"Recall@{k}: {recall:.4f}")
    if result.bits_per_token is not None:
        print(f"Bits per token: {result.bits_per_token:.2f}")


def _print_retrieval_results(args: EvalArgs, config: SynestheticConfig, evaluation: RetrievalEvaluation) -> None:
    result = evaluation.result
    print("\n=== Retrieval Evaluation Results ===")
    print(f"Dataset: {_dataset_label(args, config)}")
    print(f"Method: {args.method}")
    if args.method == "color":
        print(f"Distance: {config.distance.metric}")
    print("Label-based retrieval (relevance = shared class label)")
    print(f"MRR: {result.mrr:.4f}")
    for k, recall in sorted(result.recall_at_k.items()):
        print(f"Recall@{k}: {recall:.4f}")
    for k, ndcg in sorted(evaluation.ndcg_at_k.items()):
        print(f"NDCG@{k} (graded, label relevance): {ndcg:.4f}")
    if result.bits_per_token is not None:
        print(f"Bits per token: {result.bits_per_token:.2f}")


def _run_classification(args: EvalArgs, config: SynestheticConfig, dataset_repo: DatasetRepository) -> None:
    classifier, bits_per_token = _create_classifier(args, config)
    evaluate_use_case = EvaluateUseCase(
        classifier,
        SklearnMetricsCalculator(),
        dataset_repo,
        train_split=config.dataset.train_split,
        test_split=config.dataset.test_split,
    )
    max_samples = config.dataset.max_samples
    limit_msg = f" (limited to {max_samples} samples per split)" if max_samples else ""
    print(f"Evaluating on {_dataset_label(args, config)} with {args.method} method{limit_msg}...")
    result = evaluate_use_case.execute(
        bits_per_token=bits_per_token, max_samples=max_samples, seed=config.training.seed
    )
    _print_results(args, config, result)


def _run_retrieval(args: EvalArgs, config: SynestheticConfig, dataset_repo: DatasetRepository) -> None:
    retriever: Retriever
    retriever, bits_per_token = _create_retriever(args, config)
    use_case = RetrievalEvaluateUseCase(
        retriever,
        SklearnMetricsCalculator(),
        dataset_repo,
        args.k_values,
        train_split=config.dataset.train_split,
        test_split=config.dataset.test_split,
    )
    max_samples = config.dataset.max_samples
    limit_msg = f" (limited to {max_samples} samples per split)" if max_samples else ""
    print(f"Evaluating retrieval on {_dataset_label(args, config)} with {args.method} method{limit_msg}...")
    evaluation = use_case.execute(bits_per_token=bits_per_token, max_samples=max_samples, seed=config.training.seed)
    _print_retrieval_results(args, config, evaluation)


def main(args: EvalArgs) -> None:
    run = resolve_flags(args, SynestheticConfig.from_yaml(args.config))
    dataset_repo = _build_dataset_repository(run.args, run.config)
    if run.args.task == "retrieval":
        _run_retrieval(run.args, run.config, dataset_repo)
        return
    _run_classification(run.args, run.config, dataset_repo)


if __name__ == "__main__":
    run_cli(main, EvalArgs)
