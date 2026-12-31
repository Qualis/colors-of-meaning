import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import AbstractSet, Annotated, Callable, Dict, FrozenSet, List, Literal, Optional, Sequence, Tuple

from colors_of_meaning.application.use_case.chance_floor_use_case import ChanceFloorUseCase
from colors_of_meaning.application.use_case.encode_document_use_case import (
    EncodeDocumentUseCase,
)
from colors_of_meaning.application.use_case.evaluate_use_case import EvaluateUseCase
from colors_of_meaning.application.use_case.evaluation_suite_use_case import (
    EvaluatedCell,
    EvaluationCell,
    EvaluationSuiteUseCase,
)
from colors_of_meaning.application.use_case.retrieval_evaluate_use_case import (
    RetrievalEvaluateUseCase,
)
from colors_of_meaning.domain.model.chance_floor import ChanceFloor
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.service.classifier import Classifier
from colors_of_meaning.domain.service.color_mapper import ColorMapper, QuantizedColorMapper
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from colors_of_meaning.domain.service.retriever import Retriever
from colors_of_meaning.infrastructure.dataset.dataset_registry import (
    create_dataset_repository,
    dataset_name_named,
)
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import (
    SentenceEmbeddingAdapter,
)
from colors_of_meaning.infrastructure.evaluation.color_histogram_classifier import (
    ColorHistogramClassifier,
)
from colors_of_meaning.infrastructure.evaluation.color_histogram_retriever import (
    ColorHistogramRetriever,
)
from colors_of_meaning.infrastructure.evaluation.document_color_classifier import (
    DocumentColorClassifier,
)
from colors_of_meaning.infrastructure.evaluation.document_color_retrieval_core import (
    DocumentColorRetrievalCore,
)
from colors_of_meaning.infrastructure.evaluation.document_color_retriever import (
    DocumentColorRetriever,
)
from colors_of_meaning.infrastructure.evaluation.embedding_retriever import (
    EmbeddingRetriever,
)
from colors_of_meaning.infrastructure.evaluation.hnsw_classifier import HNSWClassifier
from colors_of_meaning.infrastructure.evaluation.sklearn_metrics_calculator import (
    SklearnMetricsCalculator,
)
from colors_of_meaning.infrastructure.evaluation.tfidf_classifier import TFIDFClassifier
from colors_of_meaning.infrastructure.ml.color_mapper_factory import load_color_mapper
from colors_of_meaning.infrastructure.ml.distance_calculator_factory import (
    SINKHORN_SHORTLIST_SIZE,
    create_distance_calculator,
    distance_metric_named,
)
from colors_of_meaning.interface.cli.codebook_loading import load_codebook
from colors_of_meaning.shared.configuration import DEFAULT_CODEBOOK_NAME, DEFAULT_MODEL_PATH
from colors_of_meaning.shared.synesthetic_config import DatasetName, DistanceMetric, MapperType, SynestheticConfig
from colors_of_meaning.shared.correlation_id import current_correlation_id
from colors_of_meaning.interface.cli.entry_point import run_cli
from colors_of_meaning.interface.cli.flag_resolution import ConfigPath, FromConfig, filled, resolve_flags
from colors_of_meaning.interface.cli.reproduce_command import reproduce_command

logger = logging.getLogger(__name__)

SuiteMethod = Literal["color", "document_color", "document_code", "tfidf", "hnsw"]
DEFAULT_DATASETS: List[DatasetName] = ["ag_news", "imdb", "newsgroups"]
DEFAULT_METHODS: List[SuiteMethod] = ["color", "document_color", "document_code", "tfidf", "hnsw"]
_RETRIEVAL_CAPABLE = frozenset({"color", "document_color", "hnsw"})
_DOCUMENT_COLOR_METHODS = frozenset({"document_color", "document_code"})
_COLOUR_METHODS = _DOCUMENT_COLOR_METHODS | {"color"}
_WHOLE_TEXT_METHODS = _DOCUMENT_COLOR_METHODS | {"hnsw"}
_FIXED_DISTANCES = {"document_color": "euclidean", "document_code": "euclidean", "hnsw": "cosine"}
_TIE_RULE = "a distance tie goes to the earlier training document."
_EXACT_RANKING_STATEMENT = (
    "Color rows rank every training document by exact Earth-Mover distance over the colors each document uses; "
    f"{_TIE_RULE}"
)
_HISTOGRAM_RANKING_STATEMENT = (
    f"Color rows rank every training document by {{distance}} distance between the smoothed histograms; {_TIE_RULE}"
)
_SINKHORN_RANKING_STATEMENT = (
    "Color rows rank by entropic (Sinkhorn) Earth-Mover distance only the training documents whose histograms are "
    "among the {shortlist} nearest distinct histograms by exact Earth-Mover distance, so the ranking is "
    f"approximate; {_TIE_RULE}"
)
MethodSentences = Tuple[Tuple[FrozenSet[str], str], ...]
_METHOD_DEFINITIONS: Tuple[MethodSentences, ...] = (
    (
        (
            frozenset({"color"}),
            "Color rows vote for the most common label among the {k} nearest; a label tie goes to the label met first.",
        ),
    ),
    (
        (
            frozenset({"document_color"}),
            "The document_color control embeds the whole text, maps it through the projector to one color and "
            "stores that color as three float32.",
        ),
        (
            frozenset({"document_code"}),
            "The document_code control embeds the whole text, maps it through the projector to one color and "
            "stores that color as its {code_bits}-bit palette code.",
        ),
        (
            _DOCUMENT_COLOR_METHODS,
            "Each control row ranks every training document by Euclidean Lab distance, which between one-color "
            "documents is the Earth-Mover distance. Every training document at or within the k-th nearest "
            "distance (k = {k}) votes and the most common label wins; a label tie goes to the smaller summed "
            "distance, then the lower label.",
        ),
        (
            frozenset({"document_code"}),
            "Because documents that share a code tie, document_code often votes with more than {k}, and it is "
            "classification-only.",
        ),
    ),
    (
        (
            frozenset({"hnsw"}),
            "The hnsw row ranks the full 384-dim whole-text embedding by approximate cosine similarity (HNSW) and "
            "votes for the most common label among the {k} nearest; a label tie goes to the label met first.",
        ),
    ),
    (
        (
            frozenset({"tfidf"}),
            "The tfidf row is logistic regression over a 5,000-term TF-IDF vocabulary, not a vote.",
        ),
    ),
)
_PROJECTOR_CAVEAT = (
    "The projector was trained with labels on whole-text embeddings. Each control row gives it a whole text, as "
    "in training, while the color histogram feeds it sentences. That may favor the controls, as truncation may "
    "favor the histogram."
)
_CHANCE_ACCURACY_DEFINITION = (
    "The chance row is the exact expectation of uniformly random labels, scored as every row is. Macro-F1 is not "
    "computed for chance."
)
_CHANCE_RANKING_DEFINITION = (
    "The chance row is the exact expectation of uniformly random labels and of a uniformly random ranking of "
    "the training documents, scored as every row is. Recall@k means a same-class document in the top k; MRR is "
    "truncated at depth {depth}. Macro-F1 is not computed for chance."
)
_BITS_PHRASES = {
    "color": "{code_bits} bits per sentence code for color",
    "document_color": "three float32 for document_color",
    "document_code": "one {code_bits}-bit code for document_code",
    "hnsw": "384 float32 for hnsw",
    "tfidf": "none for tfidf (n/a)",
}
_COLOR_INDEX_MEMORY = "Color evaluation keeps a dense {bins:,}-bin histogram per training document."
_DOCUMENT_CODE_RETRIEVAL_REASON = (
    "document_code is classification-only because documents that share a palette code tie, so any single "
    "ranking of them is arbitrary; scoring the expectation over tie orders is a follow-up."
)


@dataclass
class EvalSuiteArgs:
    config: str = "configs/agnews_full.yaml"
    datasets: List[DatasetName] = field(default_factory=lambda: list(DEFAULT_DATASETS))
    methods: List[SuiteMethod] = field(default_factory=lambda: list(DEFAULT_METHODS))
    distance: Annotated[FromConfig[DistanceMetric], ConfigPath("distance.metric")] = None
    task: Literal["classification", "both"] = "classification"
    budget: int = 4000
    budgets: Optional[List[int]] = None
    k_values: List[int] = field(default_factory=lambda: [1, 5, 10])
    model_path: str = DEFAULT_MODEL_PATH
    codebook_name: str = DEFAULT_CODEBOOK_NAME
    mapper_type: MapperType = "unconstrained"
    k_neighbors: int = 5
    output_path: str = "reports/eval_results.md"


def _load_colour_components(
    args: EvalSuiteArgs, config: SynestheticConfig
) -> Tuple[Optional[ColorMapper], Optional[ColorCodebook]]:
    if _COLOUR_METHODS.isdisjoint(args.methods):
        return None, None
    return load_color_mapper(args.mapper_type, config, args.model_path), load_codebook(args.codebook_name)


def _loaded(
    color_mapper: Optional[ColorMapper], codebook: Optional[ColorCodebook]
) -> Tuple[ColorMapper, ColorCodebook]:
    if color_mapper is None or codebook is None:
        raise ValueError("A colour method needs the projector and the codebook, and they were not loaded")
    return color_mapper, codebook


def _build_color_components(
    embedding_adapter: SentenceEmbeddingAdapter,
    color_mapper: ColorMapper,
    codebook: ColorCodebook,
    config: SynestheticConfig,
    distance: DistanceMetric,
) -> Tuple[EncodeDocumentUseCase, DistanceCalculator]:
    quantized_mapper = QuantizedColorMapper(color_mapper, codebook)
    encode_use_case = EncodeDocumentUseCase(quantized_mapper)
    distance_calculator = create_distance_calculator(distance, codebook, config.distance)
    return encode_use_case, distance_calculator


def _build_color_classifier(
    embedding_adapter: SentenceEmbeddingAdapter,
    color_mapper: ColorMapper,
    codebook: ColorCodebook,
    config: SynestheticConfig,
    distance: DistanceMetric,
    k_neighbors: int,
) -> ColorHistogramClassifier:
    encode_use_case, distance_calculator = _build_color_components(
        embedding_adapter, color_mapper, codebook, config, distance
    )
    return ColorHistogramClassifier(embedding_adapter, encode_use_case, distance_calculator, k=k_neighbors)


def _build_color_retriever(
    embedding_adapter: SentenceEmbeddingAdapter,
    color_mapper: ColorMapper,
    codebook: ColorCodebook,
    config: SynestheticConfig,
    distance: DistanceMetric,
) -> ColorHistogramRetriever:
    encode_use_case, distance_calculator = _build_color_components(
        embedding_adapter, color_mapper, codebook, config, distance
    )
    return ColorHistogramRetriever(embedding_adapter, encode_use_case, distance_calculator)


def _control_codebook(method: str, codebook: ColorCodebook) -> Optional[ColorCodebook]:
    if method == "document_code":
        return codebook
    return None


def _build_document_color_core(
    method: str,
    embedding_adapter: SentenceEmbeddingAdapter,
    color_mapper: ColorMapper,
    codebook: ColorCodebook,
) -> DocumentColorRetrievalCore:
    return DocumentColorRetrievalCore(embedding_adapter, color_mapper, codebook=_control_codebook(method, codebook))


def _build_classifier(
    cell: EvaluationCell,
    args: EvalSuiteArgs,
    config: SynestheticConfig,
    embedding_adapter: SentenceEmbeddingAdapter,
    color_mapper: Optional[ColorMapper],
    codebook: Optional[ColorCodebook],
) -> Classifier:
    if cell.method == "color":
        return _build_color_classifier(
            embedding_adapter,
            *_loaded(color_mapper, codebook),
            config,
            distance_metric_named(cell.distance),
            args.k_neighbors,
        )
    if cell.method in _DOCUMENT_COLOR_METHODS:
        core = _build_document_color_core(cell.method, embedding_adapter, *_loaded(color_mapper, codebook))
        return DocumentColorClassifier(core, k=args.k_neighbors)
    if cell.method == "tfidf":
        return TFIDFClassifier()
    if cell.method == "hnsw":
        return HNSWClassifier(embedding_adapter, k=args.k_neighbors)
    raise ValueError(f"Unknown method: {cell.method}")


def _build_retriever(
    cell: EvaluationCell,
    args: EvalSuiteArgs,
    config: SynestheticConfig,
    embedding_adapter: SentenceEmbeddingAdapter,
    color_mapper: Optional[ColorMapper],
    codebook: Optional[ColorCodebook],
) -> Retriever:
    if cell.method == "color":
        return _build_color_retriever(
            embedding_adapter, *_loaded(color_mapper, codebook), config, distance_metric_named(cell.distance)
        )
    if cell.method == "document_color":
        return DocumentColorRetriever(
            _build_document_color_core(cell.method, embedding_adapter, *_loaded(color_mapper, codebook))
        )
    if cell.method == "hnsw":
        return EmbeddingRetriever(embedding_adapter)
    raise ValueError(f"Retrieval not supported for method: {cell.method}")


def _build_evaluate_use_case_factory(
    args: EvalSuiteArgs,
    config: SynestheticConfig,
    embedding_adapter: SentenceEmbeddingAdapter,
    color_mapper: Optional[ColorMapper],
    codebook: Optional[ColorCodebook],
) -> Callable[[EvaluationCell], EvaluateUseCase]:
    def build(cell: EvaluationCell) -> EvaluateUseCase:
        dataset_repository = create_dataset_repository(dataset_name_named(cell.dataset))
        classifier = _build_classifier(cell, args, config, embedding_adapter, color_mapper, codebook)
        return EvaluateUseCase(
            classifier,
            SklearnMetricsCalculator(),
            dataset_repository,
            train_split=config.dataset.train_split,
            test_split=config.dataset.test_split,
        )

    return build


def _build_retrieval_use_case_factory(
    args: EvalSuiteArgs,
    config: SynestheticConfig,
    embedding_adapter: SentenceEmbeddingAdapter,
    color_mapper: Optional[ColorMapper],
    codebook: Optional[ColorCodebook],
) -> Callable[[EvaluationCell], RetrievalEvaluateUseCase]:
    def build(cell: EvaluationCell) -> RetrievalEvaluateUseCase:
        dataset_repository = create_dataset_repository(dataset_name_named(cell.dataset))
        retriever = _build_retriever(cell, args, config, embedding_adapter, color_mapper, codebook)
        return RetrievalEvaluateUseCase(
            retriever,
            SklearnMetricsCalculator(),
            dataset_repository,
            args.k_values,
            train_split=config.dataset.train_split,
            test_split=config.dataset.test_split,
        )

    return build


def _cell_budgets(args: EvalSuiteArgs) -> List[int]:
    if args.budgets is None:
        return [args.budget for _ in args.datasets]
    if len(args.budgets) != len(args.datasets):
        raise ValueError("budgets must provide one budget per dataset")
    return list(args.budgets)


def _build_cell(dataset_name: str, budget: int, method: str, distance: str) -> EvaluationCell:
    return EvaluationCell(
        dataset=dataset_name,
        method=method,
        distance=distance,
        budget=budget,
        supports_retrieval=method in _RETRIEVAL_CAPABLE,
    )


def _build_cells(args: EvalSuiteArgs) -> List[EvaluationCell]:
    budgets = _cell_budgets(args)
    return [
        _build_cell(dataset_name, budget, method, filled(args.distance))
        for dataset_name, budget in zip(args.datasets, budgets, strict=True)
        for method in args.methods
    ]


def _chance_floors(args: EvalSuiteArgs, config: SynestheticConfig) -> Dict[str, ChanceFloor]:
    return {
        dataset_name: ChanceFloorUseCase(
            create_dataset_repository(dataset_name),
            train_split=config.dataset.train_split,
            test_split=config.dataset.test_split,
        ).execute(k_values=args.k_values, max_samples=budget, seed=config.training.seed)
        for dataset_name, budget in zip(args.datasets, _cell_budgets(args), strict=True)
    }


def _retrieval_reported(evaluated_cells: Sequence[EvaluatedCell]) -> bool:
    return any(
        evaluated.retrieval is not None or evaluated.retrieval_skip_reason is not None for evaluated in evaluated_cells
    )


def _result_columns(retrieval_reported: bool) -> List[str]:
    columns = ["dataset", "method", "distance", "budget", "accuracy", "macro_f1", "bits/doc"]
    if retrieval_reported:
        columns += ["mrr", "recall@k"]
    return columns + ["seconds"]


def _result_rows(evaluated_cells: Sequence[EvaluatedCell], chance_floors: Dict[str, ChanceFloor]) -> List[str]:
    retrieval_reported = _retrieval_reported(evaluated_cells)
    columns = _result_columns(retrieval_reported)
    rows = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for dataset_name in _datasets_in_order(evaluated_cells):
        rows += _dataset_rows(dataset_name, evaluated_cells, chance_floors, retrieval_reported)
    return rows


def _datasets_in_order(evaluated_cells: Sequence[EvaluatedCell]) -> List[str]:
    return list(dict.fromkeys(evaluated.cell.dataset for evaluated in evaluated_cells))


def _dataset_rows(
    dataset_name: str,
    evaluated_cells: Sequence[EvaluatedCell],
    chance_floors: Dict[str, ChanceFloor],
    retrieval_reported: bool,
) -> List[str]:
    dataset_cells = [evaluated for evaluated in evaluated_cells if evaluated.cell.dataset == dataset_name]
    rows = [_result_row(evaluated, retrieval_reported) for evaluated in dataset_cells]
    if dataset_name in chance_floors:
        rows.append(
            _chance_row(dataset_name, dataset_cells[0].cell.budget, chance_floors[dataset_name], retrieval_reported)
        )
    return rows


def _format_budget(budget: Optional[int]) -> str:
    return "full" if budget is None else str(budget)


def _chance_row(dataset_name: str, budget: Optional[int], floor: ChanceFloor, retrieval_reported: bool) -> str:
    values = [dataset_name, "chance", "n/a", _format_budget(budget), f"{floor.accuracy:.4f}", "n/a", "n/a"]
    if retrieval_reported:
        values += [f"{floor.mrr:.4f}", _format_recall(floor.recall_at_k)]
    values.append("n/a")
    return "| " + " | ".join(values) + " |"


def _format_recall(recall_at_k: Dict[int, float]) -> str:
    if not recall_at_k:
        return "n/a"
    return " ".join(f"{k}:{value:.4f}" for k, value in sorted(recall_at_k.items()))


def _retrieval_cells(evaluated: EvaluatedCell) -> Tuple[str, str]:
    if evaluated.retrieval is None:
        return "n/a", "n/a"
    return f"{evaluated.retrieval.mrr:.4f}", _format_recall(evaluated.retrieval.recall_at_k)


def _reported_distance(cell: EvaluationCell) -> str:
    if cell.method == "color":
        return cell.distance
    return _FIXED_DISTANCES.get(cell.method, "n/a")


def _format_bits(bits: Optional[float]) -> str:
    if bits is None:
        return "n/a"
    if float(bits).is_integer():
        return f"{bits:.0f}"
    return f"{bits:.1f}"


def _result_row(evaluated: EvaluatedCell, retrieval_reported: bool = False) -> str:
    cell = evaluated.cell
    result = evaluated.result
    values = [
        cell.dataset,
        cell.method,
        _reported_distance(cell),
        _format_budget(cell.budget),
        f"{result.accuracy:.4f}",
        f"{result.macro_f1:.4f}",
        _format_bits(result.representation_bits_per_document),
    ]
    if retrieval_reported:
        values += list(_retrieval_cells(evaluated))
    values.append(f"{evaluated.seconds:.1f}")
    return "| " + " | ".join(values) + " |"


def _provenance_line() -> str:
    import numpy
    import ot  # type: ignore
    import scipy  # type: ignore

    return f"Library versions: numpy {numpy.__version__}, scipy {scipy.__version__}, POT {ot.__version__}."


def _results_note(methods: Sequence[str], retrieval_reported: bool, chance_floors: Dict[str, ChanceFloor]) -> str:
    return " ".join(filter(None, [_metrics_note(methods, retrieval_reported), _majority_class_note(chance_floors)]))


def _metrics_note(methods: Sequence[str], retrieval_reported: bool) -> str:
    if not retrieval_reported:
        return (
            "Classification metrics only. Retrieval quality (label-based MRR and recall@k) is measured separately "
            "via `eval --task retrieval` and is not reported as a constant here."
        )
    return " ".join([_retrieval_capable_sentence(methods), *_classification_only_sentences(_unranked(methods))])


def _retrieval_capable_sentence(methods: Sequence[str]) -> str:
    ranked = [method for method in methods if method in _RETRIEVAL_CAPABLE]
    if not ranked:
        return "Classification metrics for every method; no method run here supports retrieval."
    return (
        "Classification metrics for every method; label-based MRR and recall@k for the retrieval-capable methods "
        f"({', '.join(ranked)})."
    )


def _unranked(methods: Sequence[str]) -> List[str]:
    return [method for method in methods if method not in _RETRIEVAL_CAPABLE]


def _classification_only_sentences(unranked: List[str]) -> List[str]:
    if not unranked:
        return []
    skipped = (
        f"Retrieval cells are skipped and shown as n/a for the classification-only methods ({', '.join(unranked)})."
    )
    return [skipped, *([_DOCUMENT_CODE_RETRIEVAL_REASON] if "document_code" in unranked else [])]


def _majority_class_note(chance_floors: Dict[str, ChanceFloor]) -> str:
    if not chance_floors:
        return ""
    accuracies = ", ".join(
        f"{dataset_name} {floor.majority_class_accuracy:.4f}" for dataset_name, floor in chance_floors.items()
    )
    return f"Always guessing the most frequent training label scores {accuracies}."


def _sinkhorn_search_depths(args: EvalSuiteArgs) -> str:
    classification_depth = max(args.k_neighbors, SINKHORN_SHORTLIST_SIZE)
    retrieval_depth = max(max(args.k_values), SINKHORN_SHORTLIST_SIZE)
    if args.task != "both" or retrieval_depth == classification_depth:
        return f"{classification_depth}"
    return f"{classification_depth} ({retrieval_depth} in retrieval)"


def _ranking_statement(args: EvalSuiteArgs) -> str:
    distance = filled(args.distance)
    if distance == "wasserstein":
        return _EXACT_RANKING_STATEMENT
    if distance == "sinkhorn":
        return _SINKHORN_RANKING_STATEMENT.format(shortlist=_sinkhorn_search_depths(args))
    return _HISTOGRAM_RANKING_STATEMENT.format(distance=distance)


def _color_ranking_lines(args: EvalSuiteArgs, palette_size: Optional[int]) -> List[str]:
    if palette_size is None or "color" not in args.methods:
        return []
    return [_ranking_statement(args)]


def _code_bits(palette_size: Optional[int]) -> str:
    return _format_bits(None if palette_size is None else math.log2(palette_size))


def _owned_sentences(sentences: MethodSentences, methods: AbstractSet[str], facts: Dict[str, object]) -> str:
    return " ".join(sentence.format(**facts) for owners, sentence in sentences if owners & methods)


def _method_definition_lines(args: EvalSuiteArgs, palette_size: Optional[int]) -> List[str]:
    facts: Dict[str, object] = {"k": args.k_neighbors, "code_bits": _code_bits(palette_size)}
    paragraphs = [_owned_sentences(sentences, set(args.methods), facts) for sentences in _METHOD_DEFINITIONS]
    return [paragraph for paragraph in paragraphs if paragraph]


def _confound_lines(methods: Sequence[str]) -> List[str]:
    whole_text = [method for method in methods if method in _WHOLE_TEXT_METHODS]
    if "color" not in methods or not whole_text:
        return []
    truncation = (
        f"Each whole-text row ({', '.join(whole_text)}) sees at most 256 word-pieces of its document, while the "
        "color histogram sees every sentence."
    )
    return [" ".join([truncation, *_projector_caveats(methods)])]


def _projector_caveats(methods: Sequence[str]) -> List[str]:
    return [_PROJECTOR_CAVEAT] if _DOCUMENT_COLOR_METHODS & set(methods) else []


def _chance_definition_lines(args: EvalSuiteArgs, chance_reported: bool, retrieval_reported: bool) -> List[str]:
    if not chance_reported:
        return []
    if retrieval_reported:
        return [_CHANCE_RANKING_DEFINITION.format(depth=max(args.k_values))]
    return [_CHANCE_ACCURACY_DEFINITION]


def _bits_definition(methods: Sequence[str], palette_size: Optional[int]) -> str:
    code_bits = _code_bits(palette_size)
    phrases = ", ".join(
        _BITS_PHRASES[method].format(code_bits=code_bits) for method in methods if method in _BITS_PHRASES
    )
    definition = (
        "The bits/doc column is the size of the representation each method compares per training document, not "
        f"the memory of its evaluation index: {phrases}."
    )
    return " ".join([definition, *_color_index_memory(methods, palette_size)])


def _color_index_memory(methods: Sequence[str], palette_size: Optional[int]) -> List[str]:
    if palette_size is None or "color" not in methods:
        return []
    return [_COLOR_INDEX_MEMORY.format(bins=palette_size)]


def _evidence_statement(methods: Sequence[str], chance_reported: bool) -> str:
    chance = ", plus a chance row per dataset" if chance_reported else ""
    return (
        f"Committed evidence for the methods {', '.join(methods)}{chance}, at a matched sample budget and split. "
        "Every row is produced by the command below."
    )


def _definition_lines(
    args: EvalSuiteArgs, palette_size: Optional[int], chance_reported: bool, retrieval_reported: bool
) -> List[str]:
    return [
        *_color_ranking_lines(args, palette_size),
        *_method_definition_lines(args, palette_size),
        *_confound_lines(args.methods),
        *_chance_definition_lines(args, chance_reported, retrieval_reported),
        _bits_definition(args.methods, palette_size),
    ]


def _report_lines(
    evaluated_cells: Sequence[EvaluatedCell],
    args: EvalSuiteArgs,
    chance_floors: Dict[str, ChanceFloor],
    palette_size: Optional[int],
) -> List[str]:
    command = reproduce_command("eval_suite", args)
    chance_reported = bool(chance_floors)
    retrieval_reported = _retrieval_reported(evaluated_cells)
    return [
        "# Scaled, multi-dataset, matched-budget evaluation",
        "",
        _evidence_statement(args.methods, chance_reported),
        "",
        *_paragraphs(_definition_lines(args, palette_size, chance_reported, retrieval_reported)),
        _provenance_line(),
        "",
        "## Results",
        "",
        _results_note(args.methods, retrieval_reported, chance_floors),
        "",
        *_result_rows(evaluated_cells, chance_floors),
        "",
        "## Reproduce",
        "",
        "```bash",
        command,
        "```",
        "",
    ]


def _paragraphs(lines: List[str]) -> List[str]:
    return [part for line in lines for part in (line, "")]


def _write_report(
    output_path: str,
    evaluated_cells: Sequence[EvaluatedCell],
    args: EvalSuiteArgs,
    chance_floors: Dict[str, ChanceFloor],
    palette_size: Optional[int],
) -> None:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = _report_lines(evaluated_cells, args, chance_floors, palette_size)
    destination.write_text("\n".join(lines), encoding="utf-8")


def _print_table(evaluated_cells: Sequence[EvaluatedCell], chance_floors: Dict[str, ChanceFloor]) -> None:
    print("\n=== Scaled Evaluation Results ===")
    for line in _result_rows(evaluated_cells, chance_floors):
        print(line)


def _log_startup(args: EvalSuiteArgs, config: SynestheticConfig) -> None:
    logger.info(
        "Starting scaled evaluation suite",
        extra={
            "correlation_id": current_correlation_id(),
            "datasets": args.datasets,
            "methods": args.methods,
            "task": args.task,
            "distance": args.distance,
            "budget": args.budget,
            "seed": config.training.seed,
        },
    )


def _build_retrieval_factory_when_requested(
    args: EvalSuiteArgs,
    config: SynestheticConfig,
    embedding_adapter: SentenceEmbeddingAdapter,
    color_mapper: Optional[ColorMapper],
    codebook: Optional[ColorCodebook],
) -> Optional[Callable[[EvaluationCell], RetrievalEvaluateUseCase]]:
    if args.task != "both":
        return None
    return _build_retrieval_use_case_factory(args, config, embedding_adapter, color_mapper, codebook)


def main(args: EvalSuiteArgs) -> None:
    run = resolve_flags(args, SynestheticConfig.from_yaml(args.config))
    _evaluate_suite(run.args, run.config)


def _evaluate_suite(args: EvalSuiteArgs, config: SynestheticConfig) -> None:
    embedding_adapter = SentenceEmbeddingAdapter()
    color_mapper, codebook = _load_colour_components(args, config)
    _log_startup(args, config)
    factory = _build_evaluate_use_case_factory(args, config, embedding_adapter, color_mapper, codebook)
    retrieval_factory = _build_retrieval_factory_when_requested(args, config, embedding_adapter, color_mapper, codebook)
    suite = EvaluationSuiteUseCase(factory, seed=config.training.seed, retrieval_use_case_factory=retrieval_factory)
    evaluated_cells = suite.execute(_build_cells(args))
    chance_floors = _chance_floors(args, config)
    _print_table(evaluated_cells, chance_floors)
    _write_report(
        args.output_path, evaluated_cells, args, chance_floors, None if codebook is None else codebook.num_bins
    )


if __name__ == "__main__":
    run_cli(main, EvalSuiteArgs)
