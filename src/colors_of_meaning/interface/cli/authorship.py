import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Callable, Dict, FrozenSet, List, Literal, Optional, Sequence, Set, Tuple

from colors_of_meaning.application.use_case.authorship_report_use_case import (
    AuthorshipReportUseCase,
)
from colors_of_meaning.application.use_case.encode_document_use_case import (
    EncodeDocumentUseCase,
)
from colors_of_meaning.application.use_case.evaluate_use_case import EvaluateUseCase
from colors_of_meaning.domain.model.authorship_report import (
    AuthorshipCorpus,
    AuthorshipReport,
    AuthorshipScalingPoint,
)
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository
from colors_of_meaning.domain.service.classifier import Classifier
from colors_of_meaning.domain.service.color_mapper import ColorMapper, QuantizedColorMapper
from colors_of_meaning.infrastructure.dataset.dataset_registry import (
    DocumentCorpus,
    DocumentCorpusOptions,
    create_document_corpus,
)
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import (
    SentenceEmbeddingAdapter,
)
from colors_of_meaning.infrastructure.evaluation.color_histogram_classifier import (
    ColorHistogramClassifier,
)
from colors_of_meaning.infrastructure.evaluation.document_color_classifier import (
    DocumentColorClassifier,
)
from colors_of_meaning.infrastructure.evaluation.document_color_retrieval_core import (
    DocumentColorRetrievalCore,
)
from colors_of_meaning.infrastructure.evaluation.hnsw_classifier import HNSWClassifier
from colors_of_meaning.infrastructure.evaluation.sklearn_metrics_calculator import (
    SklearnMetricsCalculator,
)
from colors_of_meaning.infrastructure.evaluation.tfidf_classifier import TFIDFClassifier
from colors_of_meaning.infrastructure.ml.authorship_scaling_sweep import (
    AuthorshipScalingSweep,
)
from colors_of_meaning.infrastructure.ml.color_mapper_factory import load_color_mapper
from colors_of_meaning.infrastructure.ml.distance_calculator_factory import (
    SINKHORN_SHORTLIST_SIZE,
    create_distance_calculator,
)
from colors_of_meaning.infrastructure.persistence.json_authorship_scaling_repository import (
    JsonAuthorshipScalingRepository,
)
from colors_of_meaning.interface.cli.codebook_loading import load_codebook
from colors_of_meaning.interface.cli.visualize_documents import VisualizeDocumentsArgs
from colors_of_meaning.shared.synesthetic_config import DistanceMetric, MapperType, SynestheticConfig
from colors_of_meaning.shared.correlation_id import current_correlation_id
from colors_of_meaning.interface.cli.entry_point import run_cli
from colors_of_meaning.interface.cli.flag_resolution import ConfigPath, FromConfig, filled, resolve_flags
from colors_of_meaning.interface.cli.reproduce_command import reproduce_command

logger = logging.getLogger(__name__)

DEFAULT_METHODS = ["color", "document_color", "document_code", "tfidf", "hnsw"]
EXECUTION_ONLY_FIELDS = ("scaling_workers", "refresh_scaling")
_HELD_OUT_WORKS_SPLIT = "test"
_DOCUMENT_COLOR_METHODS = frozenset({"document_color", "document_code"})
_WHOLE_TEXT_METHODS = _DOCUMENT_COLOR_METHODS | {"hnsw"}
_PROJECTOR_METHODS = _DOCUMENT_COLOR_METHODS | {"color"}
MethodSentences = Tuple[Tuple[FrozenSet[str], str], ...]
_HELD_OUT_DEFINITIONS: Tuple[MethodSentences, ...] = (
    (
        (
            frozenset({"color"}),
            "{ranking} It votes for the most common author among the {k} nearest, a tie going to the author met first.",
        ),
    ),
    (
        (
            frozenset({"document_color"}),
            "The document_color control embeds each whole paragraph, maps it through the projector to one colour "
            "and stores that colour as three float32.",
        ),
        (
            frozenset({"document_code"}),
            "The document_code control embeds each whole paragraph, maps it through the projector to one colour "
            "and stores that colour as its {code_bits}-bit palette code.",
        ),
        (
            _DOCUMENT_COLOR_METHODS,
            "Each control row ranks every training paragraph by Euclidean Lab distance, which between one-colour "
            "paragraphs is the Earth-Mover distance. Every training paragraph at or within the k-th nearest "
            "distance (k = {k}) votes and the most common author wins; a tie goes to the smaller summed distance, "
            "then the lower label.",
        ),
        (
            frozenset({"document_code"}),
            "Because paragraphs that share a code tie, document_code often votes with more than {k}.",
        ),
    ),
    (
        (
            frozenset({"hnsw"}),
            "The hnsw row ranks the full 384-dim whole-paragraph embedding by approximate cosine similarity (HNSW) "
            "and votes for the most common author among the {k} nearest, a tie going to the author met first.",
        ),
        (
            frozenset({"tfidf"}),
            "The tfidf row is logistic regression over a 5,000-term TF-IDF vocabulary, not a vote.",
        ),
    ),
)
_CONTROLS_CAVEAT = (
    ". Each control row gives it a whole paragraph, as in training, while the colour histogram feeds it sentences; "
    "that may favour the controls, as truncation may favour the histogram"
)
_CODE_ROW_METHODS = frozenset({"color", "document_code"})
_BITS_PHRASES = {
    "color": "{code_bits} bits per sentence code for colour",
    "document_color": "three float32 for document_color",
    "document_code": "one {code_bits}-bit code for document_code",
    "hnsw": "384 float32 for hnsw",
    "tfidf": "none for tfidf (—)",
}


@dataclass
class AuthorshipArgs:
    config: str = "configs/documents.yaml"
    model_path: str = "artifacts/models/projector_documents_valsel.pth"
    codebook_name: str = "codebook_documents_valsel"
    mapper_type: MapperType = "supervised"
    documents_dir: str = "./documents"
    min_paragraph_chars: int = 200
    paragraphs_per_work: Annotated[FromConfig[int], ConfigPath("dataset.paragraphs_per_work")] = None
    split_strategy: Literal["work", "paragraph"] = "work"
    validation_fraction: float = 0.2
    test_fraction: float = 0.2
    distance: Annotated[FromConfig[DistanceMetric], ConfigPath("distance.metric")] = None
    k_neighbors: int = 5
    methods: List[str] = field(default_factory=lambda: list(DEFAULT_METHODS))
    refresh_scaling: bool = False
    scaling_seeds: int = 8
    scaling_caps: List[int] = field(default_factory=lambda: [60, 150, 300])
    scaling_scratch_dir: str = "artifacts/scaling_sweep"
    scaling_workers: int = 1
    scaling_manifest: str = "reports/data/authorship_scaling.json"
    output_path: str = "reports/documents_authorship.md"


def _document_corpus_options(args: AuthorshipArgs, config: SynestheticConfig) -> DocumentCorpusOptions:
    return DocumentCorpusOptions(
        documents_dir=args.documents_dir,
        min_paragraph_chars=args.min_paragraph_chars,
        paragraphs_per_work=config.dataset.paragraphs_per_work,
        split_strategy=args.split_strategy,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
    )


def _split_count(adapter: DocumentCorpus, split: str, seed: int) -> int:
    return len(adapter.get_samples(split=split, seed=seed))


def _corpus_summary(adapter: DocumentCorpus, seed: int) -> AuthorshipCorpus:
    split_counts = [(split, _split_count(adapter, split, seed)) for split in ("train", "validation", "test")]
    return AuthorshipCorpus(
        authors_works=adapter.works_per_author(),
        split_counts=split_counts,
        test_works_per_author=adapter.test_works_per_author(),
    )


def _build_color_mapper(args: AuthorshipArgs, config: SynestheticConfig) -> ColorMapper:
    color_mapper = load_color_mapper(args.mapper_type, config, args.model_path)
    return color_mapper


def _build_color_classifier(
    args: AuthorshipArgs,
    config: SynestheticConfig,
    embedding_adapter: SentenceEmbeddingAdapter,
    color_mapper: ColorMapper,
    codebook: ColorCodebook,
) -> ColorHistogramClassifier:
    encode_use_case = EncodeDocumentUseCase(QuantizedColorMapper(color_mapper, codebook))
    distance_calculator = create_distance_calculator(config.distance.metric, codebook, config.distance)
    return ColorHistogramClassifier(embedding_adapter, encode_use_case, distance_calculator, k=args.k_neighbors)


def _control_codebook(method: str, codebook: ColorCodebook) -> Optional[ColorCodebook]:
    if method == "document_code":
        return codebook
    return None


def _build_document_color_classifier(
    method: str,
    args: AuthorshipArgs,
    embedding_adapter: SentenceEmbeddingAdapter,
    color_mapper: ColorMapper,
    codebook: ColorCodebook,
) -> DocumentColorClassifier:
    core = DocumentColorRetrievalCore(embedding_adapter, color_mapper, codebook=_control_codebook(method, codebook))
    return DocumentColorClassifier(core, k=args.k_neighbors)


def _build_classifier(
    method: str,
    args: AuthorshipArgs,
    config: SynestheticConfig,
    embedding_adapter: SentenceEmbeddingAdapter,
    color_mapper: ColorMapper,
    codebook: ColorCodebook,
) -> Classifier:
    if method == "color":
        return _build_color_classifier(args, config, embedding_adapter, color_mapper, codebook)
    if method in _DOCUMENT_COLOR_METHODS:
        return _build_document_color_classifier(method, args, embedding_adapter, color_mapper, codebook)
    if method == "tfidf":
        return TFIDFClassifier()
    if method == "hnsw":
        return HNSWClassifier(embedding_adapter, k=args.k_neighbors)
    raise ValueError(f"Unknown method: {method}")


def _build_evaluate_factory(
    args: AuthorshipArgs,
    config: SynestheticConfig,
    reference_adapter: DatasetRepository,
    embedding_adapter: SentenceEmbeddingAdapter,
    color_mapper: ColorMapper,
    codebook: ColorCodebook,
) -> Callable[[str], EvaluateUseCase]:
    def build(method: str) -> EvaluateUseCase:
        classifier = _build_classifier(method, args, config, embedding_adapter, color_mapper, codebook)
        return EvaluateUseCase(
            classifier,
            SklearnMetricsCalculator(),
            reference_adapter,
            train_split=config.dataset.train_split,
            test_split=config.dataset.test_split,
        )

    return build


def _build_scaling_sweep(
    args: AuthorshipArgs,
    config: SynestheticConfig,
    reference_adapter: DatasetRepository,
    embedding_adapter: SentenceEmbeddingAdapter,
) -> Callable[[], List[AuthorshipScalingPoint]]:
    sweep = AuthorshipScalingSweep(
        config=config,
        reference_adapter=reference_adapter,
        embedding_adapter=embedding_adapter,
        documents_dir=args.documents_dir,
        min_paragraph_chars=args.min_paragraph_chars,
        split_strategy=args.split_strategy,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        metric=config.distance.metric,
        distance_config=config.distance,
        train_split=config.dataset.train_split,
        test_split=config.dataset.test_split,
        k_neighbors=args.k_neighbors,
        caps=args.scaling_caps,
        seeds=args.scaling_seeds,
        scratch_dir=args.scaling_scratch_dir,
        scaling_workers=args.scaling_workers,
    )
    return sweep.run


def _format_bits(bits: Optional[float]) -> str:
    if bits is None:
        return "—"
    if float(bits).is_integer():
        return f"{bits:.0f}"
    return f"{bits:.1f}"


def _authors_works_rows(corpus: AuthorshipCorpus) -> List[str]:
    rows = ["| author | works |", "|---|---|"]
    for author, works in corpus.authors_works:
        rows.append(f"| {author} | {works} |")
    return rows


def _split_rows(corpus: AuthorshipCorpus) -> List[str]:
    rows = ["| split | paragraphs |", "|---|---|"]
    for split, count in corpus.split_counts:
        rows.append(f"| {split} | {count} |")
    return rows


def _held_out_rows(report: AuthorshipReport) -> List[str]:
    rows = ["| method | bits/doc | test accuracy | macro-F1 |", "|---|---|---|---|"]
    for row in report.held_out:
        bits = _format_bits(row.representation_bits_per_document)
        rows.append(f"| {row.method} | {bits} | {row.accuracy:.4f} | {row.macro_f1:.4f} |")
    rows.append(f"| chance | — | {report.chance:.4f} | — |")
    return rows


def _scaling_rows(report: AuthorshipReport) -> List[str]:
    rows = ["| paragraphs_per_work | train paragraphs | test accuracy (mean ± std) | × chance |", "|---|---|---|---|"]
    for point in report.scaling:
        rows.append(
            f"| {point.paragraphs_per_work} | {point.train_paragraphs} | "
            f"{point.mean_accuracy:.3f} ± {point.std_accuracy:.3f} | {point.times_chance(report.chance):.2f}× |"
        )
    return rows


def _provenance_line() -> str:
    import numpy
    import sklearn  # type: ignore

    return f"Library versions: numpy {numpy.__version__}, scikit-learn {sklearn.__version__}."


def _reproduce_command(args: AuthorshipArgs) -> str:
    return reproduce_command("authorship", args, execution_only=EXECUTION_ONLY_FIELDS)


def _figures_args(args: AuthorshipArgs) -> VisualizeDocumentsArgs:
    figures = VisualizeDocumentsArgs(
        config=args.config,
        model_path=args.model_path,
        codebook_name=args.codebook_name,
        mapper_type=args.mapper_type,
        documents_dir=args.documents_dir,
    )
    return resolve_flags(figures, SynestheticConfig.from_yaml(args.config)).args


def _visualize_command(args: AuthorshipArgs) -> str:
    return reproduce_command("visualize_documents", _figures_args(args))


def _figures_section(args: AuthorshipArgs) -> List[str]:
    return [
        "## The texts as colours",
        "",
        f"A seeded sample of up to {VisualizeDocumentsArgs.max_figure_samples:,} paragraphs from the "
        f"{VisualizeDocumentsArgs.figure_split} split at the `paragraphs_per_work` cap set in `{args.config}`,",
        "each encoded to a colour distribution by the trained projector and projected to 2-D with t-SNE, one",
        "point per paragraph. Points are coloured by author from a ten-colour palette, so when there are more",
        "than ten authors several share a colour. t-SNE keeps local neighbourhoods, not the distances between",
        "groups, so the picture shows the encoding rather than evidence of author clusters:",
        "",
        "![Document colour t-SNE](figures/documents_color_tsne.png)",
        "",
        "Per-author colour signatures (the dominant palette colours for each author):",
        "",
        "![Document colour signatures](figures/documents_color_signatures.png)",
        "",
        "### A4 colour image per book",
        "",
        "Each work is rendered as an A4 colours-of-meaning sheet — horizontal bands of the book's palette",
        "colours, sized by how often the projector maps the book's sentences to each colour (the `signature`",
        "layout over the book's leading paragraphs). The contact sheet below tiles all of them, ordered by",
        "author, so an author's works sit together (the per-book sheets are the `figures/a4/`",
        "`<author>__<work>.png` files):",
        "",
        "![Per-book A4 colour signatures](figures/documents_a4_gallery.png)",
        "",
        "These figures regenerate deterministically (byte-identical across runs) with:",
        "",
        "```bash",
        _visualize_command(args),
        "```",
        "",
        "### Lossless A4 colour-barcode representation",
        "",
        "The signatures above are a *lossy, semantic* rendering. Separately, the lossless codec",
        "(`encode_lossless` / `decode_lossless`) stores each book's **exact** text as printable A4",
        "colour-barcode page(s) that decode back byte-for-byte. Those barcode images are dense data and",
        "are **not** committed — they are git-ignored, regenerable local artifacts.",
        "",
    ]


_DISTANCE_NAMES: Dict[str, str] = {
    "wasserstein": "exact Earth-Mover",
    "sinkhorn": "Sinkhorn",
    "jensen_shannon": "Jensen-Shannon",
    "cosine": "cosine",
}


_PARAGRAPH_TIE_RULE = "a distance tie goes to the earlier training paragraph."


def _colour_ranking(distance: str, k: int) -> str:
    if distance == "wasserstein":
        return (
            "The colour row ranks every training paragraph by exact Earth-Mover distance over the colours each "
            f"paragraph uses; {_PARAGRAPH_TIE_RULE}"
        )
    if distance == "sinkhorn":
        return (
            "The colour row ranks by entropic (Sinkhorn) Earth-Mover distance only the training paragraphs whose "
            f"histograms are among the {max(k, SINKHORN_SHORTLIST_SIZE)} nearest distinct histograms by exact "
            f"Earth-Mover distance, so the ranking is approximate; {_PARAGRAPH_TIE_RULE}"
        )
    return (
        f"The colour row ranks every training paragraph by {distance} distance between the smoothed histograms; "
        f"{_PARAGRAPH_TIE_RULE}"
    )


def _test_paragraphs(corpus: AuthorshipCorpus, test_split: str) -> int:
    return dict(corpus.split_counts).get(test_split, 0)


def _evaluates_one_held_out_work_per_author(corpus: AuthorshipCorpus, test_split: str) -> bool:
    return test_split == _HELD_OUT_WORKS_SPLIT and corpus.holds_out_one_work_per_author()


def _code_bits(palette_size: int) -> str:
    return _format_bits(math.log2(palette_size))


def _owned_sentences(sentences: MethodSentences, methods: Set[str], facts: Dict[str, object]) -> str:
    return " ".join(sentence.format(**facts) for owners, sentence in sentences if owners & methods)


def _truncation_sentences(methods: Sequence[str]) -> List[str]:
    whole_text = [method for method in methods if method in _WHOLE_TEXT_METHODS]
    if "color" not in methods or not whole_text:
        return []
    return [
        f"Each whole-text row ({', '.join(whole_text)}) sees at most 256 word-pieces of its paragraph, while the "
        "colour histogram sees every sentence."
    ]


def _projector_sentences(methods: Set[str], code_bits: str) -> List[str]:
    if not methods & _PROJECTOR_METHODS:
        return []
    return [
        f"The projector was trained with author labels on whole-paragraph embeddings{_controls_caveat(methods)}.",
        "Its checkpoint was selected on one-code-per-paragraph validation accuracy, a noisy selection, and every "
        "reference paragraph was in its training set.",
        *_checkpoint_split(methods, code_bits),
    ]


def _controls_caveat(methods: Set[str]) -> str:
    return _CONTROLS_CAVEAT if "color" in methods and methods & _DOCUMENT_COLOR_METHODS else ""


def _checkpoint_split(methods: Set[str], code_bits: str) -> List[str]:
    if "hnsw" not in methods or not methods & _CODE_ROW_METHODS:
        return []
    return [
        "The split between the full-embedding and colour rows is therefore measured for this checkpoint only, not "
        f"as a general cost of {code_bits}-bit colour."
    ]


def _projector_kind(args: AuthorshipArgs) -> List[str]:
    if not set(args.methods) & _PROJECTOR_METHODS:
        return []
    if args.mapper_type == "supervised":
        return ["The colour rows use a supervised author-contrastive projector."]
    return [f"The colour rows use the `{args.mapper_type}` projector."]


def _test_set_sentence(corpus: AuthorshipCorpus, test_split: str) -> str:
    paragraphs = _test_paragraphs(corpus, test_split)
    scope = (
        f"{corpus.author_count()} works, one per author ({paragraphs:,} paragraphs)"
        if _evaluates_one_held_out_work_per_author(corpus, test_split)
        else f"{paragraphs:,} paragraphs from {corpus.author_count()} authors"
    )
    return f"The test set is {scope}, so a difference of a few points between rows is within its noise."


def _bits_definition(methods: Sequence[str], palette_size: int) -> str:
    code_bits = _code_bits(palette_size)
    phrases = ", ".join(
        _BITS_PHRASES[method].format(code_bits=code_bits) for method in methods if method in _BITS_PHRASES
    )
    definition = (
        "The bits/doc column is the size of the representation each method compares per training paragraph, not "
        f"the memory of its evaluation index: {phrases}."
    )
    return " ".join([definition, *_colour_index_memory(methods, palette_size)])


def _colour_index_memory(methods: Sequence[str], palette_size: int) -> List[str]:
    return (
        [f"Colour evaluation keeps a dense {palette_size:,}-bin histogram per training paragraph."]
        if "color" in methods
        else []
    )


def _held_out_definitions(
    args: AuthorshipArgs, corpus: AuthorshipCorpus, palette_size: int, test_split: str
) -> List[str]:
    methods = set(args.methods)
    code_bits = _code_bits(palette_size)
    facts: Dict[str, object] = {
        "k": args.k_neighbors,
        "bins": palette_size,
        "code_bits": code_bits,
        "ranking": _colour_ranking(filled(args.distance), args.k_neighbors),
    }
    paragraphs = [
        *(_owned_sentences(sentences, methods, facts) for sentences in _HELD_OUT_DEFINITIONS),
        " ".join(_truncation_sentences(args.methods)),
        " ".join(_projector_sentences(methods, code_bits)),
        _test_set_sentence(corpus, test_split),
        _bits_definition(args.methods, palette_size),
    ]
    return [line for paragraph in paragraphs if paragraph for line in ("", paragraph)][1:]


def _report_lines(
    args: AuthorshipArgs, report: AuthorshipReport, palette_size: int, scaling_distance: str, test_split: str
) -> List[str]:
    corpus = report.corpus
    return [
        "# Authorship by colour: evaluating and testing against `documents/`",
        "",
        "This report evaluates the trained semantic-colour projector on a real authored-document corpus and",
        "measures how much authorship signal survives compressing each paragraph's meaning into a",
        f"distribution over a {palette_size:,}-colour palette ({_code_bits(palette_size)} bits per sentence code). "
        "It is generated from the local,",
        "git-ignored `./documents/` corpus and is **not** CI-reproducible; regenerate it locally with",
        "the command at the end. The computed tables below are machine-written; only the prose is fixed.",
        "",
        _provenance_line(),
        "",
        "## Corpus",
        "",
        f"`documents/<author>/<work>.txt` — {corpus.author_count()} authors, {corpus.total_works()} works. "
        "The author is the class label; works are stripped of Gutenberg boilerplate, split into paragraphs,",
        "globally de-duplicated, and partitioned by a work-level three-way holdout.",
        "",
        *_authors_works_rows(corpus),
        "",
        f"Per-split paragraph counts at the `paragraphs_per_work` cap of {args.paragraphs_per_work}:",
        "",
        *_split_rows(corpus),
        "",
        "## Held-out test results",
        "",
        " ".join(
            [
                f"Authorship on the held-out test works (chance = 1/{corpus.author_count()} = {report.chance:.4f}).",
                *_projector_kind(args),
            ]
        ),
        "",
        *_held_out_definitions(args, corpus, palette_size, test_split),
        "",
        *_held_out_rows(report),
        "",
        *_figures_section(args),
        "## Data scaling: does more training data help?",
        "",
        "The `paragraphs_per_work` cap controls how much of each book enters training. Training the",
        "val-selected supervised projector at increasing caps and measuring held-out authorship accuracy",
        "on the same fixed test set (multiple seeds each; mean ± population std). The sweep and its manifest",
        f"use {_DISTANCE_NAMES.get(scaling_distance, scaling_distance)} distance:",
        "",
        *_scaling_rows(report),
        "",
        "## Reproduce (local; requires `./documents/`)",
        "",
        "```bash",
        _reproduce_command(args),
        "```",
        "",
    ]


def _write_report(
    args: AuthorshipArgs, report: AuthorshipReport, palette_size: int, scaling_distance: str, test_split: str
) -> None:
    destination = Path(args.output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = _report_lines(args, report, palette_size, scaling_distance, test_split)
    destination.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {args.output_path}")


def _print_tables(report: AuthorshipReport) -> None:
    print("\n=== Held-out authorship ===")
    for line in _held_out_rows(report):
        print(line)


def _log_startup(args: AuthorshipArgs, config: SynestheticConfig, corpus: AuthorshipCorpus) -> None:
    logger.info(
        "Generating authorship report",
        extra={
            "correlation_id": current_correlation_id(),
            "authors": corpus.author_count(),
            "works": corpus.total_works(),
            "split_counts": dict(corpus.split_counts),
            "refresh_scaling": args.refresh_scaling,
            "seed": config.training.seed,
        },
    )


def _reject_a_manifest_of_another_distance(
    args: AuthorshipArgs, scaling_repository: JsonAuthorshipScalingRepository
) -> None:
    if args.refresh_scaling:
        return
    recorded_distance = scaling_repository.recorded_distance()
    if recorded_distance != args.distance:
        raise ValueError(
            f"{args.scaling_manifest} was computed with {recorded_distance}, but this run uses --distance "
            f"{args.distance}; pass --refresh-scaling to recompute it"
        )


def main(args: AuthorshipArgs) -> None:
    run = resolve_flags(args, SynestheticConfig.from_yaml(args.config))
    _report_authorship(run.args, run.config)


def _report_authorship(args: AuthorshipArgs, config: SynestheticConfig) -> None:
    scaling_repository = JsonAuthorshipScalingRepository(args.scaling_manifest, config.distance.metric)
    _reject_a_manifest_of_another_distance(args, scaling_repository)
    reference_adapter = create_document_corpus(_document_corpus_options(args, config))
    corpus = _corpus_summary(reference_adapter, config.training.seed)
    if not corpus.authors_works:
        raise ValueError(f"No qualifying authors found in {args.documents_dir}")

    embedding_adapter = SentenceEmbeddingAdapter()
    color_mapper = _build_color_mapper(args, config)
    codebook = load_codebook(args.codebook_name)
    _log_startup(args, config, corpus)

    factory = _build_evaluate_factory(args, config, reference_adapter, embedding_adapter, color_mapper, codebook)
    scaling_sweep = _build_scaling_sweep(args, config, reference_adapter, embedding_adapter)
    use_case = AuthorshipReportUseCase(factory, scaling_repository)

    report = use_case.execute(
        corpus=corpus,
        methods=args.methods,
        max_samples=None,
        seed=config.training.seed,
        refresh_scaling=args.refresh_scaling,
        scaling_sweep=scaling_sweep,
    )
    _print_tables(report)
    _write_report(args, report, codebook.num_bins, scaling_repository.recorded_distance(), config.dataset.test_split)


if __name__ == "__main__":
    run_cli(main, AuthorshipArgs)
