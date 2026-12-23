import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Literal, Sequence, cast

from colors_of_meaning.application.use_case.evaluate_interpretability_use_case import (
    EvaluateInterpretabilityUseCase,
    InterpretabilityCorpus,
)
from colors_of_meaning.domain.model.interpretability_report import (
    CONCRETENESS_SIGNAL,
    LENGTH_SIGNAL,
    PLACEHOLDER_CONCRETENESS_SIGNAL,
    SENTIMENT_SIGNAL,
    AxisAssociation,
    InterpretabilityReport,
)
from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository
from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.domain.service.concreteness_lexicon import ConcretenessLexicon
from colors_of_meaning.infrastructure.dataset.ag_news_dataset_adapter import AGNewsDatasetAdapter
from colors_of_meaning.infrastructure.dataset.imdb_dataset_adapter import IMDBDatasetAdapter
from colors_of_meaning.infrastructure.dataset.newsgroups_dataset_adapter import NewsgroupsDatasetAdapter
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import SentenceEmbeddingAdapter
from colors_of_meaning.infrastructure.evaluation.sklearn_interpretability_evaluator import (
    SklearnInterpretabilityEvaluator,
)
from colors_of_meaning.infrastructure.evaluation.sklearn_interpretability_references import (
    SklearnInterpretabilityReferences,
)
from colors_of_meaning.infrastructure.ml.color_mapper_factory import create_color_mapper
from colors_of_meaning.infrastructure.ml.glasgow_concreteness_lexicon import GlasgowConcretenessLexicon
from colors_of_meaning.infrastructure.ml.tsv_concreteness_lexicon import TsvConcretenessLexicon
from colors_of_meaning.shared.synesthetic_config import StructuredMapperConfig, SynestheticConfig
from colors_of_meaning.shared.correlation_id import current_correlation_id
from colors_of_meaning.interface.cli.entry_point import run_cli

logger = logging.getLogger(__name__)

SENTIMENT_DATASET = "imdb"
DATASET_ADAPTERS: Dict[str, type[DatasetRepository]] = {
    "imdb": IMDBDatasetAdapter,
    "ag_news": AGNewsDatasetAdapter,
    "newsgroups": NewsgroupsDatasetAdapter,
}
DATASET_NAMES: Dict[str, str] = {"imdb": "IMDB", "ag_news": "AG News", "newsgroups": "20 Newsgroups"}
TopicDataset = Literal["ag_news", "newsgroups"]
DEFAULT_TOPIC_DATASETS: List[TopicDataset] = ["ag_news", "newsgroups"]
SPECIFICITY_COLUMNS = (SENTIMENT_SIGNAL, CONCRETENESS_SIGNAL, PLACEHOLDER_CONCRETENESS_SIGNAL, LENGTH_SIGNAL)

GLASGOW_CITATION = (
    "Concreteness norms: Scott, G. G., Keitel, A., Becirspahic, M., Yao, B., & Sereno, S. C. (2019). The Glasgow "
    "Norms: Ratings of 5,500 English words on nine scales. Behavior Research Methods, 51(3), 1258-1270. "
    "https://doi.org/10.3758/s13428-018-1099-3. The article is CC BY 4.0. Its supplementary CSV is downloaded "
    "from the publisher by `./bin/generate`, checked against a pinned SHA-256 and not redistributed here."
)


@dataclass
class InterpretabilityArgs:
    config: str = "configs/interpretability.yaml"
    structured_model: str = "artifacts/models/structured_projector.pth"
    topic_datasets: List[TopicDataset] = field(default_factory=lambda: list(DEFAULT_TOPIC_DATASETS))
    topic_models: List[str] = field(
        default_factory=lambda: [
            "artifacts/models/structured_ag_news.pth",
            "artifacts/models/structured_newsgroups.pth",
        ]
    )
    concreteness_norms: str = "artifacts/lexicons/glasgow_norms.csv"
    max_samples: int = 4000
    null_seeds: int = 50
    bootstrap_resamples: int = 1000
    output_path: str = "reports/interpretability.md"


def _validate_args(args: InterpretabilityArgs) -> None:
    if len(args.topic_datasets) != len(args.topic_models):
        raise ValueError(
            f"Give one topic model per topic dataset: {len(args.topic_datasets)} topic datasets, "
            f"{len(args.topic_models)} topic models"
        )


def _structured_config(config: SynestheticConfig) -> StructuredMapperConfig:
    return cast(StructuredMapperConfig, config.structured_mapper)


def _load_mapper(config: SynestheticConfig, weights_path: str) -> ColorMapper:
    mapper = create_color_mapper("structured", config)
    mapper.load_weights(weights_path)
    return mapper


def _untrained_mapper_factory(config: SynestheticConfig) -> Callable[[int], ColorMapper]:
    def untrained_mapper(seed: int) -> ColorMapper:
        return create_color_mapper("structured", replace(config, training=replace(config.training, seed=seed)))

    return untrained_mapper


def _corpus(dataset: str, mapper: ColorMapper, config: SynestheticConfig, max_samples: int) -> InterpretabilityCorpus:
    adapter = DATASET_ADAPTERS[dataset]()
    seed = config.training.seed
    train_samples = adapter.get_samples(
        split=config.dataset.train_split, max_samples=config.dataset.max_samples, seed=seed
    )
    test_samples = adapter.get_samples(split=config.dataset.test_split, max_samples=max_samples, seed=seed)
    return InterpretabilityCorpus(DATASET_NAMES[dataset], mapper, train_samples, test_samples)


def _build_use_case(
    args: InterpretabilityArgs, config: SynestheticConfig, concreteness_lexicon: ConcretenessLexicon
) -> EvaluateInterpretabilityUseCase:
    structured_config = _structured_config(config)
    return EvaluateInterpretabilityUseCase(
        embedding_adapter=SentenceEmbeddingAdapter(),
        estimator=SklearnInterpretabilityEvaluator(
            num_hue_bins=structured_config.num_clusters,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=config.training.seed,
        ),
        references=SklearnInterpretabilityReferences(seed=config.training.seed),
        concreteness_lexicon=concreteness_lexicon,
        placeholder_lexicon=TsvConcretenessLexicon(resource_name=structured_config.concreteness_resource),
        untrained_mapper_factory=_untrained_mapper_factory(config),
        null_seeds=args.null_seeds,
    )


def _fact(holds: bool) -> str:
    return "yes" if holds else "no"


def _row_label(association: AxisAssociation) -> str:
    return f"{association.axis} <-> {association.signal} ({association.statistic})"


def _score_cell(association: AxisAssociation) -> str:
    interval = association.interval
    return f"{association.score:.4f} [{interval.low:.3f}, {interval.high:.3f}]"


def _specific_cell(report: InterpretabilityReport, association: AxisAssociation) -> str:
    specificities = {specificity.axis: specificity for specificity in report.specificity}
    if association.axis not in specificities:
        return "n/a"
    return _fact(specificities[association.axis].is_specific)


def _claimed_row(report: InterpretabilityReport, association: AxisAssociation) -> str:
    difference = association.reference_difference_interval
    return (
        f"| {_row_label(association)} | {association.dataset} | {_score_cell(association)} | "
        f"{association.untrained_upper:.3f} | {association.label_free_reference:.3f} | "
        f"{association.reference_difference:+.4f} [{difference.low:.3f}, {difference.high:.3f}] | "
        f"{association.full_embedding_reference:.3f} | {_fact(association.above_untrained_networks)} | "
        f"{_fact(association.beyond_label_free_reference)} | {_specific_cell(report, association)} |"
    )


def _claimed_rows(report: InterpretabilityReport) -> List[str]:
    return [
        "| Axis <-> signal | Dataset | Score [95% CI] | Untrained p97.5 | Label-free | Difference [95% CI] | "
        "Full embedding | Above untrained | Beyond label-free | Specific |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *(_claimed_row(report, association) for association in report.claimed),
    ]


def _diagnostic_rows(report: InterpretabilityReport) -> List[str]:
    return [
        "| Axis <-> signal | Dataset | Score [95% CI] | Untrained p97.5 | Above untrained |",
        "|---|---|---|---|---|",
        *(
            f"| {_row_label(association)} | {association.dataset} | {_score_cell(association)} | "
            f"{association.untrained_upper:.3f} | {_fact(association.above_untrained_networks)} |"
            for association in report.diagnostics
        ),
    ]


def _specificity_rows(report: InterpretabilityReport) -> List[str]:
    return [
        "| Axis | Claimed signal | Sentiment | Glasgow concreteness | Placeholder concreteness | Length | Specific |",
        "|---|---|---|---|---|---|---|",
        *(
            f"| {specificity.axis} | {specificity.claimed_signal} | "
            + " | ".join(f"{specificity.associations[signal]:.4f}" for signal in SPECIFICITY_COLUMNS)
            + f" | {_fact(specificity.is_specific)} |"
            for specificity in report.specificity
        ),
    ]


def _spread_line(report: InterpretabilityReport) -> str:
    spreads = "; ".join(
        f"{spread.axis} SD {spread.standard_deviation:.1f} "
        f"(p5-p95 {spread.fifth_percentile:.1f}-{spread.ninety_fifth_percentile:.1f})"
        for spread in report.spreads
    )
    dataset = report.spreads[0].dataset
    return (
        f"Spread on the {dataset} test documents: {spreads}; "
        f"hue uses {report.occupied_hue_bins} of {report.hue_bin_count} bins."
    )


def _provenance_line() -> str:
    import numpy
    import scipy  # type: ignore
    import sklearn  # type: ignore

    return (
        f"Library versions: numpy {numpy.__version__}, scipy {scipy.__version__}, scikit-learn {sklearn.__version__}."
    )


def _reproduce_command(args: InterpretabilityArgs) -> str:
    return (
        f"tox -e interpretability -- --config {args.config} --structured-model {args.structured_model} "
        f"--topic-datasets {' '.join(args.topic_datasets)} --topic-models {' '.join(args.topic_models)} "
        f"--concreteness-norms {args.concreteness_norms} --max-samples {args.max_samples} "
        f"--null-seeds {args.null_seeds} --bootstrap-resamples {args.bootstrap_resamples}"
    )


def _method_lines(args: InterpretabilityArgs, report: InterpretabilityReport) -> List[str]:
    return [
        "The structured mapper is trained toward three targets: unsupervised semantic clusters (hue), the",
        "sentiment label (lightness) and a placeholder concreteness list (chroma). This report scores each",
        "axis on held-out documents: lightness against the sentiment label it was trained toward, chroma",
        "against published concreteness norms instead of the placeholder, and hue against gold topic labels",
        "it never sees. Each score sits beside an untrained null, a label-free reference and what the full",
        "embedding holds about the same signal.",
        "",
        "Signals: sentiment is the IMDB binary label; concreteness is the mean Glasgow concreteness of a",
        "review's words found in the norms, rescaled from 1-7 to 1-5, and 3.0 when none is found; the",
        "placeholder is the 65-word list the shipped projector was trained toward; length is the count of",
        "whitespace-separated tokens; topic is the gold class of an AG News or 20 Newsgroups test document.",
        "The embedding reads at most the first 256 word-pieces of a document, while the concreteness and",
        "length signals score all of it.",
        "",
        "Statistics: hue is scored by adjusted mutual information (AMI) between the signal and",
        f"{report.hue_bin_count} equal hue bins; lightness and chroma by the point-biserial correlation for a",
        "binary signal and Spearman's rho for a continuous one. Intervals come from",
        f"{args.bootstrap_resamples} paired bootstrap resamples of the test documents; each bound is the",
        "percentile minus the bootstrap bias (bootstrap mean minus full-sample estimate).",
        "",
        f"Untrained null: the same statistic for {args.null_seeds} untrained networks of the structured",
        f"architecture (seeds 0-{args.null_seeds - 1}); the table gives the 97.5th percentile of their",
        "absolute scores.",
        "Label-free reference: PCA with three components fitted on the training split's embeddings, each",
        "component standardised by its training SD (L = 50 + 12.5z, a and b = 25z), read in variance order",
        "on (L, a, b) and with the top two components on (a, b); the stronger absolute score is reported.",
        "Full-embedding reference: a logistic regression on the 384-dim embedding for sentiment (point-",
        "biserial of its probability), a ridge regression for concreteness (Spearman of its prediction) and",
        "a multinomial logistic regression for topic (AMI of its predicted class). It is context, never a",
        "gate, and for hue it is not a ceiling on the same scale: hue's AMI also depends on how evenly a",
        "topic fills the bins (four topics nested perfectly but spread evenly over 16 bins score about",
        "0.67), while the probe predicts the class directly.",
        "",
        "Each claimed row states three facts instead of a verdict. Every claim is a positive association,",
        "so the claimed score keeps its sign, while untrained and label-free scores are taken as absolute",
        "values because the sign of an untrained network or a principal component is arbitrary.",
        "",
        "- **Above untrained**: the interval's lower bound exceeds the untrained 97.5th percentile.",
        "- **Beyond label-free**: the paired interval of (score - |label-free score|) lies above 0.",
        "- **Specific** (lightness and chroma): the claimed signal's absolute association is the largest of",
        "  sentiment, Glasgow concreteness and length. The placeholder is shown beside them, not as a rival.",
        "",
        f"Projectors: each was trained once, at seed 42. The IMDB rows score `{args.structured_model}`,",
        "trained on IMDB with the sentiment labels and the placeholder list. Each hue <-> topic row scores a",
        "projector trained by the same recipe on that corpus's training split with `sentiment_source: none`",
        f"({', '.join(f'`{model}`' for model in args.topic_models)}). The shipped projector's hue has no",
        "topic label to be scored against, so its hue <-> sentiment row is a diagnostic, not a topic score.",
    ]


def _report_lines(args: InterpretabilityArgs, report: InterpretabilityReport) -> List[str]:
    return [
        "# What each color axis carries",
        "",
        *_method_lines(args, report),
        "",
        GLASGOW_CITATION,
        "",
        _provenance_line(),
        "",
        "## Claimed axes",
        "",
        *_claimed_rows(report),
        "",
        "## Diagnostic",
        "",
        "The shipped projector's hue scored against the IMDB sentiment label. IMDB has no topic label.",
        "",
        *_diagnostic_rows(report),
        "",
        "## Specificity",
        "",
        "Signed associations of the shipped projector's axes with every document signal on the IMDB test set.",
        "",
        *_specificity_rows(report),
        "",
        _spread_line(report),
        "",
        "## Reproduce",
        "",
        "```bash",
        _reproduce_command(args),
        "```",
        "",
    ]


def _write_report(output_path: str, args: InterpretabilityArgs, report: InterpretabilityReport) -> None:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(_report_lines(args, report)), encoding="utf-8")


def _print_table(report: InterpretabilityReport) -> None:
    print("\n=== What each color axis carries ===")
    for line in _claimed_rows(report):
        print(line)


def _log_startup(args: InterpretabilityArgs, config: SynestheticConfig, glasgow_words: int) -> None:
    logger.info(
        "Starting the color axis evaluation",
        extra={
            "correlation_id": current_correlation_id(),
            "topic_datasets": list(args.topic_datasets),
            "null_seeds": args.null_seeds,
            "bootstrap_resamples": args.bootstrap_resamples,
            "glasgow_words": glasgow_words,
            "seed": config.training.seed,
        },
    )


def _topic_corpora(args: InterpretabilityArgs, config: SynestheticConfig) -> Sequence[InterpretabilityCorpus]:
    return [
        _corpus(dataset, _load_mapper(config, model), config, args.max_samples)
        for dataset, model in zip(args.topic_datasets, args.topic_models, strict=True)
    ]


def main(args: InterpretabilityArgs) -> None:
    _validate_args(args)
    config = SynestheticConfig.from_yaml(args.config)
    glasgow = GlasgowConcretenessLexicon(args.concreteness_norms)
    _log_startup(args, config, len(glasgow))
    use_case = _build_use_case(args, config, glasgow)
    sentiment = _corpus(SENTIMENT_DATASET, _load_mapper(config, args.structured_model), config, args.max_samples)
    report = use_case.execute(sentiment, _topic_corpora(args, config))
    _print_table(report)
    _write_report(args.output_path, args, report)


if __name__ == "__main__":
    run_cli(main, InterpretabilityArgs)
