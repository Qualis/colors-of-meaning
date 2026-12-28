import json
import logging
import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Annotated, Callable, Dict, List, Mapping, Sequence

import numpy.typing as npt

from colors_of_meaning.application.use_case.ablation_sweep_use_case import (
    AblationSweepUseCase,
    LabeledCodebook,
)
from colors_of_meaning.application.use_case.encode_document_use_case import (
    EncodeDocumentUseCase,
)
from colors_of_meaning.domain.model.ablation_result import AblationResult
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository
from colors_of_meaning.domain.service.classifier import Classifier
from colors_of_meaning.domain.service.color_mapper import ColorMapper, QuantizedColorMapper
from colors_of_meaning.infrastructure.dataset.dataset_registry import create_dataset_repository
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import (
    SentenceEmbeddingAdapter,
)
from colors_of_meaning.infrastructure.evaluation.color_histogram_classifier import (
    ColorHistogramClassifier,
)
from colors_of_meaning.infrastructure.evaluation.sklearn_metrics_calculator import (
    SklearnMetricsCalculator,
)
from colors_of_meaning.infrastructure.evaluation.structure_preservation_evaluator import (
    SpearmanStructurePreservationEvaluator,
)
from colors_of_meaning.infrastructure.ml.color_mapper_factory import load_color_mapper
from colors_of_meaning.infrastructure.ml.distance_calculator_factory import (
    create_distance_calculator,
    distance_metric_named,
)
from colors_of_meaning.infrastructure.ml.learned_color_codebook_factory import LearnedColorCodebookFactory
from colors_of_meaning.interface.cli.codebook_loading import CodebookSpec, build_codebook, parse_codebook_specs
from colors_of_meaning.shared.configuration import DEFAULT_MODEL_PATH
from colors_of_meaning.shared.synesthetic_config import DatasetName, DistanceMetric, MapperType, SynestheticConfig
from colors_of_meaning.shared.correlation_id import current_correlation_id
from colors_of_meaning.interface.cli.entry_point import run_cli
from colors_of_meaning.interface.cli.flag_resolution import ConfigPath, FromConfig, resolve_flags

logger = logging.getLogger(__name__)

DEFAULT_CODEBOOKS = ["grid1000=grid:10", "learned1000=learned:1000", "grid4096=grid:16", "learned4096=learned:4096"]
DEFAULT_DISTANCES: List[DistanceMetric] = ["wasserstein", "jensen_shannon", "cosine"]
MAX_STRUCTURE_SAMPLES = 256


@dataclass
class AblateArgs:
    config: str = "configs/base.yaml"
    dataset: Annotated[FromConfig[DatasetName], ConfigPath("dataset.name")] = None
    codebooks: List[str] = field(default_factory=lambda: list(DEFAULT_CODEBOOKS))
    distance: List[DistanceMetric] = field(default_factory=lambda: list(DEFAULT_DISTANCES))
    model_path: str = DEFAULT_MODEL_PATH
    mapper_type: MapperType = "unconstrained"
    k_neighbors: int = 5
    output_path: str = "artifacts/ablations/sweep.json"


def _distinct_colour_count(colors: Sequence[LabColor]) -> int:
    return len({(color.l, color.a, color.b) for color in colors})


class _LearnedPaletteFitter:
    def __init__(
        self,
        dataset_repository: DatasetRepository,
        embedding_adapter: SentenceEmbeddingAdapter,
        color_mapper: ColorMapper,
        config: SynestheticConfig,
    ) -> None:
        self._dataset_repository = dataset_repository
        self._embedding_adapter = embedding_adapter
        self._color_mapper = color_mapper
        self._config = config

    @cached_property
    def _training_sentence_embeddings(self) -> npt.NDArray:
        samples = self._dataset_repository.get_samples(
            split=self._config.dataset.train_split,
            max_samples=self._config.dataset.max_samples,
            seed=self._config.training.seed,
        )
        return self._embedding_adapter.encode_corpus_sentences(
            [sample.text for sample in samples], batch_size=self._config.training.batch_size
        )

    @cached_property
    def _distinct_training_colours(self) -> int:
        return _distinct_colour_count(self._color_mapper.embed_batch_to_lab(self._training_sentence_embeddings))

    def fit(self, palette_size: int) -> ColorCodebook:
        palette = LearnedColorCodebookFactory(color_mapper=self._color_mapper).build(
            self._training_sentence_embeddings, palette_size, self._config.training.seed
        )
        if palette_size > self._distinct_training_colours:
            self._warn_palette_exceeds_training_colours(palette_size, palette)
        return palette

    def _warn_palette_exceeds_training_colours(self, palette_size: int, palette: ColorCodebook) -> None:
        logger.warning(
            "Learned palette is larger than the distinct training colours",
            extra={
                "correlation_id": current_correlation_id(),
                "palette_size": palette_size,
                "distinct_training_colours": self._distinct_training_colours,
                "distinct_palette_colours": _distinct_colour_count(palette.colors),
            },
        )


def _build_codebooks(specs: Sequence[CodebookSpec], fitter: _LearnedPaletteFitter) -> List[LabeledCodebook]:
    return [(spec.label, build_codebook(spec, fitter.fit)) for spec in specs]


def _build_classifier_factory(
    embedding_adapter: SentenceEmbeddingAdapter,
    color_mapper: ColorMapper,
    config: SynestheticConfig,
    k_neighbors: int,
) -> Callable[[ColorCodebook, str], Classifier]:
    def build(codebook: ColorCodebook, distance: str) -> Classifier:
        quantized_mapper = QuantizedColorMapper(color_mapper, codebook)
        encode_use_case = EncodeDocumentUseCase(quantized_mapper)
        distance_calculator = create_distance_calculator(distance_metric_named(distance), codebook, config.distance)
        return ColorHistogramClassifier(embedding_adapter, encode_use_case, distance_calculator, k=k_neighbors)

    return build


def _structure_sample_budget(config: SynestheticConfig) -> int:
    if config.dataset.max_samples is None:
        return MAX_STRUCTURE_SAMPLES
    return min(config.dataset.max_samples, MAX_STRUCTURE_SAMPLES)


def _encode_evaluation_embeddings(
    dataset_repository: DatasetRepository,
    embedding_adapter: SentenceEmbeddingAdapter,
    config: SynestheticConfig,
) -> npt.NDArray:
    samples = dataset_repository.get_samples(
        split=config.dataset.test_split,
        max_samples=_structure_sample_budget(config),
        seed=config.training.seed,
    )
    texts = [sample.text for sample in samples]
    return embedding_adapter.encode_batch(texts, batch_size=config.training.batch_size)


def _bits_per_token(codebook: ColorCodebook) -> float:
    return math.log2(codebook.num_bins)


def _result_to_row(result: AblationResult, codebook: ColorCodebook) -> Dict[str, object]:
    return {
        "codebook": result.codebook_label,
        "metric": result.metric_name,
        "bits_per_token": _bits_per_token(codebook),
        "distinct_colours": _distinct_colour_count(codebook.colors),
        "accuracy": result.result.accuracy,
        "macro_f1": result.result.macro_f1,
        "structure_correlation": result.structure_correlation,
    }


def _write_artifact(results: List[AblationResult], codebooks: Mapping[str, ColorCodebook], output_path: str) -> None:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = [_result_to_row(result, codebooks[result.codebook_label]) for result in results]
    with open(destination, "w") as artifact:
        json.dump(rows, artifact, indent=2)


def _table_row(result: AblationResult, codebook: ColorCodebook) -> str:
    return (
        f"{result.codebook_label} | {result.metric_name} | {_bits_per_token(codebook):.2f} | "
        f"{_distinct_colour_count(codebook.colors)} | {result.result.accuracy:.4f} | "
        f"{result.result.macro_f1:.4f} | {result.structure_correlation:.4f}"
    )


def _print_table(results: List[AblationResult], codebooks: Mapping[str, ColorCodebook]) -> None:
    print("\n=== Ablation Sweep ===")
    print("codebook | metric | bits_per_token | distinct_colours | accuracy | macro_f1 | structure_correlation")
    for result in results:
        print(_table_row(result, codebooks[result.codebook_label]))


def _log_startup(args: AblateArgs, config: SynestheticConfig) -> None:
    logger.info(
        "Starting ablation sweep",
        extra={
            "correlation_id": current_correlation_id(),
            "dataset": config.dataset.name,
            "codebooks": args.codebooks,
            "distances": args.distance,
            "seed": config.training.seed,
        },
    )


def _run_ablation(args: AblateArgs, config: SynestheticConfig) -> None:
    codebook_specs = parse_codebook_specs(args.codebooks)
    dataset_repository = create_dataset_repository(config.dataset.name)
    embedding_adapter = SentenceEmbeddingAdapter()
    color_mapper = load_color_mapper(args.mapper_type, config, args.model_path)
    codebooks = _build_codebooks(
        codebook_specs, _LearnedPaletteFitter(dataset_repository, embedding_adapter, color_mapper, config)
    )
    evaluation_embeddings = _encode_evaluation_embeddings(dataset_repository, embedding_adapter, config)
    _log_startup(args, config)
    use_case = AblationSweepUseCase(
        classifier_factory=_build_classifier_factory(embedding_adapter, color_mapper, config, args.k_neighbors),
        metrics_calculator=SklearnMetricsCalculator(),
        dataset_repository=dataset_repository,
        color_mapper=color_mapper,
        structure_preservation_evaluator=SpearmanStructurePreservationEvaluator(seed=config.training.seed),
        codebooks=codebooks,
        metric_names=args.distance,
        train_split=config.dataset.train_split,
        test_split=config.dataset.test_split,
    )
    results = use_case.execute(
        evaluation_embeddings,
        max_samples=config.dataset.max_samples,
        seed=config.training.seed,
    )
    codebooks_by_label = dict(codebooks)
    _print_table(results, codebooks_by_label)
    _write_artifact(results, codebooks_by_label, args.output_path)


def main(args: AblateArgs) -> None:
    run = resolve_flags(args, SynestheticConfig.from_yaml(args.config))
    _run_ablation(run.args, run.config)


if __name__ == "__main__":
    run_cli(main, AblateArgs)
