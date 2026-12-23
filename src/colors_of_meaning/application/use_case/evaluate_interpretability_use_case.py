import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Protocol, Sequence

import numpy.typing as npt

from colors_of_meaning.domain.model.association_request import AssociationRequest
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.model.interpretability_report import (
    CHROMA_AXIS,
    CONCRETENESS_SIGNAL,
    HUE_AXIS,
    LENGTH_SIGNAL,
    LIGHTNESS_AXIS,
    PLACEHOLDER_CONCRETENESS_SIGNAL,
    SENTIMENT_SIGNAL,
    TOPIC_SIGNAL,
    AxisAssociation,
    AxisSpecificity,
    InterpretabilityReport,
)
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.domain.service.concreteness_lexicon import ConcretenessLexicon
from colors_of_meaning.domain.service.interpretability_evaluator import AxisAssociationEstimator
from colors_of_meaning.domain.service.interpretability_references import (
    BINARY_SIGNAL,
    CATEGORICAL_SIGNAL,
    CONTINUOUS_SIGNAL,
    InterpretabilityReferences,
)
from colors_of_meaning.shared.correlation_id import current_correlation_id

logger = logging.getLogger(__name__)

SPREAD_AXES = (LIGHTNESS_AXIS, CHROMA_AXIS)


class DocumentEmbedder(Protocol):
    def encode_batch(self, texts: List[str], batch_size: int = 32, show_progress: bool = False) -> npt.NDArray:
        raise NotImplementedError


@dataclass(frozen=True)
class InterpretabilityCorpus:
    name: str
    mapper: ColorMapper
    train_samples: Sequence[EvaluationSample]
    test_samples: Sequence[EvaluationSample]


@dataclass(frozen=True)
class _MappedCorpus:
    name: str
    train_texts: List[str]
    train_labels: List[float]
    texts: List[str]
    labels: List[float]
    train_embeddings: npt.NDArray
    embeddings: npt.NDArray
    colours: List[LabColor]
    untrained_colours: List[List[LabColor]]
    label_free_colours: List[List[LabColor]]


def _labels(samples: Sequence[EvaluationSample]) -> List[float]:
    return [float(sample.label) for sample in samples]


def _texts(samples: Sequence[EvaluationSample]) -> List[str]:
    return [sample.text for sample in samples]


class EvaluateInterpretabilityUseCase:
    def __init__(
        self,
        embedding_adapter: DocumentEmbedder,
        estimator: AxisAssociationEstimator,
        references: InterpretabilityReferences,
        concreteness_lexicon: ConcretenessLexicon,
        placeholder_lexicon: ConcretenessLexicon,
        untrained_mapper_factory: Callable[[int], ColorMapper],
        null_seeds: int,
    ) -> None:
        if null_seeds < 1:
            raise ValueError(f"null_seeds must be positive, got {null_seeds}")
        self._embedding_adapter = embedding_adapter
        self._estimator = estimator
        self._references = references
        self._concreteness_lexicon = concreteness_lexicon
        self._placeholder_lexicon = placeholder_lexicon
        self._untrained_mapper_factory = untrained_mapper_factory
        self._null_seeds = null_seeds

    def execute(
        self, sentiment_corpus: InterpretabilityCorpus, topic_corpora: Sequence[InterpretabilityCorpus]
    ) -> InterpretabilityReport:
        untrained_mappers = [self._untrained_mapper_factory(seed) for seed in range(self._null_seeds)]
        sentiment = self._map(sentiment_corpus, untrained_mappers)
        topics = [self._map(corpus, untrained_mappers) for corpus in topic_corpora]
        signals = self._document_signals(sentiment)
        report = InterpretabilityReport(
            claimed=(
                self._lightness_row(sentiment),
                self._chroma_row(sentiment, signals[CONCRETENESS_SIGNAL]),
                *(self._hue_row(topic, TOPIC_SIGNAL) for topic in topics),
            ),
            diagnostics=(self._hue_row(sentiment, SENTIMENT_SIGNAL),),
            specificity=(
                AxisSpecificity(
                    LIGHTNESS_AXIS, sentiment.name, SENTIMENT_SIGNAL, self._scores(LIGHTNESS_AXIS, sentiment, signals)
                ),
                AxisSpecificity(
                    CHROMA_AXIS, sentiment.name, CONCRETENESS_SIGNAL, self._scores(CHROMA_AXIS, sentiment, signals)
                ),
            ),
            spreads=tuple(self._estimator.spread(axis, sentiment.name, sentiment.colours) for axis in SPREAD_AXES),
            occupied_hue_bins=self._estimator.occupied_hue_bins(sentiment.colours),
            hue_bin_count=self._estimator.hue_bin_count(),
        )
        self._log_summary(report)
        return report

    def _map(self, corpus: InterpretabilityCorpus, untrained_mappers: Sequence[ColorMapper]) -> _MappedCorpus:
        train_embeddings = self._embedding_adapter.encode_batch(_texts(corpus.train_samples))
        embeddings = self._embedding_adapter.encode_batch(_texts(corpus.test_samples))
        return _MappedCorpus(
            name=corpus.name,
            train_texts=_texts(corpus.train_samples),
            train_labels=_labels(corpus.train_samples),
            texts=_texts(corpus.test_samples),
            labels=_labels(corpus.test_samples),
            train_embeddings=train_embeddings,
            embeddings=embeddings,
            colours=corpus.mapper.embed_batch_to_lab(embeddings),
            untrained_colours=[mapper.embed_batch_to_lab(embeddings) for mapper in untrained_mappers],
            label_free_colours=self._references.label_free_projections(train_embeddings, embeddings),
        )

    def _document_signals(self, corpus: _MappedCorpus) -> Dict[str, List[float]]:
        return {
            SENTIMENT_SIGNAL: corpus.labels,
            CONCRETENESS_SIGNAL: [self._concreteness_lexicon.score(text) for text in corpus.texts],
            PLACEHOLDER_CONCRETENESS_SIGNAL: [self._placeholder_lexicon.score(text) for text in corpus.texts],
            LENGTH_SIGNAL: [float(len(text.split())) for text in corpus.texts],
        }

    def _scores(self, axis: str, corpus: _MappedCorpus, signals: Dict[str, List[float]]) -> Dict[str, float]:
        return {signal: self._estimator.score(axis, corpus.colours, values) for signal, values in signals.items()}

    def _lightness_row(self, corpus: _MappedCorpus) -> AxisAssociation:
        prediction = self._prediction(corpus, corpus.train_labels, BINARY_SIGNAL)
        return self._row(LIGHTNESS_AXIS, SENTIMENT_SIGNAL, corpus, corpus.labels, prediction)

    def _chroma_row(self, corpus: _MappedCorpus, concreteness: List[float]) -> AxisAssociation:
        train_concreteness = [self._concreteness_lexicon.score(text) for text in corpus.train_texts]
        prediction = self._prediction(corpus, train_concreteness, CONTINUOUS_SIGNAL)
        return self._row(CHROMA_AXIS, CONCRETENESS_SIGNAL, corpus, concreteness, prediction)

    def _hue_row(self, corpus: _MappedCorpus, signal: str) -> AxisAssociation:
        prediction = self._prediction(corpus, corpus.train_labels, CATEGORICAL_SIGNAL)
        return self._row(HUE_AXIS, signal, corpus, corpus.labels, prediction)

    def _prediction(self, corpus: _MappedCorpus, train_signal: List[float], kind: str) -> List[float]:
        return self._references.full_embedding_prediction(
            corpus.train_embeddings, train_signal, corpus.embeddings, kind
        )

    def _row(
        self, axis: str, signal: str, corpus: _MappedCorpus, signal_values: List[float], prediction: List[float]
    ) -> AxisAssociation:
        association = self._estimator.estimate(
            AssociationRequest(
                axis=axis,
                signal=signal,
                dataset=corpus.name,
                colours=corpus.colours,
                signal_values=signal_values,
                untrained_colours=corpus.untrained_colours,
                label_free_colours=corpus.label_free_colours,
                full_embedding_prediction=prediction,
            )
        )
        self._log_row(association)
        return association

    @staticmethod
    def _log_row(association: AxisAssociation) -> None:
        logger.info(
            "Scored a colour axis against a document signal",
            extra={
                "correlation_id": current_correlation_id(),
                "axis": association.axis,
                "signal": association.signal,
                "dataset": association.dataset,
                "score": association.score,
                "interval_low": association.interval.low,
                "interval_high": association.interval.high,
                "untrained_upper": association.untrained_upper,
                "label_free_reference": association.label_free_reference,
                "above_untrained_networks": association.above_untrained_networks,
                "beyond_label_free_reference": association.beyond_label_free_reference,
            },
        )

    @staticmethod
    def _log_summary(report: InterpretabilityReport) -> None:
        logger.info(
            "Evaluated what each colour axis carries",
            extra={
                "correlation_id": current_correlation_id(),
                "row_count": len(report.claimed) + len(report.diagnostics),
                "specific_axes": {specificity.axis: specificity.is_specific for specificity in report.specificity},
            },
        )
