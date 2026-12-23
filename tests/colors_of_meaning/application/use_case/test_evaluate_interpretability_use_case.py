import contextvars
import logging
from typing import Any, List, Sequence, Tuple
from unittest.mock import Mock, call

import numpy as np
import numpy.typing as npt
import pytest

from colors_of_meaning.application.use_case.evaluate_interpretability_use_case import (
    EvaluateInterpretabilityUseCase,
    InterpretabilityCorpus,
)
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
    AxisSpread,
    ConfidenceInterval,
)
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.interpretability_evaluator import AxisAssociationEstimator
from colors_of_meaning.domain.service.interpretability_references import (
    BINARY_SIGNAL,
    CATEGORICAL_SIGNAL,
    CONTINUOUS_SIGNAL,
    InterpretabilityReferences,
)

NULL_SEEDS = 2
SENTIMENT_TEXTS = ("a good film", "a bad long dull film", "fine")
SENTIMENT_LABELS = (1, 0, 1)
TOPIC_TEXTS = ("markets fell", "the team won")
TOPIC_LABELS = (2, 3)
LIGHTNESS_BY_MAPPER = {"imdb": 10.0, "topic": 20.0, "untrained": 30.0, "label-free": 40.0}


class _RecordingEstimator(AxisAssociationEstimator):
    def __init__(self) -> None:
        self.requests: List[AssociationRequest] = []
        self.scored: List[Tuple[str, float]] = []

    def score(self, axis: str, colours: Sequence[LabColor], signal_values: Sequence[float]) -> float:
        self.scored.append((axis, colours[0].l))
        return signal_values[0] / 10.0

    def estimate(self, request: AssociationRequest) -> AxisAssociation:
        self.requests.append(request)
        interval = ConfidenceInterval(0.4, 0.6)
        return AxisAssociation(
            axis=request.axis,
            signal=request.signal,
            dataset=request.dataset,
            statistic="stub",
            score=0.5,
            interval=interval,
            untrained_upper=0.1,
            label_free_reference=0.2,
            reference_difference_interval=interval,
            full_embedding_reference=0.7,
        )

    def spread(self, axis: str, dataset: str, colours: Sequence[LabColor]) -> AxisSpread:
        return AxisSpread(axis, dataset, colours[0].l, 0.0, 100.0)

    def occupied_hue_bins(self, colours: Sequence[LabColor]) -> int:
        return len(colours)

    def hue_bin_count(self) -> int:
        return 16

    def request_for(self, axis: str, signal: str, dataset: str) -> AssociationRequest:
        return next(
            request
            for request in self.requests
            if (request.axis, request.signal, request.dataset) == (axis, signal, dataset)
        )


class _RecordingReferences(InterpretabilityReferences):
    def __init__(self) -> None:
        self.predictions: List[Tuple[str, List[float], int]] = []
        self.projection_training_sizes: List[int] = []

    def label_free_projections(self, train_embeddings: npt.NDArray, embeddings: npt.NDArray) -> List[List[LabColor]]:
        self.projection_training_sizes.append(len(train_embeddings))
        return [[LabColor(LIGHTNESS_BY_MAPPER["label-free"], 0, 0) for _ in embeddings]]

    def full_embedding_prediction(
        self, train_embeddings: npt.NDArray, train_signal: Sequence[float], embeddings: npt.NDArray, kind: str
    ) -> List[float]:
        self.predictions.append((kind, list(train_signal), len(train_embeddings)))
        return [0.0 for _ in embeddings]


def _mapper(name: str) -> Mock:
    mapper = Mock()
    mapper.embed_batch_to_lab.side_effect = lambda embeddings: [
        LabColor(LIGHTNESS_BY_MAPPER[name], 0, 0) for _ in embeddings
    ]
    return mapper


def _samples(texts: Sequence[str], labels: Sequence[int], split: str) -> List[EvaluationSample]:
    return [EvaluationSample(text=text, label=label, split=split) for text, label in zip(texts, labels, strict=True)]


def _sentiment_corpus() -> InterpretabilityCorpus:
    return InterpretabilityCorpus(
        name="IMDB",
        mapper=_mapper("imdb"),
        train_samples=_samples(("great", "awful", "good", "poor"), (1, 0, 1, 0), "train"),
        test_samples=_samples(SENTIMENT_TEXTS, SENTIMENT_LABELS, "test"),
    )


def _topic_corpus() -> InterpretabilityCorpus:
    return InterpretabilityCorpus(
        name="AG News",
        mapper=_mapper("topic"),
        train_samples=_samples(("stocks rose", "match lost", "bank cut"), (2, 3, 2), "train"),
        test_samples=_samples(TOPIC_TEXTS, TOPIC_LABELS, "test"),
    )


def _embedder() -> Mock:
    embedder = Mock()
    embedder.encode_batch.side_effect = lambda texts: np.zeros((len(texts), 4), dtype=np.float32)
    return embedder


def _lexicon(score_of_text: Any) -> Mock:
    lexicon = Mock()
    lexicon.score.side_effect = score_of_text
    return lexicon


class _Harness:
    def __init__(self) -> None:
        self.embedder = _embedder()
        self.estimator = _RecordingEstimator()
        self.references = _RecordingReferences()
        self.untrained_factory = Mock(side_effect=lambda seed: _mapper("untrained"))
        self.use_case = EvaluateInterpretabilityUseCase(
            embedding_adapter=self.embedder,
            estimator=self.estimator,
            references=self.references,
            concreteness_lexicon=_lexicon(lambda text: len(text) / 2.0),
            placeholder_lexicon=_lexicon(lambda text: 4.0 + len(text) / 100.0),
            untrained_mapper_factory=self.untrained_factory,
            null_seeds=NULL_SEEDS,
        )

    def run(self, topic_corpora: Sequence[InterpretabilityCorpus] = ()) -> Any:
        return self.use_case.execute(_sentiment_corpus(), list(topic_corpora) or [_topic_corpus()])


def _row_keys(associations: Sequence[AxisAssociation]) -> List[Tuple[str, str, str]]:
    return [(association.axis, association.signal, association.dataset) for association in associations]


class TestEvaluateInterpretabilityUseCaseRows:
    def test_should_claim_lightness_chroma_and_hue_rows_when_given_one_topic_corpus(self) -> None:
        report = _Harness().run()

        assert _row_keys(report.claimed) == [
            (LIGHTNESS_AXIS, SENTIMENT_SIGNAL, "IMDB"),
            (CHROMA_AXIS, CONCRETENESS_SIGNAL, "IMDB"),
            (HUE_AXIS, TOPIC_SIGNAL, "AG News"),
        ]

    def test_should_add_a_hue_row_when_given_a_further_topic_corpus(self) -> None:
        second = InterpretabilityCorpus("20 Newsgroups", _mapper("topic"), [], _samples(("gpu", "god"), (5, 9), "test"))

        report = _Harness().run([_topic_corpus(), second])

        assert _row_keys(report.claimed)[-1] == (HUE_AXIS, TOPIC_SIGNAL, "20 Newsgroups")

    def test_should_report_hue_as_a_diagnostic_when_scored_against_sentiment(self) -> None:
        report = _Harness().run()

        assert _row_keys(report.diagnostics) == [(HUE_AXIS, SENTIMENT_SIGNAL, "IMDB")]

    def test_should_pass_the_sentiment_labels_when_scoring_lightness(self) -> None:
        harness = _Harness()
        harness.run()

        request = harness.estimator.request_for(LIGHTNESS_AXIS, SENTIMENT_SIGNAL, "IMDB")
        assert list(request.signal_values) == [1.0, 0.0, 1.0]

    def test_should_pass_the_lexicon_scores_when_scoring_chroma(self) -> None:
        harness = _Harness()
        harness.run()

        request = harness.estimator.request_for(CHROMA_AXIS, CONCRETENESS_SIGNAL, "IMDB")
        assert list(request.signal_values) == [len(text) / 2.0 for text in SENTIMENT_TEXTS]

    def test_should_pass_the_topic_labels_when_scoring_topic_hue(self) -> None:
        harness = _Harness()
        harness.run()

        request = harness.estimator.request_for(HUE_AXIS, TOPIC_SIGNAL, "AG News")
        assert list(request.signal_values) == [2.0, 3.0]

    def test_should_use_the_topic_mapper_when_scoring_topic_hue(self) -> None:
        harness = _Harness()
        harness.run()

        request = harness.estimator.request_for(HUE_AXIS, TOPIC_SIGNAL, "AG News")
        assert {colour.l for colour in request.colours} == {LIGHTNESS_BY_MAPPER["topic"]}

    def test_should_use_the_sentiment_mapper_when_scoring_lightness(self) -> None:
        harness = _Harness()
        harness.run()

        request = harness.estimator.request_for(LIGHTNESS_AXIS, SENTIMENT_SIGNAL, "IMDB")
        assert {colour.l for colour in request.colours} == {LIGHTNESS_BY_MAPPER["imdb"]}

    def test_should_pass_the_label_free_projections_when_scoring_a_row(self) -> None:
        harness = _Harness()
        harness.run()

        request = harness.estimator.request_for(HUE_AXIS, TOPIC_SIGNAL, "AG News")
        assert request.label_free_colours[0][0].l == LIGHTNESS_BY_MAPPER["label-free"]

    def test_should_fit_on_each_training_split_when_projecting_without_labels(self) -> None:
        harness = _Harness()
        harness.run()

        assert harness.references.projection_training_sizes == [4, 3]


class TestEvaluateInterpretabilityUseCaseControls:
    def test_should_build_each_untrained_network_once_when_scoring_several_corpora(self) -> None:
        harness = _Harness()
        harness.run()

        assert harness.untrained_factory.call_args_list == [call(0), call(1)]

    def test_should_pass_every_untrained_network_when_scoring_a_row(self) -> None:
        harness = _Harness()
        harness.run()

        request = harness.estimator.request_for(HUE_AXIS, TOPIC_SIGNAL, "AG News")
        assert len(request.untrained_colours) == NULL_SEEDS

    def test_should_map_the_scored_documents_when_running_untrained_networks(self) -> None:
        harness = _Harness()
        harness.run()

        request = harness.estimator.request_for(HUE_AXIS, TOPIC_SIGNAL, "AG News")
        assert len(request.untrained_colours[1]) == len(TOPIC_TEXTS)

    def test_should_embed_each_split_once_when_scoring_two_corpora(self) -> None:
        harness = _Harness()
        harness.run()

        assert harness.embedder.encode_batch.call_count == 4

    def test_should_raise_when_no_untrained_networks_are_requested(self) -> None:
        with pytest.raises(ValueError, match="null_seeds"):
            EvaluateInterpretabilityUseCase(Mock(), Mock(), Mock(), Mock(), Mock(), Mock(), null_seeds=0)


class TestEvaluateInterpretabilityUseCaseFullEmbeddingReferences:
    def test_should_train_a_binary_probe_on_sentiment_labels_when_scoring_lightness(self) -> None:
        harness = _Harness()
        harness.run()

        assert harness.references.predictions[0] == (BINARY_SIGNAL, [1.0, 0.0, 1.0, 0.0], 4)

    def test_should_train_a_continuous_probe_on_training_lexicon_scores_when_scoring_chroma(self) -> None:
        harness = _Harness()
        harness.run()

        assert harness.references.predictions[1] == (CONTINUOUS_SIGNAL, [2.5, 2.5, 2.0, 2.0], 4)

    def test_should_request_a_categorical_probe_when_scoring_any_hue_row(self) -> None:
        harness = _Harness()
        harness.run()

        assert [kind for kind, _, _ in harness.references.predictions[2:]] == [CATEGORICAL_SIGNAL] * 2

    def test_should_train_the_topic_probe_on_topic_training_labels_when_scoring_topic_hue(self) -> None:
        harness = _Harness()
        harness.run()

        assert harness.references.predictions[2] == (CATEGORICAL_SIGNAL, [2.0, 3.0, 2.0], 3)

    def test_should_train_the_diagnostic_probe_on_sentiment_training_labels_when_scoring_hue_against_sentiment(
        self,
    ) -> None:
        harness = _Harness()
        harness.run()

        assert harness.references.predictions[3] == (CATEGORICAL_SIGNAL, [1.0, 0.0, 1.0, 0.0], 4)


class TestEvaluateInterpretabilityUseCaseSpecificity:
    def test_should_score_every_document_signal_when_measuring_lightness_specificity(self) -> None:
        report = _Harness().run()

        assert report.specificity_for(LIGHTNESS_AXIS).associations == pytest.approx(
            {
                SENTIMENT_SIGNAL: 0.1,
                CONCRETENESS_SIGNAL: len(SENTIMENT_TEXTS[0]) / 20.0,
                PLACEHOLDER_CONCRETENESS_SIGNAL: (4.0 + len(SENTIMENT_TEXTS[0]) / 100.0) / 10.0,
                LENGTH_SIGNAL: 0.3,
            }
        )

    def test_should_score_each_axis_on_the_sentiment_colours_when_measuring_specificity(self) -> None:
        harness = _Harness()
        harness.run()

        assert set(harness.estimator.scored) == {
            (LIGHTNESS_AXIS, LIGHTNESS_BY_MAPPER["imdb"]),
            (CHROMA_AXIS, LIGHTNESS_BY_MAPPER["imdb"]),
        }

    def test_should_claim_sentiment_when_measuring_lightness_specificity(self) -> None:
        assert _Harness().run().specificity_for(LIGHTNESS_AXIS).claimed_signal == SENTIMENT_SIGNAL

    def test_should_claim_concreteness_when_measuring_chroma_specificity(self) -> None:
        assert _Harness().run().specificity_for(CHROMA_AXIS).claimed_signal == CONCRETENESS_SIGNAL

    def test_should_spread_lightness_and_chroma_when_reading_the_sentiment_corpus(self) -> None:
        report = _Harness().run()

        assert [(spread.axis, spread.standard_deviation) for spread in report.spreads] == [
            (LIGHTNESS_AXIS, LIGHTNESS_BY_MAPPER["imdb"]),
            (CHROMA_AXIS, LIGHTNESS_BY_MAPPER["imdb"]),
        ]

    def test_should_count_occupied_hue_bins_when_reading_the_sentiment_corpus(self) -> None:
        assert _Harness().run().occupied_hue_bins == len(SENTIMENT_TEXTS)

    def test_should_take_the_estimator_bin_count_when_building_the_report(self) -> None:
        assert _Harness().run().hue_bin_count == 16


class TestEvaluateInterpretabilityUseCaseLogging:
    def test_should_log_one_event_per_row_and_a_summary_when_executed(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.INFO, logger="colors_of_meaning.application.use_case"):
            _Harness().run()

        assert len(caplog.records) == 5

    def test_should_share_one_correlation_id_across_events_when_executed(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger="colors_of_meaning.application.use_case"):
            contextvars.Context().run(_Harness().run)

        assert len({vars(record)["correlation_id"] for record in caplog.records}) == 1

    def test_should_report_each_axis_specificity_when_summarising(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.INFO, logger="colors_of_meaning.application.use_case"):
            _Harness().run()

        assert vars(caplog.records[-1])["specific_axes"] == {LIGHTNESS_AXIS: False, CHROMA_AXIS: True}
