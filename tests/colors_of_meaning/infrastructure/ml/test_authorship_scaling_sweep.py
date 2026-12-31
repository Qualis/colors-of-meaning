import contextvars
import json
import pickle  # nosec B403
import subprocess
import sys
from concurrent.futures import Executor, ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple
from unittest.mock import Mock, call

import numpy as np
import pytest

from colors_of_meaning.domain.model.evaluation_result import EvaluationResult
from colors_of_meaning.infrastructure.dataset.dataset_registry import DocumentCorpusOptions
from colors_of_meaning.infrastructure.dataset.document_corpus_dataset_adapter import (
    DocumentCorpusDatasetAdapter,
)
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import (
    SentenceEmbeddingAdapter,
)
from colors_of_meaning.infrastructure.ml.authorship_scaling_sweep import (
    AuthorshipScalingSweep,
    create_scaling_process_pool,
    prepare_scaling_worker,
)
from colors_of_meaning.infrastructure.ml.cosine_histogram_distance_calculator import (
    CosineHistogramDistanceCalculator,
)
from colors_of_meaning.shared.correlation_id import correlation_id_scope
from colors_of_meaning.shared.synesthetic_config import DistanceConfig, SynestheticConfig
from tests.colors_of_meaning.conftest import TrainingBatchSizes

MODULE = "colors_of_meaning.infrastructure.ml.authorship_scaling_sweep"
CONFIGURED_SMOOTHING = 3e-7
PARENT_CORRELATION_ID = "scaling-sweep-parent"
SPAWNED_WORKER_TIMEOUT_SECONDS = 120
SPAWNED_WORKER_PROBE = f"""
from {MODULE} import create_scaling_process_pool
from colors_of_meaning.shared.correlation_id import correlation_id_scope, current_correlation_id

with correlation_id_scope("{PARENT_CORRELATION_ID}"), create_scaling_process_pool(1) as pool:
    print(pool.submit(current_correlation_id).result())
"""


def _log_a_training_from_a_prepared_worker() -> None:
    prepare_scaling_worker(PARENT_CORRELATION_ID)
    AuthorshipScalingSweep._log_completed_training(60, 0, 1000, 0.125, 1.5)


def _config() -> SynestheticConfig:
    return SynestheticConfig.from_yaml("configs/documents.yaml")


def _build_sweep(**overrides) -> AuthorshipScalingSweep:
    defaults = dict(
        config=_config(),
        reference_adapter=Mock(),
        embedding_adapter=Mock(),
        documents_dir="./documents",
        min_paragraph_chars=200,
        split_strategy="work",
        validation_fraction=0.2,
        test_fraction=0.2,
        metric="jensen_shannon",
        distance_config=_config().distance,
        train_split="train",
        test_split="test",
        k_neighbors=5,
        caps=[60],
        seeds=1,
        scratch_dir="/tmp/scaling_scratch",  # nosec B108
    )
    defaults.update(overrides)
    return AuthorshipScalingSweep(**defaults)


def _thread_pool_factory(workers: int) -> Executor:
    return ThreadPoolExecutor(max_workers=workers)


def _deterministic_outcome(cap: int, seed: int) -> tuple:
    return (0.1 * (seed + 1) + cap / 1000.0, cap * 10)


def _samples_for_split(split: str, max_samples: object, seed: int) -> List[Mock]:
    if split == "train":
        return [Mock(text="paragraph one", label=0), Mock(text="paragraph two", label=1)]
    return [Mock(text="held-out paragraph", label=2)]


def _cosine_sweep() -> AuthorshipScalingSweep:
    return _build_sweep(
        metric="cosine", distance_config=DistanceConfig(metric="jensen_shannon", smoothing_epsilon=CONFIGURED_SMOOTHING)
    )


def _calculator_signature(calculator: object) -> Tuple[type, float]:
    return type(calculator), calculator.smoothing_epsilon  # type: ignore[attr-defined]


def _texts_echoed_as_embeddings(texts: List[str], batch_size: int) -> Tuple[Tuple[str, ...], int]:
    return tuple(texts), batch_size


def _small_projector_config(batch_size: int) -> SynestheticConfig:
    return _config().with_overrides(
        {
            "training.batch_size": batch_size,
            "projector.embedding_dim": 6,
            "projector.hidden_dim_1": 8,
            "projector.hidden_dim_2": 4,
        }
    )


def _patch_held_out_collaborators(mocker) -> Mock:
    for name in ("EncodeDocumentUseCase", "QuantizedColorMapper"):
        mocker.patch(f"{MODULE}.{name}")
    classifier = mocker.patch(f"{MODULE}.ColorHistogramClassifier").return_value
    classifier.predict.return_value = []
    classifier.representation_bits_per_document.return_value = None
    metrics_calculator = mocker.patch(f"{MODULE}.SklearnMetricsCalculator").return_value
    metrics_calculator.calculate_classification_metrics.return_value = EvaluationResult(
        accuracy=0.42, macro_f1=0.4, recall_at_k={}, mrr=0.0
    )
    reference_adapter = Mock()
    reference_adapter.get_samples.return_value = []
    return reference_adapter


class TestRun:
    def test_should_produce_one_point_per_cap(self, mocker) -> None:
        sweep = _build_sweep(caps=[60, 150])
        mocker.patch.object(sweep, "_train_and_eval", side_effect=_deterministic_outcome)

        assert [point.paragraphs_per_work for point in sweep.run()] == [60, 150]

    def test_should_produce_identical_points_when_run_across_two_workers(self, mocker) -> None:
        serial = _build_sweep(caps=[60, 150], seeds=3)
        mocker.patch.object(serial, "_train_and_eval", side_effect=_deterministic_outcome)
        parallel = _build_sweep(caps=[60, 150], seeds=3, scaling_workers=2, executor_factory=_thread_pool_factory)
        mocker.patch.object(parallel, "_train_and_eval", side_effect=_deterministic_outcome)

        assert parallel.run() == serial.run()


class TestPointForCap:
    def test_should_average_accuracy_across_seeds(self) -> None:
        sweep = _build_sweep(seeds=2)

        point = sweep._point_for_cap(60, {(60, 0): (0.1, 100), (60, 1): (0.3, 100)})

        assert point.mean_accuracy == 0.2

    def test_should_record_the_train_paragraph_count(self) -> None:
        sweep = _build_sweep(seeds=2)

        point = sweep._point_for_cap(60, {(60, 0): (0.1, 5340), (60, 1): (0.3, 5340)})

        assert point.train_paragraphs == 5340


class TestExecuteGrid:
    def test_should_train_every_cap_and_seed_combination_when_single_threaded(self, mocker) -> None:
        sweep = _build_sweep(caps=[60, 150], seeds=2)
        mocker.patch.object(sweep, "_train_and_eval", side_effect=_deterministic_outcome)

        assert sorted(sweep._execute_grid()) == [(60, 0), (60, 1), (150, 0), (150, 1)]

    def test_should_use_the_executor_factory_when_more_than_one_worker_is_requested(self, mocker) -> None:
        factory = mocker.Mock(side_effect=_thread_pool_factory)
        sweep = _build_sweep(caps=[60], seeds=2, scaling_workers=4, executor_factory=factory)
        mocker.patch.object(sweep, "_train_and_eval", side_effect=_deterministic_outcome)

        sweep._execute_grid()

        factory.assert_called_once_with(4)

    def test_should_key_parallel_outcomes_by_cap_and_seed(self, mocker) -> None:
        sweep = _build_sweep(caps=[60, 150], seeds=2, scaling_workers=2, executor_factory=_thread_pool_factory)
        mocker.patch.object(sweep, "_train_and_eval", side_effect=_deterministic_outcome)

        assert sweep._execute_grid()[(150, 1)] == _deterministic_outcome(150, 1)


class TestWorkerConfiguration:
    def test_should_pin_each_worker_to_a_single_torch_thread(self, mocker, bare_package_logger) -> None:
        torch_module = mocker.patch(f"{MODULE}.torch")

        contextvars.copy_context().run(prepare_scaling_worker, PARENT_CORRELATION_ID)

        torch_module.set_num_threads.assert_called_once_with(1)

    def test_should_write_a_workers_completed_training_as_a_json_line_under_the_parents_correlation_id(
        self, mocker, capsys, bare_package_logger
    ) -> None:
        mocker.patch(f"{MODULE}.torch")

        contextvars.copy_context().run(_log_a_training_from_a_prepared_worker)

        line = json.loads(capsys.readouterr().err.splitlines()[-1])
        assert (line["message"], line["correlation_id"]) == ("Completed scaling sweep training", PARENT_CORRELATION_ID)

    def test_should_create_a_process_pool_sized_to_the_requested_workers(self, mocker) -> None:
        pool_class = mocker.patch(f"{MODULE}.ProcessPoolExecutor")

        create_scaling_process_pool(3)

        assert pool_class.call_args.kwargs["max_workers"] == 3

    def test_should_prepare_each_worker_from_the_process_pool_initializer(self, mocker) -> None:
        pool_class = mocker.patch(f"{MODULE}.ProcessPoolExecutor")

        create_scaling_process_pool(3)

        assert pool_class.call_args.kwargs["initializer"] is prepare_scaling_worker

    def test_should_hand_the_parents_correlation_id_to_each_worker(self, mocker) -> None:
        pool_class = mocker.patch(f"{MODULE}.ProcessPoolExecutor")

        with correlation_id_scope(PARENT_CORRELATION_ID):
            create_scaling_process_pool(3)

        assert pool_class.call_args.kwargs["initargs"] == (PARENT_CORRELATION_ID,)

    def test_should_run_a_spawned_worker_under_the_parents_correlation_id(self) -> None:
        completed = subprocess.run(
            [sys.executable, "-c", SPAWNED_WORKER_PROBE],
            check=True,
            capture_output=True,
            text=True,
            timeout=SPAWNED_WORKER_TIMEOUT_SECONDS,
        )

        assert completed.stdout.strip() == PARENT_CORRELATION_ID

    def test_should_spawn_fresh_worker_processes_instead_of_forking_the_torch_using_parent(self, mocker) -> None:
        pool_class = mocker.patch(f"{MODULE}.ProcessPoolExecutor")

        create_scaling_process_pool(3)

        assert pool_class.call_args.kwargs["mp_context"].get_start_method() == "spawn"


class TestPickling:
    def test_should_restore_the_metric_distance_config_and_split_names_when_the_bound_worker_is_pickled(
        self, tmp_path: Path
    ) -> None:
        distance_config = DistanceConfig(metric="cosine", smoothing_epsilon=CONFIGURED_SMOOTHING)
        sweep = _build_sweep(
            reference_adapter=DocumentCorpusDatasetAdapter(documents_dir=str(tmp_path)),
            embedding_adapter=SentenceEmbeddingAdapter(),
            metric="cosine",
            distance_config=distance_config,
            train_split="validation",
            test_split="train",
        )

        restored = pickle.loads(pickle.dumps(sweep._train_and_eval)).__self__  # nosec B301  # nosemgrep

        assert (restored.metric, restored.distance_config, restored.train_split, restored.test_split) == (
            "cosine",
            distance_config,
            "validation",
            "train",
        )


class TestTrainAndEval:
    def test_should_return_the_held_out_accuracy_and_train_count(self, mocker) -> None:
        sweep = _build_sweep()
        mocker.patch.object(sweep, "_train_projector", return_value=(Mock(), Mock(), 5340))
        mocker.patch.object(sweep, "_held_out_accuracy", return_value=0.15)

        assert sweep._train_and_eval(60, 0) == (0.15, 5340)

    def test_should_log_the_completed_training_with_its_cap_and_seed(self, mocker, caplog) -> None:
        sweep = _build_sweep()
        mocker.patch.object(sweep, "_train_projector", return_value=(Mock(), Mock(), 5340))
        mocker.patch.object(sweep, "_held_out_accuracy", return_value=0.15)

        with caplog.at_level("INFO"):
            sweep._train_and_eval(60, 3)

        assert [record.seed for record in caplog.records] == [3]


class TestTrainProjector:
    def _patch_collaborators(self, mocker) -> None:
        adapter = mocker.patch(f"{MODULE}.create_document_corpus").return_value
        adapter.get_samples.side_effect = _samples_for_split
        for name in (
            "SupervisedPyTorchColorMapper",
            "ValidationAccuracyCheckpointSelector",
            "TrainColorMappingUseCase",
            "ColorCodebook",
            "seed_everything",
            "EncodeDocumentUseCase",
            "QuantizedColorMapper",
            "SpearmanStructurePreservationEvaluator",
            "FileColorCodebookRepository",
        ):
            mocker.patch(f"{MODULE}.{name}")

    def test_should_build_the_corpus_at_the_cap_from_the_sweeps_corpus_options(self, mocker) -> None:
        self._patch_collaborators(mocker)
        builder = mocker.patch(f"{MODULE}.create_document_corpus")
        builder.return_value.get_samples.side_effect = _samples_for_split
        sweep = _build_sweep(
            documents_dir="docs",
            min_paragraph_chars=150,
            split_strategy="paragraph",
            validation_fraction=0.3,
            test_fraction=0.1,
        )

        sweep._train_projector(300, 0)

        builder.assert_called_once_with(
            DocumentCorpusOptions(
                documents_dir="docs",
                min_paragraph_chars=150,
                paragraphs_per_work=300,
                split_strategy="paragraph",
                validation_fraction=0.3,
                test_fraction=0.1,
            )
        )

    def test_should_return_the_train_paragraph_count(self, mocker) -> None:
        self._patch_collaborators(mocker)
        sweep = _build_sweep()

        _mapper, _codebook, train_count = sweep._train_projector(60, 0)

        assert train_count == 2

    def test_should_select_checkpoints_under_the_sweeps_distance_and_distance_config(self, mocker) -> None:
        self._patch_collaborators(mocker)
        selector_class = mocker.patch(f"{MODULE}.ValidationAccuracyCheckpointSelector")

        _cosine_sweep()._train_projector(60, 0)

        assert _calculator_signature(selector_class.call_args.kwargs["distance_calculator"]) == (
            CosineHistogramDistanceCalculator,
            CONFIGURED_SMOOTHING,
        )

    def test_should_draw_the_training_paragraphs_from_the_given_train_split(self, mocker) -> None:
        self._patch_collaborators(mocker)
        builder = mocker.patch(f"{MODULE}.create_document_corpus")
        builder.return_value.get_samples.side_effect = _samples_for_split
        sweep = _build_sweep(train_split="test", test_split="validation")

        sweep._train_projector(60, 0)

        assert [drawn.kwargs["split"] for drawn in builder.return_value.get_samples.call_args_list] == [
            "test",
            "validation",
        ]

    def test_should_set_the_train_split_labels_on_the_mapper(self, mocker) -> None:
        self._patch_collaborators(mocker)
        mapper_class = mocker.patch(f"{MODULE}.SupervisedPyTorchColorMapper")
        sweep = _build_sweep()

        sweep._train_projector(60, 0)

        set_labels_calls = mapper_class.return_value.set_training_labels.call_args_list
        assert [call.args[0].tolist() for call in set_labels_calls] == [[0, 1]]

    def test_should_run_the_training_use_case_on_the_train_embeddings_with_the_configured_schedule(
        self, mocker
    ) -> None:
        self._patch_collaborators(mocker)
        train_use_case = mocker.patch(f"{MODULE}.TrainColorMappingUseCase")
        sweep = _build_sweep(embedding_adapter=Mock(encode_batch=Mock(side_effect=_texts_echoed_as_embeddings)))
        config = sweep.config
        train_embeddings = (("paragraph one", "paragraph two"), config.training.batch_size)

        sweep._train_projector(60, 0)

        train_use_case.return_value.execute.assert_called_once_with(
            embeddings=train_embeddings,
            evaluation_embeddings=train_embeddings,
            epochs=config.training.epochs,
            learning_rate=config.training.learning_rate,
            bins_per_dimension=config.codebook.bins_per_dimension,
            model_name=str(Path(sweep.scratch_dir) / "projector_60_0.pth"),
            codebook_name="codebook_60_0",
            codebook_mode="uniform",
            num_bins=config.codebook.num_bins,
            seed=0,
        )


@pytest.mark.usefixtures("isolated_torch_rng")
class TestNewMapper:
    def test_should_train_in_batches_of_the_configured_size_when_the_config_sets_a_batch_size(
        self, training_batch_sizes: TrainingBatchSizes
    ) -> None:
        sweep = _build_sweep(config=_small_projector_config(8))
        mapper = sweep._new_mapper(0)
        mapper.set_training_labels(np.arange(20) % sweep.config.supervised_mapper.num_classes)

        batch_sizes = training_batch_sizes(mapper, np.random.default_rng(0).standard_normal((20, 6)).astype(np.float32))

        assert batch_sizes == [8, 8, 4]


class TestHeldOutAccuracy:
    def test_should_evaluate_on_the_given_train_and_test_splits(self, mocker) -> None:
        reference_adapter = _patch_held_out_collaborators(mocker)
        sweep = _build_sweep(reference_adapter=reference_adapter, train_split="test", test_split="validation")

        sweep._held_out_accuracy(Mock(), Mock())

        assert reference_adapter.get_samples.call_args_list == [
            call(split="test", max_samples=None, seed=sweep.config.training.seed),
            call(split="validation", max_samples=None, seed=sweep.config.training.seed),
        ]

    def test_should_return_the_evaluated_accuracy(self, mocker) -> None:
        for name in (
            "ColorHistogramClassifier",
            "EncodeDocumentUseCase",
            "QuantizedColorMapper",
            "SklearnMetricsCalculator",
        ):
            mocker.patch(f"{MODULE}.{name}")
        evaluate = mocker.patch(f"{MODULE}.EvaluateUseCase")
        evaluate.return_value.execute.return_value = Mock(accuracy=0.42)
        sweep = _build_sweep()

        assert sweep._held_out_accuracy(Mock(), Mock()) == 0.42

    def test_should_classify_under_the_sweeps_distance_and_distance_config(self, mocker) -> None:
        for name in ("EncodeDocumentUseCase", "QuantizedColorMapper", "SklearnMetricsCalculator", "EvaluateUseCase"):
            mocker.patch(f"{MODULE}.{name}")
        classifier_class = mocker.patch(f"{MODULE}.ColorHistogramClassifier")

        _cosine_sweep()._held_out_accuracy(Mock(), Mock())

        assert _calculator_signature(classifier_class.call_args.args[2]) == (
            CosineHistogramDistanceCalculator,
            CONFIGURED_SMOOTHING,
        )
