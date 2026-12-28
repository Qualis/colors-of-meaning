import math
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, call, create_autospec, patch

import pytest
import tyro

from colors_of_meaning.interface.cli.eval import (
    EvalArgs,
    main,
    _build_dataset_repository,
    _build_document_corpus,
    _create_color_classifier,
    _create_retriever,
    _print_retrieval_results,
)
from colors_of_meaning.interface.cli.flag_resolution import resolve_flags
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.evaluation_result import EvaluationResult
from colors_of_meaning.domain.model.retrieval_evaluation import RetrievalEvaluation
from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository
from colors_of_meaning.domain.service.classifier import Classifier
from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.domain.service.distance_calculator import DistanceCalculator
from colors_of_meaning.domain.service.metrics_calculator import MetricsCalculator
from colors_of_meaning.domain.service.retriever import Retriever
from colors_of_meaning.infrastructure.dataset.dataset_registry import DocumentCorpusOptions
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig

CLI = "colors_of_meaning.interface.cli.eval"
CLASSIFICATION_COLLABORATORS = (
    "SynestheticConfig",
    "create_dataset_repository",
    "create_document_corpus",
    "SklearnMetricsCalculator",
    "TFIDFClassifier",
    "HNSWClassifier",
    "ColorHistogramClassifier",
    "SentenceEmbeddingAdapter",
    "load_color_mapper",
    "load_codebook",
    "create_distance_calculator",
    "EncodeDocumentUseCase",
)
PORTS_BUILT_BY = {
    "create_dataset_repository": DatasetRepository,
    "create_document_corpus": DatasetRepository,
    "SklearnMetricsCalculator": MetricsCalculator,
    "TFIDFClassifier": Classifier,
    "HNSWClassifier": Classifier,
    "ColorHistogramClassifier": Classifier,
    "create_distance_calculator": DistanceCalculator,
}


def _retrieval_evaluation(bits_per_token=None) -> RetrievalEvaluation:
    result = EvaluationResult(
        accuracy=0.0, macro_f1=0.0, recall_at_k={1: 0.7, 5: 0.9}, mrr=0.65, bits_per_token=bits_per_token
    )
    return RetrievalEvaluation(result=result, ndcg_at_k={1: 0.6, 5: 0.8})


DOCUMENTS_ARGS = EvalArgs(
    source="documents",
    documents_dir="docs",
    min_paragraph_chars=150,
    paragraphs_per_work=90,
    split_strategy="paragraph",
    validation_fraction=0.3,
    test_fraction=0.1,
)


OTHER_SPLITS = {"dataset.train_split": "validation", "dataset.test_split": "train"}
FULL_PALETTE = ColorCodebook.create_uniform_grid(bins_per_dimension=16)


def _configured(**overrides: object) -> SynestheticConfig:
    return SynestheticConfig().with_overrides(overrides)


class TestEvalDocumentsSource:
    @patch("builtins.print")
    @patch(f"{CLI}.create_document_corpus")
    def test_should_build_document_corpus_when_source_is_documents(
        self, mock_builder: Mock, _print: Mock, experiment_config: SynestheticConfig
    ) -> None:
        result = _build_dataset_repository(EvalArgs(source="documents"), experiment_config)

        assert result is mock_builder.return_value

    @patch("builtins.print")
    @patch(f"{CLI}.create_dataset_repository")
    def test_should_build_the_configured_dataset_through_the_registry_when_source_is_dataset(
        self, mock_registry: Mock, _print: Mock
    ) -> None:
        result = _build_dataset_repository(EvalArgs(source="dataset"), _configured(**{"dataset.name": "imdb"}))

        assert (result, mock_registry.call_args_list) == (mock_registry.return_value, [call("imdb")])

    @patch(f"{CLI}.create_dataset_repository")
    def test_should_announce_the_dataset_by_its_display_name_when_source_is_dataset(self, _registry: Mock) -> None:
        with patch("builtins.print") as print_mock:
            _build_dataset_repository(EvalArgs(source="dataset"), _configured(**{"dataset.name": "newsgroups"}))

        print_mock.assert_called_once_with("Loading 20 Newsgroups dataset...")

    @patch("builtins.print")
    @patch(f"{CLI}.create_document_corpus")
    def test_should_pass_every_corpus_flag_to_the_document_corpus_builder(
        self, mock_builder: Mock, _print: Mock, experiment_config: SynestheticConfig
    ) -> None:
        run = resolve_flags(DOCUMENTS_ARGS, experiment_config)

        _build_document_corpus(run.args, run.config)

        mock_builder.assert_called_once_with(
            DocumentCorpusOptions(
                documents_dir="docs",
                min_paragraph_chars=150,
                paragraphs_per_work=90,
                split_strategy="paragraph",
                validation_fraction=0.3,
                test_fraction=0.1,
            )
        )

    def test_should_take_the_configured_paragraphs_per_work_when_the_flag_is_omitted(self) -> None:
        config = _configured(**{"training.seed": 7, "dataset.paragraphs_per_work": 300})

        patched = _run_classification(EvalArgs(source="documents", method="tfidf"), _evaluation_result({}), config)

        assert patched.create_document_corpus.call_args.args[0].paragraphs_per_work == 300


def _evaluation_config() -> SynestheticConfig:
    return _configured(**{"training.seed": 7, "dataset.max_samples": 400})


def _evaluation_result(recall_at_k: dict, bits_per_token=None) -> EvaluationResult:
    return EvaluationResult(
        accuracy=0.9, macro_f1=0.88, recall_at_k=recall_at_k, mrr=0.0, bits_per_token=bits_per_token
    )


def _run_classification(
    args: EvalArgs,
    result: EvaluationResult,
    config: Optional[SynestheticConfig] = None,
    codebook: ColorCodebook = FULL_PALETTE,
) -> SimpleNamespace:
    with ExitStack() as stack:
        patched = SimpleNamespace(
            **{name: stack.enter_context(patch(f"{CLI}.{name}")) for name in CLASSIFICATION_COLLABORATORS}
        )
        patched.EvaluateUseCase = stack.enter_context(patch(f"{CLI}.EvaluateUseCase", autospec=True))
        patched.print = stack.enter_context(patch("builtins.print"))
        patched.QuantizedColorMapper = stack.enter_context(
            patch("colors_of_meaning.domain.service.color_mapper.QuantizedColorMapper")
        )
        for name, port in PORTS_BUILT_BY.items():
            getattr(patched, name).return_value = create_autospec(port, instance=True)
        patched.SynestheticConfig.from_yaml.return_value = _evaluation_config() if config is None else config
        patched.load_color_mapper.return_value = create_autospec(ColorMapper, instance=True)
        patched.load_codebook.return_value = codebook
        patched.EvaluateUseCase.return_value.execute.return_value = result
        main(args)
    return patched


def _printed_text(print_mock: Mock) -> str:
    return "\n".join(str(printed.args[0]) for printed in print_mock.call_args_list)


def _run_color_classifier_with_mocked_factory(mapper_type: str) -> Mock:
    config = SynestheticConfig()
    args = EvalArgs(mapper_type=mapper_type, model_path="models/custom.pth")
    with ExitStack() as stack:
        stack.enter_context(patch("colors_of_meaning.interface.cli.eval.SentenceEmbeddingAdapter"))
        mock_load_mapper = stack.enter_context(patch("colors_of_meaning.interface.cli.eval.load_color_mapper"))
        stack.enter_context(patch("colors_of_meaning.interface.cli.eval.load_codebook"))
        stack.enter_context(
            patch(
                "colors_of_meaning.interface.cli.eval.create_distance_calculator",
                return_value=create_autospec(DistanceCalculator, instance=True),
            )
        )
        stack.enter_context(patch("colors_of_meaning.interface.cli.eval.EncodeDocumentUseCase"))
        stack.enter_context(
            patch(
                "colors_of_meaning.interface.cli.eval.ColorHistogramClassifier",
                return_value=create_autospec(Classifier, instance=True),
            )
        )
        stack.enter_context(patch("colors_of_meaning.domain.service.color_mapper.QuantizedColorMapper"))
        stack.enter_context(patch("builtins.print"))
        mock_load_mapper.return_value = create_autospec(ColorMapper, instance=True)
        _create_color_classifier(args, config)
    return mock_load_mapper


class TestEvalCLI:
    def test_should_build_the_evaluation_from_the_tfidf_classifier_when_method_is_tfidf(self) -> None:
        patched = _run_classification(EvalArgs(dataset="ag_news", method="tfidf"), _evaluation_result({}))

        patched.EvaluateUseCase.assert_called_once_with(
            patched.TFIDFClassifier.return_value,
            patched.SklearnMetricsCalculator.return_value,
            patched.create_dataset_repository.return_value,
            train_split="train",
            test_split="test",
        )

    def test_should_evaluate_without_bits_per_token_when_method_is_tfidf(self) -> None:
        patched = _run_classification(EvalArgs(dataset="ag_news", method="tfidf"), _evaluation_result({}))

        patched.EvaluateUseCase.return_value.execute.assert_called_once_with(
            bits_per_token=None, max_samples=400, seed=7
        )

    def test_should_build_the_evaluation_on_the_configured_splits_when_the_config_names_them(self) -> None:
        patched = _run_classification(EvalArgs(method="tfidf"), _evaluation_result({}), _configured(**OTHER_SPLITS))

        assert patched.EvaluateUseCase.call_args.kwargs == {"train_split": "validation", "test_split": "train"}

    def test_should_forward_configured_seed_to_use_case(self) -> None:
        patched = _run_classification(
            EvalArgs(method="tfidf"), _evaluation_result({}), _configured(**{"training.seed": 99})
        )

        assert patched.EvaluateUseCase.return_value.execute.call_args.kwargs["seed"] == 99

    @pytest.mark.parametrize("field_name, default", [("method", "color"), ("k_neighbors", 5)])
    def test_should_default_the_eval_args_field_when_it_is_not_given(self, field_name: str, default: object) -> None:
        assert getattr(EvalArgs(), field_name) == default

    def test_should_default_mapper_type_to_unconstrained(self) -> None:
        args = EvalArgs()

        assert args.mapper_type == "unconstrained"

    @pytest.mark.parametrize("mapper_type", ["structured", "supervised"])
    def test_should_load_the_projector_of_the_requested_type_from_the_model_path_when_method_is_color(
        self, mapper_type: str
    ) -> None:
        mock_load_mapper = _run_color_classifier_with_mocked_factory(mapper_type)

        mock_load_mapper.assert_called_once_with(mapper_type, SynestheticConfig(), "models/custom.pth")

    def test_should_exit_with_a_usage_error_when_the_mapper_type_is_unknown(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(EvalArgs, args=["--mapper-type", "plain"])

        assert exited.value.code == 2

    def test_should_exit_with_a_usage_error_when_the_retired_codebook_path_flag_is_given(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(EvalArgs, args=["--codebook-path", "codebook_64"])

        assert exited.value.code == 2

    def test_should_print_each_recall_at_k_in_order_when_the_result_has_recall(self) -> None:
        result = _evaluation_result({10: 0.95, 1: 0.7, 5: 0.9})

        patched = _run_classification(EvalArgs(dataset="imdb", method="tfidf"), result)

        assert "Recall@1: 0.7000\nRecall@5: 0.9000\nRecall@10: 0.9500" in _printed_text(patched.print)

    def test_should_build_the_requested_distance_over_the_named_codebook_when_method_is_color(self) -> None:
        patched = _run_classification(
            EvalArgs(method="color", distance="sinkhorn", codebook_name="codebook_64"),
            _evaluation_result({}, bits_per_token=12.0),
        )

        patched.load_codebook.assert_called_once_with("codebook_64")
        patched.create_distance_calculator.assert_called_once_with(
            "sinkhorn", patched.load_codebook.return_value, _configured(**{"distance.metric": "sinkhorn"}).distance
        )

    def test_should_classify_color_histograms_with_k_neighbors_when_method_is_color(self) -> None:
        patched = _run_classification(EvalArgs(method="color", k_neighbors=3), _evaluation_result({}, 12.0))

        patched.ColorHistogramClassifier.assert_called_once_with(
            patched.SentenceEmbeddingAdapter.return_value,
            patched.EncodeDocumentUseCase.return_value,
            patched.create_distance_calculator.return_value,
            k=3,
        )

    def test_should_encode_through_the_mapper_quantised_to_the_codebook_when_method_is_color(self) -> None:
        patched = _run_classification(EvalArgs(method="color"), _evaluation_result({}, bits_per_token=12.0))

        patched.QuantizedColorMapper.assert_called_once_with(
            patched.load_color_mapper.return_value, patched.load_codebook.return_value
        )
        patched.EncodeDocumentUseCase.assert_called_once_with(patched.QuantizedColorMapper.return_value)

    @pytest.mark.parametrize("bins_per_dimension, bits_per_token", [(16, 12.0), (10, math.log2(1000))])
    def test_should_evaluate_at_the_log2_of_the_palette_size_bits_per_token_when_method_is_color(
        self, bins_per_dimension: int, bits_per_token: float
    ) -> None:
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=bins_per_dimension)

        patched = _run_classification(EvalArgs(method="color"), _evaluation_result({}), codebook=codebook)

        patched.EvaluateUseCase.return_value.execute.assert_called_once_with(
            bits_per_token=bits_per_token, max_samples=400, seed=7
        )

    def test_should_print_bits_per_token_when_method_is_color(self) -> None:
        patched = _run_classification(EvalArgs(method="color"), _evaluation_result({}, bits_per_token=12.0))

        assert "Bits per token: 12.00" in _printed_text(patched.print)

    @patch("colors_of_meaning.interface.cli.eval.SynestheticConfig")
    @patch("colors_of_meaning.interface.cli.eval.create_dataset_repository")
    def test_should_raise_error_for_unknown_method(
        self, mock_dataset_class: Mock, mock_config_class: Mock, experiment_config: SynestheticConfig
    ) -> None:
        mock_config_class.from_yaml.return_value = experiment_config
        mock_dataset_class.return_value = create_autospec(DatasetRepository, instance=True)
        args = EvalArgs()
        args.method = "invalid_method"  # type: ignore

        with pytest.raises(ValueError, match="Unknown method: invalid_method"):
            main(args)

    def test_should_build_the_hnsw_classifier_with_k_neighbors_when_method_is_hnsw(self) -> None:
        patched = _run_classification(EvalArgs(method="hnsw", k_neighbors=3), _evaluation_result({}))

        patched.HNSWClassifier.assert_called_once_with(patched.SentenceEmbeddingAdapter.return_value, k=3)

    def test_should_evaluate_the_hnsw_classifier_without_bits_per_token_when_method_is_hnsw(self) -> None:
        patched = _run_classification(EvalArgs(method="hnsw"), _evaluation_result({}))

        patched.EvaluateUseCase.assert_called_once_with(
            patched.HNSWClassifier.return_value,
            patched.SklearnMetricsCalculator.return_value,
            patched.create_dataset_repository.return_value,
            train_split="train",
            test_split="test",
        )
        patched.EvaluateUseCase.return_value.execute.assert_called_once_with(
            bits_per_token=None, max_samples=400, seed=7
        )


class TestEvalDistanceSelection:
    def test_should_build_the_configured_distance_when_the_flag_is_omitted(self) -> None:
        patched = _run_classification(
            EvalArgs(method="color"), _evaluation_result({}, 12.0), _configured(**{"distance.metric": "jensen_shannon"})
        )

        assert patched.create_distance_calculator.call_args.args[0] == "jensen_shannon"

    def test_should_accept_cosine_when_parsing_the_distance_flag(self) -> None:
        assert tyro.cli(EvalArgs, args=["--distance", "cosine"]).distance == "cosine"

    def test_should_exit_with_a_usage_error_when_the_distance_flag_names_exact(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(EvalArgs, args=["--distance", "exact"])

        assert exited.value.code == 2

    def test_should_evaluate_at_the_given_cap_when_max_samples_is_given(self) -> None:
        patched = _run_classification(EvalArgs(method="tfidf", max_samples=2000), _evaluation_result({}))

        assert patched.EvaluateUseCase.return_value.execute.call_args.kwargs["max_samples"] == 2000

    def test_should_evaluate_the_whole_split_when_max_samples_is_all(self) -> None:
        patched = _run_classification(EvalArgs(method="tfidf", max_samples="all"), _evaluation_result({}))

        assert patched.EvaluateUseCase.return_value.execute.call_args.kwargs["max_samples"] is None

    def test_should_announce_no_limit_when_max_samples_is_all(self) -> None:
        patched = _run_classification(EvalArgs(method="tfidf", max_samples="all"), _evaluation_result({}))

        assert _printed_lines_starting(patched.print, "Evaluating") == ["Evaluating on ag_news with tfidf method..."]

    def test_should_draw_from_the_configured_dataset_when_the_dataset_flag_is_omitted(self) -> None:
        patched = _run_classification(
            EvalArgs(method="tfidf"), _evaluation_result({}), _configured(**{"dataset.name": "newsgroups"})
        )

        patched.create_dataset_repository.assert_called_once_with("newsgroups")

    def test_should_override_the_configured_paragraphs_per_work_when_the_flag_is_given(self) -> None:
        config = _configured(**{"dataset.paragraphs_per_work": 60})

        patched = _run_classification(
            EvalArgs(source="documents", method="tfidf", paragraphs_per_work=300), _evaluation_result({}), config
        )

        assert patched.create_document_corpus.call_args.args[0].paragraphs_per_work == 300


def _create_color_retriever_with_mocked_factory(codebook: ColorCodebook = FULL_PALETTE) -> tuple:
    with ExitStack() as stack:
        stack.enter_context(patch("colors_of_meaning.interface.cli.eval.SentenceEmbeddingAdapter"))
        stack.enter_context(patch("colors_of_meaning.interface.cli.eval.load_color_mapper"))
        stack.enter_context(patch("colors_of_meaning.interface.cli.eval.load_codebook", return_value=codebook))
        stack.enter_context(patch("colors_of_meaning.interface.cli.eval.create_distance_calculator"))
        stack.enter_context(patch("colors_of_meaning.interface.cli.eval.EncodeDocumentUseCase"))
        retriever_class = stack.enter_context(patch("colors_of_meaning.interface.cli.eval.ColorHistogramRetriever"))
        stack.enter_context(patch("colors_of_meaning.domain.service.color_mapper.QuantizedColorMapper"))
        stack.enter_context(patch("builtins.print"))
        retriever, bits = _create_retriever(EvalArgs(method="color"), SynestheticConfig())
    return retriever, bits, retriever_class


class TestEvalRetrieverSelection:
    def test_should_default_task_to_classification(self) -> None:
        assert EvalArgs().task == "classification"

    def test_should_default_k_values(self) -> None:
        assert EvalArgs().k_values == [1, 5, 10]

    def test_should_build_color_retriever_when_method_is_color(self) -> None:
        retriever, _, retriever_class = _create_color_retriever_with_mocked_factory()

        assert retriever is retriever_class.return_value

    @pytest.mark.parametrize("bins_per_dimension, bits_per_token", [(16, 12.0), (10, math.log2(1000))])
    def test_should_report_the_log2_of_the_palette_size_as_the_color_retriever_bits_per_token(
        self, bins_per_dimension: int, bits_per_token: float
    ) -> None:
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=bins_per_dimension)

        _, bits, _ = _create_color_retriever_with_mocked_factory(codebook)

        assert bits == bits_per_token

    def test_should_build_embedding_retriever_when_method_is_hnsw(self) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval.SentenceEmbeddingAdapter"))
            retriever_class = stack.enter_context(patch("colors_of_meaning.interface.cli.eval.EmbeddingRetriever"))
            stack.enter_context(patch("builtins.print"))
            retriever, _ = _create_retriever(EvalArgs(method="hnsw"), SynestheticConfig())

        assert retriever is retriever_class.return_value

    def test_should_raise_when_retrieval_requested_for_tfidf(self) -> None:
        with pytest.raises(ValueError, match="Retrieval not supported"):
            _create_retriever(EvalArgs(method="tfidf"), SynestheticConfig())

    def test_should_raise_for_unknown_method_when_building_retriever(self) -> None:
        args = EvalArgs()
        args.method = "weird"  # type: ignore

        with pytest.raises(ValueError, match="Unknown method"):
            _create_retriever(args, SynestheticConfig())


class TestRetrievalPrinting:
    def test_should_caption_retrieval_output_as_label_based(self) -> None:
        with patch("builtins.print") as print_mock:
            _print_retrieval_results(EvalArgs(method="color"), SynestheticConfig(), _retrieval_evaluation())

        assert any("Label-based retrieval" in str(call) for call in print_mock.call_args_list)

    def test_should_print_mrr_in_retrieval_output(self) -> None:
        with patch("builtins.print") as print_mock:
            _print_retrieval_results(EvalArgs(method="color"), SynestheticConfig(), _retrieval_evaluation())

        assert any("MRR" in str(call) for call in print_mock.call_args_list)

    def test_should_print_recall_at_k_in_retrieval_output(self) -> None:
        with patch("builtins.print") as print_mock:
            _print_retrieval_results(EvalArgs(method="color"), SynestheticConfig(), _retrieval_evaluation())

        assert any("Recall@1" in str(call) for call in print_mock.call_args_list)

    def test_should_print_ndcg_in_retrieval_output(self) -> None:
        with patch("builtins.print") as print_mock:
            _print_retrieval_results(EvalArgs(method="color"), SynestheticConfig(), _retrieval_evaluation())

        assert any("NDCG@1" in str(call) for call in print_mock.call_args_list)

    def test_should_print_bits_per_token_in_retrieval_output(self) -> None:
        with patch("builtins.print") as print_mock:
            _print_retrieval_results(
                EvalArgs(method="hnsw"), SynestheticConfig(), _retrieval_evaluation(bits_per_token=12.0)
            )

        assert any("Bits per token" in str(call) for call in print_mock.call_args_list)


def _run_retrieval(args: EvalArgs, config: Optional[SynestheticConfig] = None) -> SimpleNamespace:
    with ExitStack() as stack:
        patched = SimpleNamespace(
            config_class=stack.enter_context(patch(f"{CLI}.SynestheticConfig")),
            dataset_class=stack.enter_context(patch(f"{CLI}.create_dataset_repository")),
            corpus_builder=stack.enter_context(patch(f"{CLI}.create_document_corpus")),
            create_retriever=stack.enter_context(patch(f"{CLI}._create_retriever")),
            use_case_class=stack.enter_context(patch(f"{CLI}.RetrievalEvaluateUseCase", autospec=True)),
            metrics_class=stack.enter_context(patch(f"{CLI}.SklearnMetricsCalculator")),
        )
        patched.print = stack.enter_context(patch("builtins.print"))
        patched.config_class.from_yaml.return_value = _evaluation_config() if config is None else config
        patched.dataset_class.return_value = create_autospec(DatasetRepository, instance=True)
        patched.corpus_builder.return_value = create_autospec(DatasetRepository, instance=True)
        patched.metrics_class.return_value = create_autospec(MetricsCalculator, instance=True)
        patched.retriever = create_autospec(Retriever, instance=True)
        patched.create_retriever.return_value = (patched.retriever, 12.0)
        patched.use_case_class.return_value.execute.return_value = _retrieval_evaluation(bits_per_token=12.0)
        main(args)
    return patched


class TestEvalRetrievalMain:
    def test_should_build_the_retrieval_evaluation_with_the_requested_k_values_when_task_is_retrieval(self) -> None:
        patched = _run_retrieval(EvalArgs(method="color", task="retrieval", k_values=[1, 5]))

        patched.use_case_class.assert_called_once_with(
            patched.retriever,
            patched.metrics_class.return_value,
            patched.dataset_class.return_value,
            [1, 5],
            train_split="train",
            test_split="test",
        )

    def test_should_build_the_retrieval_evaluation_on_the_configured_splits_when_task_is_retrieval(self) -> None:
        patched = _run_retrieval(EvalArgs(method="hnsw", task="retrieval"), _configured(**OTHER_SPLITS))

        assert patched.use_case_class.call_args.kwargs == {"train_split": "validation", "test_split": "train"}

    def test_should_evaluate_retrieval_at_the_retriever_bits_per_token_when_task_is_retrieval(self) -> None:
        patched = _run_retrieval(EvalArgs(method="color", task="retrieval"))

        patched.use_case_class.return_value.execute.assert_called_once_with(
            bits_per_token=12.0, max_samples=400, seed=7
        )


def _printed_lines_starting(print_mock: Mock, prefix: str) -> list:
    return [line for line in _printed_text(print_mock).splitlines() if line.startswith(prefix)]


class TestEvalDatasetLabel:
    def test_should_label_the_classification_results_documents_when_source_is_documents(self) -> None:
        patched = _run_classification(
            EvalArgs(source="documents", dataset="imdb", method="tfidf"), _evaluation_result({})
        )

        assert _printed_lines_starting(patched.print, "Dataset:") == ["Dataset: documents"]

    def test_should_announce_the_classification_on_documents_when_source_is_documents(self) -> None:
        patched = _run_classification(
            EvalArgs(source="documents", dataset="imdb", method="tfidf"), _evaluation_result({})
        )

        assert _printed_lines_starting(patched.print, "Evaluating") == [
            "Evaluating on documents with tfidf method (limited to 400 samples per split)..."
        ]

    def test_should_label_the_classification_results_with_the_dataset_when_source_is_dataset(self) -> None:
        patched = _run_classification(EvalArgs(dataset="imdb", method="tfidf"), _evaluation_result({}))

        assert _printed_lines_starting(patched.print, "Dataset:") == ["Dataset: imdb"]

    def test_should_announce_the_classification_on_the_dataset_when_source_is_dataset(self) -> None:
        patched = _run_classification(EvalArgs(dataset="imdb", method="tfidf"), _evaluation_result({}))

        assert _printed_lines_starting(patched.print, "Evaluating") == [
            "Evaluating on imdb with tfidf method (limited to 400 samples per split)..."
        ]

    def test_should_label_the_retrieval_results_with_the_dataset_when_source_is_dataset(self) -> None:
        with patch("builtins.print") as print_mock:
            _print_retrieval_results(
                EvalArgs(method="hnsw"), _configured(**{"dataset.name": "newsgroups"}), _retrieval_evaluation()
            )

        assert _printed_lines_starting(print_mock, "Dataset:") == ["Dataset: newsgroups"]

    def test_should_announce_the_retrieval_on_the_dataset_when_source_is_dataset(self) -> None:
        patched = _run_retrieval(EvalArgs(dataset="newsgroups", method="color", task="retrieval"))

        assert _printed_lines_starting(patched.print, "Evaluating") == [
            "Evaluating retrieval on newsgroups with color method (limited to 400 samples per split)..."
        ]

    def test_should_label_the_retrieval_results_documents_when_source_is_documents(self) -> None:
        with patch("builtins.print") as print_mock:
            _print_retrieval_results(
                EvalArgs(source="documents", method="hnsw"),
                _configured(**{"dataset.name": "newsgroups"}),
                _retrieval_evaluation(),
            )

        assert _printed_lines_starting(print_mock, "Dataset:") == ["Dataset: documents"]

    def test_should_announce_the_retrieval_on_documents_when_source_is_documents(self) -> None:
        patched = _run_retrieval(EvalArgs(source="documents", method="color", task="retrieval"))

        assert _printed_lines_starting(patched.print, "Evaluating") == [
            "Evaluating retrieval on documents with color method (limited to 400 samples per split)..."
        ]

    def test_should_evaluate_retrieval_over_the_document_corpus_when_source_is_documents(self) -> None:
        patched = _run_retrieval(EvalArgs(source="documents", method="color", task="retrieval"))

        assert patched.use_case_class.call_args.args[2] is patched.corpus_builder.return_value
