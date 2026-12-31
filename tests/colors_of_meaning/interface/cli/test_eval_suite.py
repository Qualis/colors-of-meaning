import shlex
from contextlib import ExitStack
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence
from unittest.mock import Mock, call, patch

import pytest
import tyro

from colors_of_meaning.application.use_case.evaluation_suite_use_case import (
    EvaluatedCell,
    EvaluationCell,
)
from colors_of_meaning.domain.model.chance_floor import ChanceFloor
from colors_of_meaning.domain.model.evaluation_result import EvaluationResult
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.infrastructure.ml.distance_calculator_factory import SINKHORN_SHORTLIST_SIZE
from colors_of_meaning.infrastructure.persistence.in_memory.in_memory_dataset_repository import (
    InMemoryDatasetRepository,
)
from colors_of_meaning.interface.cli.flag_resolution import resolve_flags
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig
from colors_of_meaning.interface.cli.eval_suite import (
    DEFAULT_METHODS,
    EvalSuiteArgs,
    main,
    _build_cells,
    _build_classifier,
    _build_color_classifier,
    _build_color_retriever,
    _build_evaluate_use_case_factory,
    _build_retrieval_factory_when_requested,
    _build_retrieval_use_case_factory,
    _build_retriever,
    _chance_floors,
    _print_table,
    _provenance_line,
    _result_row,
    _result_rows,
    _results_note,
    _write_report,
)


SUITE_MODULE = "colors_of_meaning.interface.cli.eval_suite"
OTHER_SPLITS_CONFIG = SynestheticConfig().with_overrides(
    {"dataset.train_split": "validation", "dataset.test_split": "train"}
)


def _resolved(args: EvalSuiteArgs, config: Optional[SynestheticConfig] = None) -> EvalSuiteArgs:
    return resolve_flags(args, SynestheticConfig() if config is None else config).args


AG_NEWS_FLOOR = ChanceFloor(
    accuracy=0.25, majority_class_accuracy=0.2625, mrr=0.4580, recall_at_k={1: 0.25, 5: 0.7629, 10: 0.9439}
)
IMDB_FLOOR = ChanceFloor(accuracy=0.5, majority_class_accuracy=0.5, mrr=0.6933, recall_at_k={1: 0.5})
COLOR_ROW_COLLABORATORS = (
    "QuantizedColorMapper",
    "EncodeDocumentUseCase",
    "ColorHistogramClassifier",
    "ColorHistogramRetriever",
)


def _evaluated_cell(dataset: str = "ag_news", budget=4000, bits=25.1, method: str = "color") -> EvaluatedCell:
    cell = EvaluationCell(dataset=dataset, method=method, distance="wasserstein", budget=budget)
    result = EvaluationResult(
        accuracy=0.83, macro_f1=0.82, recall_at_k={}, mrr=0.7, representation_bits_per_document=bits
    )
    return EvaluatedCell(cell=cell, result=result, seconds=12.3)


def _method_cell(method: str) -> EvaluationCell:
    return EvaluationCell(dataset="ag_news", method=method, distance="wasserstein", budget=4000)


def _evaluated_method_cell(method: str) -> EvaluatedCell:
    result = EvaluationResult(accuracy=0.82, macro_f1=0.81, recall_at_k={}, mrr=0.0)
    return EvaluatedCell(cell=_method_cell(method), result=result, seconds=5.0)


def _retrieval_evaluated_cell(method: str = "color", mrr: float = 0.9, recall=None) -> EvaluatedCell:
    recall_at_k = {5: 0.8} if recall is None else recall
    cell = EvaluationCell(
        dataset="ag_news",
        method=method,
        distance="wasserstein",
        budget=4000,
        supports_retrieval=True,
    )
    result = EvaluationResult(
        accuracy=0.83, macro_f1=0.82, recall_at_k={}, mrr=0.0, representation_bits_per_document=25.1
    )
    retrieval = EvaluationResult(accuracy=0.0, macro_f1=0.0, recall_at_k=recall_at_k, mrr=mrr)
    return EvaluatedCell(cell=cell, result=result, seconds=12.3, retrieval=retrieval)


def _tfidf_skipped_cell() -> EvaluatedCell:
    cell = EvaluationCell(
        dataset="ag_news",
        method="tfidf",
        distance="wasserstein",
        budget=4000,
        supports_retrieval=False,
    )
    result = EvaluationResult(accuracy=0.82, macro_f1=0.81, recall_at_k={}, mrr=0.0)
    return EvaluatedCell(
        cell=cell,
        result=result,
        seconds=5.0,
        retrieval_skip_reason="tfidf is classification-only; retrieval skipped",
    )


def _printed_lines(print_mock: Mock) -> List[str]:
    return [str(call.args[0]) for call in print_mock.call_args_list if call.args]


def _written_report_lines(
    tmp_path: Path, args: EvalSuiteArgs, floors: Optional[Dict[str, ChanceFloor]] = None, palette_size: int = 4096
) -> List[str]:
    output_path = tmp_path / "eval_results.md"
    cells = [_header_cell(method, args.task) for method in args.methods]
    resolved = _resolved(args)
    _write_report(
        str(output_path), cells, resolved, {"ag_news": AG_NEWS_FLOOR} if floors is None else floors, palette_size
    )
    return output_path.read_text(encoding="utf-8").splitlines()


def _header_cell(method: str, task: str) -> EvaluatedCell:
    return _retrieval_evaluated_cell(method) if task == "both" else _evaluated_method_cell(method)


def _header_lines(lines: List[str]) -> List[str]:
    return lines[: lines.index(_provenance_line())]


def _header_text(
    tmp_path: Path, args: EvalSuiteArgs, floors: Optional[Dict[str, ChanceFloor]] = None, palette_size: int = 4096
) -> str:
    return " ".join(_header_lines(_written_report_lines(tmp_path, args, floors, palette_size)))


def _chance_rows(rows: List[str]) -> List[str]:
    return [row for row in rows if "| chance |" in row]


def _row_methods(rows: List[str]) -> List[str]:
    return [row.split(" | ")[1] for row in rows[2:]]


def _in_memory_dataset(classes: int = 2) -> InMemoryDatasetRepository:
    samples = [
        EvaluationSample(text=f"{split} {index}", label=index % classes, split=split)
        for split in ("train", "test")
        for index in range(4)
    ]
    return InMemoryDatasetRepository(samples, [f"class-{label}" for label in range(classes)])


def _split_labelled_dataset() -> InMemoryDatasetRepository:
    labels_by_split = {"train": [0, 0, 0, 1], "test": [1, 1, 1, 0], "validation": [0, 1, 2, 2]}
    samples = [
        EvaluationSample(text=f"{split} {index}", label=label, split=split)
        for split, labels in labels_by_split.items()
        for index, label in enumerate(labels)
    ]
    return InMemoryDatasetRepository(samples, ["class-0", "class-1", "class-2"])


def _first_heading_after(lines: List[str], marker: str) -> str:
    start = lines.index(marker) + 1
    return next(line for line in lines[start:] if line.startswith("## "))


def _reproduce_line(lines: List[str]) -> str:
    return lines[lines.index("```bash") + 1]


def _written_reproduce_line(tmp_path: Path, args: EvalSuiteArgs) -> str:
    return _reproduce_line(_written_report_lines(tmp_path, args))


def _ranking_statements(lines: List[str]) -> List[str]:
    return [line for line in _header_lines(lines) if line.startswith("Color rows rank")]


class TestEvalSuiteArgs:
    def test_should_run_both_colour_controls_by_default_when_no_methods_are_given(self) -> None:
        assert EvalSuiteArgs().methods == ["color", "document_color", "document_code", "tfidf", "hnsw"]

    def test_should_share_the_default_methods_list_when_no_methods_are_given(self) -> None:
        assert EvalSuiteArgs().methods == DEFAULT_METHODS


class TestEvalSuiteHelpers:
    def test_should_build_one_cell_per_dataset(self) -> None:
        cells = _build_cells(_resolved(EvalSuiteArgs(datasets=["ag_news", "imdb", "newsgroups"], methods=["color"])))

        assert [cell.dataset for cell in cells] == ["ag_news", "imdb", "newsgroups"]

    def test_should_apply_uniform_budget_when_per_dataset_budgets_absent(self) -> None:
        cells = _build_cells(_resolved(EvalSuiteArgs(datasets=["ag_news", "imdb"], methods=["color"], budget=1500)))

        assert [cell.budget for cell in cells] == [1500, 1500]

    def test_should_apply_per_dataset_budgets_when_provided(self) -> None:
        cells = _build_cells(
            _resolved(
                EvalSuiteArgs(datasets=["ag_news", "imdb", "newsgroups"], methods=["color"], budgets=[4000, 600, 600])
            )
        )

        assert [cell.budget for cell in cells] == [4000, 600, 600]

    def test_should_build_one_cell_per_method_per_dataset(self) -> None:
        cells = _build_cells(_resolved(EvalSuiteArgs(datasets=["ag_news", "imdb"], methods=["color", "tfidf", "hnsw"])))

        assert [(cell.dataset, cell.method) for cell in cells] == [
            ("ag_news", "color"),
            ("ag_news", "tfidf"),
            ("ag_news", "hnsw"),
            ("imdb", "color"),
            ("imdb", "tfidf"),
            ("imdb", "hnsw"),
        ]

    def test_should_share_one_budget_across_methods_of_a_dataset(self) -> None:
        cells = _build_cells(
            _resolved(EvalSuiteArgs(datasets=["ag_news"], methods=["color", "tfidf", "hnsw"], budget=4000))
        )

        assert {cell.budget for cell in cells} == {4000}

    def test_should_mark_color_document_color_and_hnsw_as_retrieval_capable_when_building_cells(self) -> None:
        cells = _build_cells(_resolved(EvalSuiteArgs(datasets=["ag_news"], methods=list(DEFAULT_METHODS))))

        assert [cell.method for cell in cells if cell.supports_retrieval] == ["color", "document_color", "hnsw"]

    def test_should_produce_identical_cells_across_repeat_builds(self) -> None:
        args = _resolved(EvalSuiteArgs(datasets=["ag_news", "imdb"], methods=["color", "tfidf", "hnsw"]))

        assert _build_cells(args) == _build_cells(args)

    def test_should_build_tfidf_classifier_for_a_tfidf_cell(self) -> None:
        with patch("colors_of_meaning.interface.cli.eval_suite.TFIDFClassifier") as tfidf_class:
            classifier = _build_classifier(_method_cell("tfidf"), EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock())

        assert classifier is tfidf_class.return_value

    def test_should_build_hnsw_classifier_for_an_hnsw_cell(self) -> None:
        with patch("colors_of_meaning.interface.cli.eval_suite.HNSWClassifier") as hnsw_class:
            classifier = _build_classifier(_method_cell("hnsw"), EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock())

        assert classifier is hnsw_class.return_value

    def test_should_build_color_classifier_for_a_color_cell(self) -> None:
        with patch("colors_of_meaning.interface.cli.eval_suite._build_color_classifier") as build_color:
            classifier = _build_classifier(_method_cell("color"), EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock())

        assert classifier is build_color.return_value

    @pytest.mark.parametrize("method", ["document_color", "document_code"])
    def test_should_build_a_document_colour_classifier_when_the_cell_is_a_control(self, method: str) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch(f"{SUITE_MODULE}.DocumentColorRetrievalCore"))
            classifier_class = stack.enter_context(patch(f"{SUITE_MODULE}.DocumentColorClassifier"))

            classifier = _build_classifier(_method_cell(method), EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock())

        assert classifier is classifier_class.return_value

    def test_should_store_lab_colours_without_a_codebook_when_building_document_color(self) -> None:
        with ExitStack() as stack:
            core_class = stack.enter_context(patch(f"{SUITE_MODULE}.DocumentColorRetrievalCore"))
            stack.enter_context(patch(f"{SUITE_MODULE}.DocumentColorClassifier"))

            _build_classifier(_method_cell("document_color"), EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock())

        assert core_class.call_args.kwargs["codebook"] is None

    def test_should_store_palette_codes_with_the_loaded_codebook_when_building_document_code(self) -> None:
        codebook = Mock()
        with ExitStack() as stack:
            core_class = stack.enter_context(patch(f"{SUITE_MODULE}.DocumentColorRetrievalCore"))
            stack.enter_context(patch(f"{SUITE_MODULE}.DocumentColorClassifier"))

            _build_classifier(_method_cell("document_code"), EvalSuiteArgs(), Mock(), Mock(), Mock(), codebook)

        assert core_class.call_args.kwargs["codebook"] is codebook

    def test_should_vote_with_the_configured_neighbour_count_when_building_a_control(self) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch(f"{SUITE_MODULE}.DocumentColorRetrievalCore"))
            classifier_class = stack.enter_context(patch(f"{SUITE_MODULE}.DocumentColorClassifier"))

            _build_classifier(
                _method_cell("document_code"), EvalSuiteArgs(k_neighbors=7), Mock(), Mock(), Mock(), Mock()
            )

        assert classifier_class.call_args.kwargs["k"] == 7

    @pytest.mark.parametrize("build", [_build_classifier, _build_retriever])
    def test_should_refuse_a_color_cell_when_the_projector_and_codebook_were_not_loaded(
        self, build: Callable[..., object]
    ) -> None:
        with pytest.raises(ValueError, match="needs the projector and the codebook"):
            build(_method_cell("color"), EvalSuiteArgs(), SynestheticConfig(), Mock(), None, None)

    def test_should_refuse_a_colour_control_when_the_codebook_was_not_loaded(self) -> None:
        with pytest.raises(ValueError, match="needs the projector and the codebook"):
            _build_classifier(_method_cell("document_code"), EvalSuiteArgs(), SynestheticConfig(), Mock(), Mock(), None)

    def test_should_raise_for_an_unknown_classifier_method(self) -> None:
        with pytest.raises(ValueError, match="Unknown method"):
            _build_classifier(_method_cell("bogus"), EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock())

    def test_should_build_color_retriever_for_a_color_cell(self) -> None:
        with patch("colors_of_meaning.interface.cli.eval_suite._build_color_retriever") as build_color:
            retriever = _build_retriever(_method_cell("color"), EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock())

        assert retriever is build_color.return_value

    def test_should_build_embedding_retriever_for_an_hnsw_cell(self) -> None:
        with patch("colors_of_meaning.interface.cli.eval_suite.EmbeddingRetriever") as retriever_class:
            retriever = _build_retriever(_method_cell("hnsw"), EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock())

        assert retriever is retriever_class.return_value

    def test_should_raise_when_building_a_retriever_for_tfidf(self) -> None:
        with pytest.raises(ValueError, match="Retrieval not supported"):
            _build_retriever(_method_cell("tfidf"), EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock())

    def test_should_build_a_document_colour_retriever_when_the_cell_is_document_color(self) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch(f"{SUITE_MODULE}.DocumentColorRetrievalCore"))
            retriever_class = stack.enter_context(patch(f"{SUITE_MODULE}.DocumentColorRetriever"))

            retriever = _build_retriever(
                _method_cell("document_color"), EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock()
            )

        assert retriever is retriever_class.return_value

    def test_should_rank_lab_colours_without_a_codebook_when_building_the_document_color_retriever(self) -> None:
        with ExitStack() as stack:
            core_class = stack.enter_context(patch(f"{SUITE_MODULE}.DocumentColorRetrievalCore"))
            stack.enter_context(patch(f"{SUITE_MODULE}.DocumentColorRetriever"))

            _build_retriever(_method_cell("document_color"), EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock())

        assert core_class.call_args.kwargs["codebook"] is None

    def test_should_raise_when_building_a_retriever_for_document_code(self) -> None:
        with pytest.raises(ValueError, match="Retrieval not supported"):
            _build_retriever(_method_cell("document_code"), EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock())

    def test_should_build_color_histogram_retriever(self) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite.QuantizedColorMapper"))
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite.EncodeDocumentUseCase"))
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite.create_distance_calculator"))
            retriever_class = stack.enter_context(
                patch("colors_of_meaning.interface.cli.eval_suite.ColorHistogramRetriever")
            )

            retriever = _build_color_retriever(Mock(), Mock(), Mock(), Mock(), "wasserstein")

        assert retriever is retriever_class.return_value

    def test_should_build_retrieval_use_case_for_a_capable_cell(self) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite.create_dataset_repository"))
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite._build_retriever"))
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite.SklearnMetricsCalculator"))
            use_case_class = stack.enter_context(
                patch("colors_of_meaning.interface.cli.eval_suite.RetrievalEvaluateUseCase")
            )
            factory = _build_retrieval_use_case_factory(EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock())

            use_case = factory(_method_cell("color"))

        assert use_case is use_case_class.return_value

    def test_should_build_a_retrieval_factory_when_task_is_both(self) -> None:
        with patch("colors_of_meaning.interface.cli.eval_suite._build_retrieval_use_case_factory") as build:
            factory = _build_retrieval_factory_when_requested(
                EvalSuiteArgs(task="both"), Mock(), Mock(), Mock(), Mock()
            )

        assert factory is build.return_value

    def test_should_not_build_a_retrieval_factory_when_task_is_classification(self) -> None:
        factory = _build_retrieval_factory_when_requested(
            EvalSuiteArgs(task="classification"), Mock(), Mock(), Mock(), Mock()
        )

        assert factory is None

    def test_should_raise_when_per_dataset_budgets_length_mismatches_datasets(self) -> None:
        with pytest.raises(ValueError, match="one budget per dataset"):
            _build_cells(_resolved(EvalSuiteArgs(datasets=["ag_news", "imdb"], budgets=[4000])))

    def test_should_evaluate_on_the_repository_the_registry_builds_for_the_cells_dataset(self) -> None:
        with ExitStack() as stack:
            registry = stack.enter_context(patch(f"{SUITE_MODULE}.create_dataset_repository"))
            stack.enter_context(patch(f"{SUITE_MODULE}._build_classifier"))
            stack.enter_context(patch(f"{SUITE_MODULE}.SklearnMetricsCalculator"))
            use_case_class = stack.enter_context(patch(f"{SUITE_MODULE}.EvaluateUseCase"))
            factory = _build_evaluate_use_case_factory(EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock())

            factory(EvaluationCell(dataset="imdb", method="tfidf", distance="wasserstein", budget=4000))

        assert (registry.call_args_list, use_case_class.call_args.args[2]) == (
            [call("imdb")],
            registry.return_value,
        )

    def test_should_evaluate_each_cell_on_the_configured_splits_when_the_config_names_them(self) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch(f"{SUITE_MODULE}.create_dataset_repository"))
            stack.enter_context(patch(f"{SUITE_MODULE}._build_classifier"))
            stack.enter_context(patch(f"{SUITE_MODULE}.SklearnMetricsCalculator"))
            use_case_class = stack.enter_context(patch(f"{SUITE_MODULE}.EvaluateUseCase"))
            factory = _build_evaluate_use_case_factory(EvalSuiteArgs(), OTHER_SPLITS_CONFIG, Mock(), Mock(), Mock())

            factory(EvaluationCell(dataset="imdb", method="tfidf", distance="wasserstein", budget=4000))

        assert use_case_class.call_args.kwargs == {"train_split": "validation", "test_split": "train"}

    def test_should_retrieve_on_the_configured_splits_when_the_config_names_them(self) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch(f"{SUITE_MODULE}.create_dataset_repository"))
            stack.enter_context(patch(f"{SUITE_MODULE}._build_retriever"))
            stack.enter_context(patch(f"{SUITE_MODULE}.SklearnMetricsCalculator"))
            use_case_class = stack.enter_context(patch(f"{SUITE_MODULE}.RetrievalEvaluateUseCase"))
            factory = _build_retrieval_use_case_factory(EvalSuiteArgs(), OTHER_SPLITS_CONFIG, Mock(), Mock(), Mock())

            factory(EvaluationCell(dataset="newsgroups", method="hnsw", distance="cosine", budget=4000))

        assert use_case_class.call_args.kwargs == {"train_split": "validation", "test_split": "train"}

    def test_should_retrieve_from_the_repository_the_registry_builds_for_the_cells_dataset(self) -> None:
        with ExitStack() as stack:
            registry = stack.enter_context(patch(f"{SUITE_MODULE}.create_dataset_repository"))
            stack.enter_context(patch(f"{SUITE_MODULE}._build_retriever"))
            stack.enter_context(patch(f"{SUITE_MODULE}.SklearnMetricsCalculator"))
            use_case_class = stack.enter_context(patch(f"{SUITE_MODULE}.RetrievalEvaluateUseCase"))
            factory = _build_retrieval_use_case_factory(EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock())

            factory(EvaluationCell(dataset="newsgroups", method="hnsw", distance="cosine", budget=4000))

        assert (registry.call_args_list, use_case_class.call_args.args[2]) == (
            [call("newsgroups")],
            registry.return_value,
        )

    def test_should_name_the_supported_datasets_when_a_floor_is_asked_for_an_unknown_dataset(self) -> None:
        with pytest.raises(ValueError) as raised:
            _chance_floors(EvalSuiteArgs(datasets=["documents"], k_values=[1]), SynestheticConfig())

        assert str(raised.value) == "Unknown dataset: documents. Supported: ag_news, imdb, newsgroups"

    def test_should_build_color_histogram_classifier(self) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite.QuantizedColorMapper"))
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite.EncodeDocumentUseCase"))
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite.create_distance_calculator"))
            classifier_class = stack.enter_context(
                patch("colors_of_meaning.interface.cli.eval_suite.ColorHistogramClassifier")
            )

            classifier = _build_color_classifier(Mock(), Mock(), Mock(), Mock(), "wasserstein", 5)

        assert classifier is classifier_class.return_value

    def test_should_build_the_cells_distance_over_the_codebook_from_the_config_section_when_building_color_rows(
        self,
    ) -> None:
        codebook, config = Mock(), SynestheticConfig()
        with ExitStack() as stack:
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite.QuantizedColorMapper"))
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite.EncodeDocumentUseCase"))
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite.ColorHistogramClassifier"))
            factory = stack.enter_context(
                patch("colors_of_meaning.interface.cli.eval_suite.create_distance_calculator")
            )

            _build_color_classifier(Mock(), Mock(), codebook, config, "jensen_shannon", 5)

        factory.assert_called_once_with("jensen_shannon", codebook, config.distance)

    @pytest.mark.parametrize("build", [_build_classifier, _build_retriever])
    def test_should_build_the_distance_the_cell_names_when_building_a_color_cell(
        self, build: Callable[..., object]
    ) -> None:
        codebook, config = Mock(), SynestheticConfig()
        cell = EvaluationCell(dataset="ag_news", method="color", distance="cosine", budget=4000)
        with ExitStack() as stack:
            for patched_name in COLOR_ROW_COLLABORATORS:
                stack.enter_context(patch(f"{SUITE_MODULE}.{patched_name}"))
            factory = stack.enter_context(patch(f"{SUITE_MODULE}.create_distance_calculator"))

            build(cell, EvalSuiteArgs(), config, Mock(), Mock(), codebook)

        factory.assert_called_once_with("cosine", codebook, config.distance)

    def test_should_build_evaluate_use_case_for_a_cell(self) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite.create_dataset_repository"))
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite._build_color_classifier"))
            stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite.SklearnMetricsCalculator"))
            use_case_class = stack.enter_context(patch("colors_of_meaning.interface.cli.eval_suite.EvaluateUseCase"))
            factory = _build_evaluate_use_case_factory(EvalSuiteArgs(), Mock(), Mock(), Mock(), Mock())

            use_case = factory(_evaluated_cell().cell)

        assert use_case is use_case_class.return_value


class TestEvalSuiteReporting:
    def test_should_follow_provenance_with_results_when_writing_the_suite_report(self, tmp_path: Path) -> None:
        lines = _written_report_lines(tmp_path, EvalSuiteArgs())

        assert _first_heading_after(lines, _provenance_line()) == "## Results"

    def test_should_list_every_flag_at_the_value_the_run_used_when_writing_the_reproduce_line(
        self, tmp_path: Path
    ) -> None:
        args = EvalSuiteArgs(
            datasets=["ag_news", "imdb"], methods=["color", "tfidf"], distance="wasserstein", budgets=[4000, 600]
        )

        assert _written_reproduce_line(tmp_path, args) == (
            "tox -e eval_suite -- --config configs/agnews_full.yaml --datasets ag_news imdb --methods color tfidf "
            "--distance wasserstein --task classification --budget 4000 --budgets 4000 600 --k-values 1 5 10 "
            "--model-path artifacts/models/projector.pth --codebook-name codebook_4096 --mapper-type unconstrained "
            "--k-neighbors 5 --output-path reports/eval_results.md"
        )

    def test_should_parse_back_to_the_resolved_args_when_reading_the_reproduce_line(self, tmp_path: Path) -> None:
        args = EvalSuiteArgs(task="both", k_values=[1, 5], mapper_type="supervised", output_path="out/eval.md")

        tokens = shlex.split(_written_reproduce_line(tmp_path, args))

        assert (tokens[:4], tyro.cli(EvalSuiteArgs, args=tokens[4:])) == (
            ["tox", "-e", "eval_suite", "--"],
            _resolved(args),
        )

    def test_should_report_no_distance_when_method_is_tfidf(self) -> None:
        row = _result_row(_evaluated_method_cell("tfidf"))

        assert "| ag_news | tfidf | n/a |" in row

    @pytest.mark.parametrize("method", ["document_color", "document_code"])
    def test_should_report_euclidean_distance_when_method_is_a_colour_control(self, method: str) -> None:
        row = _result_row(_evaluated_method_cell(method))

        assert f"| ag_news | {method} | euclidean |" in row

    def test_should_report_cosine_distance_when_method_is_hnsw(self) -> None:
        row = _result_row(_evaluated_method_cell("hnsw"))

        assert "| ag_news | hnsw | cosine |" in row

    def test_should_name_jensen_shannon_in_the_header_when_suite_ranks_by_jensen_shannon(self, tmp_path: Path) -> None:
        lines = _written_report_lines(tmp_path, EvalSuiteArgs(distance="jensen_shannon"))

        assert _ranking_statements(lines) == [
            "Color rows rank every training document by jensen_shannon distance between the smoothed histograms; "
            "a distance tie goes to the earlier training document."
        ]

    def test_should_name_exact_earth_mover_distance_in_the_header_when_suite_ranks_by_wasserstein(
        self, tmp_path: Path
    ) -> None:
        lines = _written_report_lines(tmp_path, EvalSuiteArgs(distance="wasserstein"))

        assert _ranking_statements(lines) == [
            "Color rows rank every training document by exact Earth-Mover distance over the colors each document "
            "uses; a distance tie goes to the earlier training document."
        ]

    def test_should_state_that_sinkhorn_ranks_only_the_exact_earth_mover_shortlist_when_suite_ranks_by_sinkhorn(
        self, tmp_path: Path
    ) -> None:
        lines = _written_report_lines(tmp_path, EvalSuiteArgs(distance="sinkhorn"))

        assert _ranking_statements(lines) == [
            "Color rows rank by entropic (Sinkhorn) Earth-Mover distance only the training documents whose "
            f"histograms are among the {SINKHORN_SHORTLIST_SIZE} nearest distinct histograms by exact Earth-Mover "
            "distance, so the ranking is approximate; a distance tie goes to the earlier training document."
        ]

    def test_should_state_the_neighbour_count_as_search_depth_when_it_exceeds_the_sinkhorn_shortlist(
        self, tmp_path: Path
    ) -> None:
        header = _header_text(tmp_path, EvalSuiteArgs(distance="sinkhorn", k_neighbors=150))

        assert "among the 150 nearest distinct histograms" in header

    def test_should_ignore_retrieval_depths_when_the_suite_runs_classification_only(self, tmp_path: Path) -> None:
        header = _header_text(tmp_path, EvalSuiteArgs(distance="sinkhorn", k_values=[1, 5, 150]))

        assert f"among the {SINKHORN_SHORTLIST_SIZE} nearest distinct histograms by" in header

    def test_should_state_the_retrieval_depth_apart_when_it_differs_from_the_classification_depth(
        self, tmp_path: Path
    ) -> None:
        header = _header_text(tmp_path, EvalSuiteArgs(distance="sinkhorn", task="both", k_values=[1, 5, 150]))

        assert f"among the {SINKHORN_SHORTLIST_SIZE} (150 in retrieval) nearest distinct histograms" in header

    def test_should_state_one_depth_when_retrieval_searches_as_deep_as_classification(self, tmp_path: Path) -> None:
        header = _header_text(tmp_path, EvalSuiteArgs(distance="sinkhorn", task="both", k_values=[1, 5, 10]))

        assert f"among the {SINKHORN_SHORTLIST_SIZE} nearest distinct histograms by" in header

    @pytest.mark.parametrize(
        "retired_phrase", ["shortlist", "re-rank", "approximate HNSW", "ties keep their cosine order"]
    )
    def test_should_not_describe_the_retired_colour_shortlist_when_every_method_runs(
        self, tmp_path: Path, retired_phrase: str
    ) -> None:
        assert retired_phrase not in _header_text(tmp_path, EvalSuiteArgs(task="both"))

    @pytest.mark.parametrize(
        "phrase",
        [
            "Color rows vote for the most common label among the 5 nearest; a label tie goes to the label met first.",
            "The document_color control embeds the whole text, maps it through the projector to one color and "
            "stores that color as three float32.",
            "stores that color as its 12-bit palette code.",
            "Each control row ranks every training document by Euclidean Lab distance, which between one-color "
            "documents is the Earth-Mover distance",
            "a label tie goes to the smaller summed distance, then the lower label",
            "document_code often votes with more than 5, and it is classification-only",
            "ranks the full 384-dim whole-text embedding by approximate cosine similarity (HNSW)",
            "logistic regression over a 5,000-term TF-IDF vocabulary, not a vote",
            "Each whole-text row (document_color, document_code, hnsw) sees at most 256 word-pieces of its "
            "document, while the color histogram sees every sentence",
            "Each control row gives it a whole text, as in training, while the color histogram feeds it sentences.",
            "The projector was trained with labels on whole-text embeddings",
            "That may favor the controls, as truncation may favor the histogram.",
            "MRR is truncated at depth 10",
            "Macro-F1 is not computed for chance.",
            "the size of the representation each method compares per training document, not the memory of its "
            "evaluation index: 12 bits per sentence code for color, three float32 for document_color, one 12-bit "
            "code for document_code, none for tfidf (n/a), 384 float32 for hnsw.",
            "Color evaluation keeps a dense 4,096-bin histogram per training document.",
            "Committed evidence for the methods color, document_color, document_code, tfidf, hnsw, plus a chance "
            "row per dataset, at a matched sample budget and split.",
        ],
    )
    def test_should_define_each_row_above_the_provenance_line_when_every_method_runs(
        self, tmp_path: Path, phrase: str
    ) -> None:
        assert phrase in _header_text(tmp_path, EvalSuiteArgs(task="both"))

    def test_should_use_the_configured_neighbour_count_when_defining_the_votes(self, tmp_path: Path) -> None:
        assert "among the 7 nearest" in _header_text(tmp_path, EvalSuiteArgs(k_neighbors=7))

    def test_should_not_mention_the_colour_controls_above_the_table_when_they_do_not_run(self, tmp_path: Path) -> None:
        args = EvalSuiteArgs(methods=["color", "tfidf", "hnsw"], task="both")

        assert "document_c" not in _header_text(tmp_path, args)

    def test_should_define_only_the_control_that_runs_when_one_control_runs(self, tmp_path: Path) -> None:
        assert "document_code" not in _header_text(tmp_path, EvalSuiteArgs(methods=["color", "document_color"]))

    def test_should_list_only_the_whole_text_rows_that_run_when_stating_truncation(self, tmp_path: Path) -> None:
        header = _header_text(tmp_path, EvalSuiteArgs(methods=["color", "hnsw"]))

        assert "Each whole-text row (hnsw) sees at most 256 word-pieces" in header

    def test_should_omit_the_truncation_caveat_when_the_color_method_does_not_run(self, tmp_path: Path) -> None:
        assert "256 word-pieces" not in _header_text(tmp_path, EvalSuiteArgs(methods=["document_color", "hnsw"]))

    def test_should_omit_the_projector_caveat_when_no_colour_control_runs(self, tmp_path: Path) -> None:
        assert "The projector was trained" not in _header_text(tmp_path, EvalSuiteArgs(methods=["color", "hnsw"]))

    def test_should_define_chance_by_accuracy_alone_when_retrieval_is_not_reported(self, tmp_path: Path) -> None:
        header = _header_text(tmp_path, EvalSuiteArgs(task="classification"))

        assert "The chance row is the exact expectation of uniformly random labels, scored as every row is." in header

    def test_should_not_define_ranking_floors_when_retrieval_is_not_reported(self, tmp_path: Path) -> None:
        assert "MRR is truncated" not in _header_text(tmp_path, EvalSuiteArgs(task="classification"))

    def test_should_round_the_code_bits_to_one_decimal_when_the_palette_is_not_a_power_of_two(
        self, tmp_path: Path
    ) -> None:
        assert "10.0 bits per sentence code for color" in _header_text(tmp_path, EvalSuiteArgs(), palette_size=1000)

    def test_should_omit_the_chance_definition_when_no_floor_is_computed(self, tmp_path: Path) -> None:
        assert "The chance row is" not in _header_text(tmp_path, EvalSuiteArgs(), floors={})

    def test_should_state_the_code_bits_of_the_loaded_palette_when_it_is_not_4096_colours(self, tmp_path: Path) -> None:
        assert "10 bits per sentence code for color" in _header_text(tmp_path, EvalSuiteArgs(), palette_size=1024)

    def test_should_state_the_bin_count_of_the_loaded_palette_when_it_is_not_4096_colours(self, tmp_path: Path) -> None:
        header = _header_text(tmp_path, EvalSuiteArgs(), palette_size=1024)

        assert "Color evaluation keeps a dense 1,024-bin histogram per training document." in header

    def test_should_name_no_ranking_distance_in_the_header_when_suite_runs_no_color_method(
        self, tmp_path: Path
    ) -> None:
        lines = _written_report_lines(tmp_path, EvalSuiteArgs(methods=["tfidf", "hnsw"], distance="wasserstein"))

        assert _ranking_statements(lines) == []

    def test_should_format_budget_as_full_when_cell_budget_is_none(self) -> None:
        row = _result_row(_evaluated_cell(budget=None))

        assert "| full |" in row

    def test_should_format_bits_as_not_available_when_absent(self) -> None:
        row = _result_row(_evaluated_cell(bits=None))

        assert "| 0.8200 | n/a |" in row

    def test_should_format_bits_per_document_to_one_decimal_when_they_are_fractional(self) -> None:
        row = _result_row(_evaluated_cell(bits=25.14))

        assert "| 0.8200 | 25.1 |" in row

    def test_should_format_bits_per_document_without_decimals_when_they_are_whole(self) -> None:
        row = _result_row(_evaluated_cell(bits=12.0))

        assert "| 0.8200 | 12 |" in row

    def test_should_head_the_bits_column_as_bits_per_document_when_writing_rows(self) -> None:
        header = _result_rows([_evaluated_cell("ag_news")], {})[0]

        assert "| bits/doc |" in header

    def test_should_record_library_versions_in_provenance(self) -> None:
        assert "numpy" in _provenance_line()

    def test_should_emit_per_dataset_budgets_in_reproduce_command(self, tmp_path: Path) -> None:
        command = _written_reproduce_line(tmp_path, EvalSuiteArgs(datasets=["ag_news", "imdb"], budgets=[4000, 600]))

        assert "--budgets 4000 600" in command

    def test_should_emit_uniform_budget_in_reproduce_command_when_no_per_dataset_budgets(self, tmp_path: Path) -> None:
        command = _written_reproduce_line(tmp_path, EvalSuiteArgs(datasets=["ag_news"], budget=1500))

        assert "--budget 1500 --budgets None" in command

    def test_should_write_a_result_row_per_cell(self, tmp_path: Path) -> None:
        output_path = tmp_path / "eval_results.md"

        _write_report(
            str(output_path),
            [_evaluated_cell("ag_news"), _evaluated_cell("imdb")],
            _resolved(EvalSuiteArgs()),
            {},
            4096,
        )

        rendered = output_path.read_text()
        rows_present = [name for name in ("ag_news", "imdb") if f"| {name} | color | wasserstein |" in rendered]
        assert rows_present == ["ag_news", "imdb"]

    def test_should_print_result_rows(self) -> None:
        with patch("builtins.print") as print_mock:
            _print_table([_evaluated_cell("ag_news")], {})

        assert any(line.startswith("| ag_news | color | wasserstein |") for line in _printed_lines(print_mock))

    def test_should_not_surface_a_constant_mrr_column_in_results(self) -> None:
        header = _result_rows([_evaluated_cell("ag_news")], {})[0]

        assert "mrr" not in header

    def test_should_add_mrr_column_when_retrieval_is_reported(self) -> None:
        header = _result_rows([_retrieval_evaluated_cell()], {})[0]

        assert "mrr" in header

    def test_should_render_real_mrr_for_a_color_retrieval_row(self) -> None:
        row = _result_row(_retrieval_evaluated_cell(mrr=0.9123), retrieval_reported=True)

        assert "0.9123" in row

    def test_should_render_recall_at_k_for_a_color_retrieval_row(self) -> None:
        row = _result_row(_retrieval_evaluated_cell(recall={5: 0.8, 10: 0.6}), retrieval_reported=True)

        assert "5:0.8000 10:0.6000" in row

    def test_should_render_not_available_retrieval_for_a_skipped_tfidf_row(self) -> None:
        row = _result_row(_tfidf_skipped_cell(), retrieval_reported=True)

        assert "| n/a | n/a |" in row

    def test_should_render_not_available_recall_when_recall_at_k_is_empty(self) -> None:
        row = _result_row(_retrieval_evaluated_cell(mrr=0.9, recall={}), retrieval_reported=True)

        assert "| 0.9000 | n/a |" in row

    def test_should_state_tfidf_skip_reason_in_note_when_retrieval_reported(self) -> None:
        note = _results_note(DEFAULT_METHODS, True, {})

        assert "shown as n/a for the classification-only methods (document_code, tfidf)." in note

    def test_should_name_the_retrieval_capable_methods_that_ran_when_retrieval_reported(self) -> None:
        note = _results_note(["color", "tfidf"], True, {})

        assert "recall@k for the retrieval-capable methods (color)." in note

    def test_should_explain_why_document_code_is_classification_only_when_retrieval_reported(self) -> None:
        assert "documents that share a palette code tie" in _results_note(DEFAULT_METHODS, True, {})

    def test_should_not_mention_document_code_in_the_note_when_it_does_not_run(self) -> None:
        assert "document_code" not in _results_note(["color", "tfidf", "hnsw"], True, {})

    def test_should_state_that_no_method_ranks_when_only_classification_methods_run(self) -> None:
        note = _results_note(["tfidf"], True, {})

        assert note.startswith("Classification metrics for every method; no method run here supports retrieval.")

    def test_should_name_the_neighbour_count_when_building_the_reproduce_command(self, tmp_path: Path) -> None:
        assert "--k-neighbors 7" in _written_reproduce_line(tmp_path, EvalSuiteArgs(k_neighbors=7))

    def test_should_skip_no_retrieval_cells_in_the_note_when_every_method_ranks(self) -> None:
        assert "skipped" not in _results_note(["color", "hnsw"], True, {})

    def test_should_state_classification_only_note_when_retrieval_not_reported(self) -> None:
        assert "measured separately" in _results_note(DEFAULT_METHODS, False, {})

    def test_should_name_each_dataset_majority_class_accuracy_when_floors_are_given(self) -> None:
        note = _results_note(DEFAULT_METHODS, True, {"ag_news": AG_NEWS_FLOOR, "imdb": IMDB_FLOOR})

        assert "label scores ag_news 0.2625, imdb 0.5000." in note

    def test_should_omit_the_majority_class_sentence_when_there_are_no_floors(self) -> None:
        assert "most frequent" not in _results_note(DEFAULT_METHODS, True, {})

    def test_should_emit_methods_in_reproduce_command(self, tmp_path: Path) -> None:
        command = _written_reproduce_line(tmp_path, EvalSuiteArgs(methods=["color", "hnsw"]))

        assert "--methods color hnsw" in command

    def test_should_emit_task_both_in_reproduce_command_when_retrieval_requested(self, tmp_path: Path) -> None:
        command = _written_reproduce_line(tmp_path, EvalSuiteArgs(task="both", k_values=[1, 5]))

        assert "--task both" in command

    def test_should_name_the_classification_task_in_reproduce_command_when_classification_only(
        self, tmp_path: Path
    ) -> None:
        command = _written_reproduce_line(tmp_path, EvalSuiteArgs(task="classification"))

        assert "--task classification" in command


class TestEvalSuiteChanceRows:
    def test_should_place_one_chance_row_after_each_dataset_method_rows_when_floors_are_given(self) -> None:
        cells = [_evaluated_cell("ag_news"), _evaluated_cell("ag_news", method="hnsw"), _evaluated_cell("imdb")]

        rows = _result_rows(cells, {"ag_news": AG_NEWS_FLOOR, "imdb": IMDB_FLOOR})

        assert _row_methods(rows) == ["color", "hnsw", "chance", "color", "chance"]

    def test_should_write_the_floor_accuracy_and_not_available_cells_when_classification_only(self) -> None:
        rows = _result_rows([_evaluated_cell("ag_news")], {"ag_news": AG_NEWS_FLOOR})

        assert _chance_rows(rows) == ["| ag_news | chance | n/a | 4000 | 0.2500 | n/a | n/a | n/a |"]

    def test_should_write_the_ranking_floors_when_retrieval_is_reported(self) -> None:
        rows = _result_rows([_retrieval_evaluated_cell()], {"ag_news": AG_NEWS_FLOOR})

        assert _chance_rows(rows) == [
            "| ag_news | chance | n/a | 4000 | 0.2500 | n/a | n/a | 0.4580 | 1:0.2500 5:0.7629 10:0.9439 | n/a |"
        ]

    def test_should_write_no_chance_row_when_a_dataset_has_no_floor(self) -> None:
        rows = _result_rows([_evaluated_cell("ag_news")], {})

        assert _chance_rows(rows) == []

    def test_should_compute_one_floor_per_dataset_when_budgets_differ_by_dataset(self) -> None:
        args = EvalSuiteArgs(datasets=["ag_news", "imdb"], budgets=[4000, 600], k_values=[1, 5])
        with ExitStack() as stack:
            stack.enter_context(patch(f"{SUITE_MODULE}.create_dataset_repository"))
            use_case_class = stack.enter_context(patch(f"{SUITE_MODULE}.ChanceFloorUseCase"))

            _chance_floors(args, SynestheticConfig())

        assert [call.kwargs for call in use_case_class.return_value.execute.call_args_list] == [
            {"k_values": [1, 5], "max_samples": 4000, "seed": 42},
            {"k_values": [1, 5], "max_samples": 600, "seed": 42},
        ]

    def test_should_build_each_floor_from_its_own_dataset_adapter_when_several_datasets_run(self) -> None:
        with patch(f"{SUITE_MODULE}.create_dataset_repository", return_value=_in_memory_dataset()) as setup_dataset:
            _chance_floors(EvalSuiteArgs(datasets=["ag_news", "imdb"], k_values=[1]), SynestheticConfig())

        assert setup_dataset.call_args_list == [call("ag_news"), call("imdb")]

    def test_should_compute_each_floor_from_its_own_labels_when_datasets_differ(self) -> None:
        datasets = {"ag_news": _in_memory_dataset(classes=2), "imdb": _in_memory_dataset(classes=3)}
        with patch(f"{SUITE_MODULE}.create_dataset_repository", side_effect=datasets.__getitem__):
            floors = _chance_floors(EvalSuiteArgs(datasets=["ag_news", "imdb"], k_values=[1]), SynestheticConfig())

        assert floors == {
            "ag_news": ChanceFloor.from_labels([0, 1, 0, 1], [0, 1, 0, 1], [1]),
            "imdb": ChanceFloor.from_labels([0, 1, 2, 0], [0, 1, 2, 0], [1]),
        }

    def test_should_key_each_floor_by_its_dataset_when_several_datasets_run(self) -> None:
        with patch(f"{SUITE_MODULE}.create_dataset_repository", return_value=_in_memory_dataset()):
            floors = _chance_floors(EvalSuiteArgs(datasets=["ag_news", "imdb"], k_values=[1]), SynestheticConfig())

        assert list(floors) == ["ag_news", "imdb"]

    def test_should_compute_the_floor_from_the_configured_splits_when_the_config_names_them(self) -> None:
        with patch(f"{SUITE_MODULE}.create_dataset_repository", return_value=_split_labelled_dataset()):
            floors = _chance_floors(EvalSuiteArgs(datasets=["ag_news"], k_values=[1]), OTHER_SPLITS_CONFIG)

        assert floors["ag_news"] == ChanceFloor.from_labels([0, 1, 2, 2], [0, 0, 0, 1], [1])

    def test_should_compute_the_floor_with_the_configured_seed(self) -> None:
        args = EvalSuiteArgs(datasets=["ag_news"], k_values=[1])
        with ExitStack() as stack:
            stack.enter_context(patch(f"{SUITE_MODULE}.create_dataset_repository"))
            use_case_class = stack.enter_context(patch(f"{SUITE_MODULE}.ChanceFloorUseCase"))

            _chance_floors(args, SynestheticConfig().with_overrides({"training.seed": 7}))

        assert use_case_class.return_value.execute.call_args.kwargs["seed"] == 7

    def test_should_compute_the_floor_from_the_dataset_labels_when_one_dataset_runs(self) -> None:
        with patch(f"{SUITE_MODULE}.create_dataset_repository", return_value=_in_memory_dataset()):
            floors = _chance_floors(EvalSuiteArgs(datasets=["ag_news"], k_values=[1]), SynestheticConfig())

        assert floors["ag_news"] == ChanceFloor.from_labels([0, 1, 0, 1], [0, 1, 0, 1], [1])


def _loaded_codebook() -> Mock:
    return Mock(return_value=Mock(num_bins=4096))


def _run_main(
    tmp_path: Path,
    evaluated: List[EvaluatedCell],
    task: str = "classification",
    config: Optional[SynestheticConfig] = None,
    load_color_mapper: Optional[Mock] = None,
    methods: Sequence[str] = ("color",),
    load_codebook: Optional[Mock] = None,
) -> Mock:
    output_path = tmp_path / "eval_results.md"
    args = EvalSuiteArgs(
        datasets=["ag_news"],
        methods=list(methods),  # type: ignore[arg-type]
        task=task,  # type: ignore[arg-type]
        model_path="model.pth",
        codebook_name="codebook_64",
        mapper_type="supervised",
        output_path=str(output_path),
    )
    with ExitStack() as stack:
        stack.enter_context(patch(f"{SUITE_MODULE}.SynestheticConfig")).from_yaml.return_value = (
            SynestheticConfig() if config is None else config
        )
        stack.enter_context(patch(f"{SUITE_MODULE}.SentenceEmbeddingAdapter"))
        stack.enter_context(patch(f"{SUITE_MODULE}.load_color_mapper", load_color_mapper or Mock()))
        stack.enter_context(patch(f"{SUITE_MODULE}.load_codebook", load_codebook or _loaded_codebook()))
        stack.enter_context(patch(f"{SUITE_MODULE}._build_evaluate_use_case_factory"))
        stack.enter_context(patch(f"{SUITE_MODULE}.create_dataset_repository", return_value=_in_memory_dataset()))
        suite_class = stack.enter_context(patch(f"{SUITE_MODULE}.EvaluationSuiteUseCase"))
        suite_class.return_value.execute.return_value = evaluated
        stack.enter_context(patch("builtins.print"))
        main(args)
    return suite_class


class TestEvalSuiteMain:
    def test_should_load_the_projector_of_the_requested_type_from_the_model_path_when_main_runs(
        self, tmp_path: Path
    ) -> None:
        load_color_mapper = Mock()

        _run_main(tmp_path, [_evaluated_cell("ag_news")], load_color_mapper=load_color_mapper)

        load_color_mapper.assert_called_once_with("supervised", SynestheticConfig(), "model.pth")

    def test_should_exit_with_a_usage_error_when_the_mapper_type_is_unknown(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(EvalSuiteArgs, args=["--mapper-type", "plain"])

        assert exited.value.code == 2

    @pytest.mark.parametrize(
        "flags",
        [
            ["--datasets", "ag_news", "documents"],
            ["--methods", "color", "colour"],
            ["--distance", "exact"],
        ],
    )
    def test_should_exit_with_a_usage_error_when_a_sweep_axis_names_an_unknown_value(self, flags: List[str]) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(EvalSuiteArgs, args=flags)

        assert exited.value.code == 2

    def test_should_read_every_listed_dataset_and_method_when_parsing_the_sweep_axes(self) -> None:
        args = tyro.cli(EvalSuiteArgs, args=["--datasets", "newsgroups", "imdb", "--methods", "hnsw", "document_code"])

        assert (args.datasets, args.methods) == (["newsgroups", "imdb"], ["hnsw", "document_code"])

    def test_should_load_neither_the_projector_nor_the_codebook_when_only_tfidf_runs(self, tmp_path: Path) -> None:
        load_color_mapper, load_codebook = Mock(), Mock()

        _run_main(
            tmp_path,
            [_evaluated_method_cell("tfidf")],
            methods=["tfidf"],
            load_color_mapper=load_color_mapper,
            load_codebook=load_codebook,
        )

        assert (load_color_mapper.mock_calls, load_codebook.mock_calls) == ([], [])

    def test_should_write_the_tfidf_row_when_only_tfidf_runs(self, tmp_path: Path) -> None:
        _run_main(tmp_path, [_evaluated_method_cell("tfidf")], methods=["tfidf"])

        assert "| ag_news | tfidf | n/a | 4000 | 0.8200 | 0.8100 | n/a | 5.0 |" in (
            (tmp_path / "eval_results.md").read_text().splitlines()
        )

    def test_should_define_only_the_tfidf_representation_when_only_tfidf_runs(self, tmp_path: Path) -> None:
        _run_main(tmp_path, [_evaluated_method_cell("tfidf")], methods=["tfidf"])

        assert (
            "The bits/doc column is the size of the representation each method compares per training document, not "
            "the memory of its evaluation index: none for tfidf (n/a)."
        ) in (tmp_path / "eval_results.md").read_text().splitlines()

    def test_should_load_neither_the_projector_nor_the_codebook_when_only_tfidf_and_hnsw_run(
        self, tmp_path: Path
    ) -> None:
        load_color_mapper, load_codebook = Mock(), Mock()

        _run_main(
            tmp_path,
            [_evaluated_method_cell("tfidf"), _evaluated_method_cell("hnsw")],
            methods=["tfidf", "hnsw"],
            load_color_mapper=load_color_mapper,
            load_codebook=load_codebook,
        )

        assert (load_color_mapper.mock_calls, load_codebook.mock_calls) == ([], [])

    @pytest.mark.parametrize("colour_method", ["color", "document_color", "document_code"])
    def test_should_load_the_named_codebook_once_when_a_colour_method_runs_beside_tfidf(
        self, tmp_path: Path, colour_method: str
    ) -> None:
        load_codebook = _loaded_codebook()

        _run_main(
            tmp_path,
            [_evaluated_method_cell("tfidf"), _evaluated_method_cell(colour_method)],
            methods=["tfidf", colour_method],
            load_codebook=load_codebook,
        )

        load_codebook.assert_called_once_with("codebook_64")

    @pytest.mark.parametrize("colour_method", ["color", "document_color", "document_code"])
    def test_should_load_the_projector_once_when_a_colour_method_runs_beside_tfidf(
        self, tmp_path: Path, colour_method: str
    ) -> None:
        load_color_mapper = Mock()

        _run_main(
            tmp_path,
            [_evaluated_method_cell("tfidf"), _evaluated_method_cell(colour_method)],
            methods=["tfidf", colour_method],
            load_color_mapper=load_color_mapper,
        )

        load_color_mapper.assert_called_once_with("supervised", SynestheticConfig(), "model.pth")

    def test_should_exit_with_a_usage_error_when_the_retired_codebook_path_flag_is_given(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(EvalSuiteArgs, args=["--codebook-path", "codebook_4096"])

        assert exited.value.code == 2

    def test_should_write_report_when_cells_are_evaluated(self, tmp_path: Path) -> None:
        _run_main(tmp_path, [_evaluated_cell("ag_news")])

        assert (tmp_path / "eval_results.md").exists()

    def test_should_write_evaluated_cell_into_report(self, tmp_path: Path) -> None:
        _run_main(tmp_path, [_evaluated_cell("ag_news")])

        assert "| ag_news | color | wasserstein |" in (tmp_path / "eval_results.md").read_text()

    def test_should_write_the_chance_row_into_report_when_main_runs(self, tmp_path: Path) -> None:
        _run_main(tmp_path, [_evaluated_cell("ag_news")])

        assert (
            "| ag_news | chance | n/a | 4000 | 0.5000 | n/a | n/a | n/a |" in (tmp_path / "eval_results.md").read_text()
        )

    def test_should_pass_a_retrieval_factory_to_the_suite_when_task_is_both(self, tmp_path: Path) -> None:
        suite_class = _run_main(tmp_path, [_evaluated_cell("ag_news")], task="both")

        assert suite_class.call_args.kwargs["retrieval_use_case_factory"] is not None

    def test_should_rank_the_color_cells_by_the_configured_distance_when_the_flag_is_omitted(
        self, tmp_path: Path
    ) -> None:
        config = SynestheticConfig().with_overrides({"distance.metric": "jensen_shannon"})

        suite_class = _run_main(tmp_path, [_evaluated_cell("ag_news")], config=config)

        assert [cell.distance for cell in suite_class.return_value.execute.call_args.args[0]] == ["jensen_shannon"]

    def test_should_record_the_configured_distance_when_the_distance_flag_is_omitted(self, tmp_path: Path) -> None:
        config = SynestheticConfig().with_overrides({"distance.metric": "jensen_shannon"})

        _run_main(tmp_path, [_evaluated_cell("ag_news")], config=config)

        assert "--distance jensen_shannon " in _reproduce_line((tmp_path / "eval_results.md").read_text().splitlines())
