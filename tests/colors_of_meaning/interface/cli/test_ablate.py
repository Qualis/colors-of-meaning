import json
from contextlib import ExitStack
from pathlib import Path
from typing import List, Optional, Tuple
from unittest.mock import Mock, patch

import numpy as np
import pytest
import tyro
from assertpy import assert_that

from colors_of_meaning.domain.model.ablation_result import AblationResult
from colors_of_meaning.domain.model.evaluation_result import EvaluationResult
from colors_of_meaning.interface.cli.ablate import (
    AblateArgs,
    MAX_STRUCTURE_SAMPLES,
    main,
    _build_classifier_factory,
    _parse_codebook_specification,
    _structure_sample_budget,
)
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig

RUN_CONFIG = SynestheticConfig().with_overrides({"dataset.max_samples": 100})


def _scripted_results() -> List[AblationResult]:
    result = EvaluationResult(accuracy=0.81, macro_f1=0.79, recall_at_k={}, mrr=0.7)
    return [
        AblationResult("grid4096", "wasserstein", result, -0.6),
        AblationResult("grid4096", "cosine", result, -0.55),
    ]


def _run_main(
    tmp_path: Path,
    scripted_results: List[AblationResult],
    distance: Tuple[str, ...] = ("wasserstein", "cosine"),
    dataset_name: Optional[str] = None,
    config: SynestheticConfig = RUN_CONFIG,
    mapper_type: str = "unconstrained",
    load_color_mapper: Optional[Mock] = None,
) -> Tuple[Mock, Path, Mock, Mock]:
    output_path = tmp_path / "sweep.json"
    args = AblateArgs(
        config="configs/base.yaml",
        dataset=dataset_name,
        distance=list(distance),
        model_path="model.pth",
        mapper_type=mapper_type,
        output_path=str(output_path),
    )
    with ExitStack() as stack:
        stack.enter_context(
            patch("colors_of_meaning.interface.cli.ablate.SynestheticConfig")
        ).from_yaml.return_value = config

        dataset = Mock()
        sample = Mock()
        sample.text = "a sentence."
        dataset.get_samples.return_value = [sample]
        registry = stack.enter_context(patch("colors_of_meaning.interface.cli.ablate.create_dataset_repository"))
        registry.return_value = dataset

        embedding_adapter = Mock()
        embedding_adapter.encode_batch.return_value = np.zeros((1, 3), dtype=np.float32)
        stack.enter_context(
            patch("colors_of_meaning.interface.cli.ablate.SentenceEmbeddingAdapter")
        ).return_value = embedding_adapter

        stack.enter_context(
            patch("colors_of_meaning.interface.cli.ablate.load_color_mapper", load_color_mapper or Mock())
        )
        mock_load_codebook = stack.enter_context(patch("colors_of_meaning.interface.cli.ablate.load_codebook"))
        mock_load_codebook.return_value = Mock()
        stack.enter_context(patch("colors_of_meaning.interface.cli.ablate.SpearmanStructurePreservationEvaluator"))
        stack.enter_context(patch("colors_of_meaning.interface.cli.ablate.SklearnMetricsCalculator"))

        use_case_class = stack.enter_context(patch("colors_of_meaning.interface.cli.ablate.AblationSweepUseCase"))
        use_case_class.return_value.execute.return_value = scripted_results

        print_mock = stack.enter_context(patch("builtins.print"))
        main(args)
    return print_mock, output_path, use_case_class, registry


def _printed_lines(print_mock: Mock) -> List[str]:
    return [str(call.args[0]) for call in print_mock.call_args_list if call.args]


class TestAblateCLI:
    def test_should_default_the_distances_when_args_created(self) -> None:
        args = AblateArgs()

        assert args.distance == ["wasserstein", "jensen_shannon", "cosine"]

    def test_should_read_every_listed_distance_when_parsing_the_distance_flag(self) -> None:
        args = tyro.cli(AblateArgs, args=["--distance", "sinkhorn", "cosine"])

        assert args.distance == ["sinkhorn", "cosine"]

    def test_should_exit_with_a_usage_error_when_the_retired_metrics_flag_is_given(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(AblateArgs, args=["--metrics", "cosine"])

        assert exited.value.code == 2

    def test_should_exit_with_a_usage_error_when_the_mapper_type_is_unknown(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(AblateArgs, args=["--mapper-type", "plain"])

        assert exited.value.code == 2

    def test_should_load_the_projector_of_the_requested_type_from_the_model_path_when_main_runs(
        self, tmp_path: Path
    ) -> None:
        load_color_mapper = Mock()

        _run_main(tmp_path, _scripted_results(), mapper_type="structured", load_color_mapper=load_color_mapper)

        load_color_mapper.assert_called_once_with("structured", RUN_CONFIG, "model.pth")

    def test_should_default_codebooks_when_args_created(self) -> None:
        args = AblateArgs()

        assert args.codebooks == ["grid1024=codebook_1024", "grid4096=codebook_4096", "learned=codebook_learned"]

    def test_should_raise_value_error_when_codebook_specification_lacks_separator(self) -> None:
        with pytest.raises(ValueError, match="label=path"):
            _parse_codebook_specification("nolabel")

    def test_should_build_color_histogram_classifier_from_factory(self, experiment_config: SynestheticConfig) -> None:
        with ExitStack() as stack:
            stack.enter_context(patch("colors_of_meaning.interface.cli.ablate.QuantizedColorMapper"))
            stack.enter_context(patch("colors_of_meaning.interface.cli.ablate.EncodeDocumentUseCase"))
            stack.enter_context(patch("colors_of_meaning.interface.cli.ablate.create_distance_calculator"))
            classifier_class = stack.enter_context(
                patch("colors_of_meaning.interface.cli.ablate.ColorHistogramClassifier")
            )
            factory = _build_classifier_factory(Mock(), Mock(), experiment_config, 5)

            classifier = factory(Mock(), "cosine")

        assert classifier is classifier_class.return_value

    def test_should_build_each_cells_distance_over_its_codebook_from_the_config_section(
        self, experiment_config: SynestheticConfig
    ) -> None:
        codebook, config = Mock(), experiment_config.with_overrides({"distance.smoothing_epsilon": 1e-6})
        with ExitStack() as stack:
            stack.enter_context(patch("colors_of_meaning.interface.cli.ablate.QuantizedColorMapper"))
            stack.enter_context(patch("colors_of_meaning.interface.cli.ablate.EncodeDocumentUseCase"))
            stack.enter_context(patch("colors_of_meaning.interface.cli.ablate.ColorHistogramClassifier"))
            distance_factory = stack.enter_context(
                patch("colors_of_meaning.interface.cli.ablate.create_distance_calculator")
            )

            _build_classifier_factory(Mock(), Mock(), config, 5)(codebook, "sinkhorn")

        distance_factory.assert_called_once_with("sinkhorn", codebook, config.distance)

    def test_should_cap_structure_samples_when_dataset_has_no_limit(self, experiment_config: SynestheticConfig) -> None:
        config = experiment_config.with_overrides({"dataset.max_samples": None})

        assert _structure_sample_budget(config) == MAX_STRUCTURE_SAMPLES

    def test_should_respect_dataset_limit_when_smaller_than_cap(self, experiment_config: SynestheticConfig) -> None:
        config = experiment_config.with_overrides({"dataset.max_samples": 10})

        assert _structure_sample_budget(config) == 10

    def test_should_sweep_the_requested_distances_when_main_runs(self, tmp_path: Path) -> None:
        _, _, use_case_class, _ = _run_main(tmp_path, _scripted_results(), distance=("sinkhorn", "cosine"))

        assert use_case_class.call_args.kwargs["metric_names"] == ["sinkhorn", "cosine"]

    def test_should_sweep_over_the_repository_the_registry_builds_for_the_named_dataset(self, tmp_path: Path) -> None:
        _, _, use_case_class, registry = _run_main(tmp_path, _scripted_results(), dataset_name="newsgroups")

        assert (registry.call_args.args, use_case_class.call_args.kwargs["dataset_repository"]) == (
            ("newsgroups",),
            registry.return_value,
        )

    def test_should_sweep_over_the_configured_dataset_when_the_dataset_flag_is_omitted(self, tmp_path: Path) -> None:
        config = RUN_CONFIG.with_overrides({"dataset.name": "imdb"})

        _, _, _, registry = _run_main(tmp_path, _scripted_results(), config=config)

        registry.assert_called_once_with("imdb")

    def test_should_sweep_on_the_configured_splits_when_the_config_names_them(self, tmp_path: Path) -> None:
        config = RUN_CONFIG.with_overrides({"dataset.train_split": "validation", "dataset.test_split": "train"})

        _, _, use_case_class, _ = _run_main(tmp_path, _scripted_results(), config=config)

        assert (use_case_class.call_args.kwargs["train_split"], use_case_class.call_args.kwargs["test_split"]) == (
            "validation",
            "train",
        )

    def test_should_write_artifact_with_row_per_cell_when_main_runs(self, tmp_path: Path) -> None:
        _, output_path, _, _ = _run_main(tmp_path, _scripted_results())

        written = json.loads(output_path.read_text())

        assert_that(written).is_length(2)

    def test_should_print_row_per_cell_when_main_runs(self, tmp_path: Path) -> None:
        print_mock, _, _, _ = _run_main(tmp_path, _scripted_results())

        data_rows = [line for line in _printed_lines(print_mock) if line.startswith("grid4096 |")]

        assert len(data_rows) == 2
