import shlex
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import numpy as np
import pytest
import tyro

from colors_of_meaning.application.use_case.evaluate_use_case import EvaluateUseCase
from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository
from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.domain.service.figure_renderer import FigureRenderer
from colors_of_meaning.domain.model.rate_distortion_point import (
    RateDistortionFrontier,
    RateDistortionPoint,
)
from colors_of_meaning.infrastructure.dataset.dataset_registry import DocumentCorpusOptions
from colors_of_meaning.infrastructure.ml.color_vq_compression_baseline import (
    ColorVqCompressionBaseline,
)
from colors_of_meaning.infrastructure.ml.gzip_compression_baseline import (
    GzipCompressionBaseline,
)
from colors_of_meaning.infrastructure.ml.pq_compression_baseline import (
    PQCompressionBaseline,
)
from colors_of_meaning.interface.cli.rate_distortion import (
    NO_INVERSION_SUMMARY,
    RateDistortionArgs,
    SweepRun,
    _build_baseline_factory,
    _build_dataset_repository,
    _build_evaluate_factory,
    _diagnosis,
    _diagnosis_lines,
    _comparable_diagnosis,
    _inversion_summary,
    _pq_subquantizers,
    _reject_empty_sweep_axes,
    _run_methods,
    _sweep_grid,
    main,
)
from colors_of_meaning.interface.cli.flag_resolution import resolve_flags
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig

MODULE = "colors_of_meaning.interface.cli.rate_distortion"
COLOUR_ACCURACY_SENTENCE = (
    "The color codec additionally records a k-NN classification accuracy at each budget, so the cost of "
    "compression is shown in both perceptual distortion (ΔE for color-VQ, MSE for gzip/PQ) and task accuracy at "
    "matched budgets."
)


def _frontier() -> RateDistortionFrontier:
    return RateDistortionFrontier(
        [
            RateDistortionPoint("color_vq", 3.0, 5.0, 0.70),
            RateDistortionPoint("pq", 3.0, 0.02, None),
            RateDistortionPoint("gzip", 48.0, 0.0, None),
        ]
    )


SEED = 42


def _distance_config() -> SynestheticConfig:
    return SynestheticConfig().with_overrides({"distance.sinkhorn_reg": 1.0})


def _resolved_args(**fields: object) -> RateDistortionArgs:
    return resolve_flags(RateDistortionArgs(**fields), SynestheticConfig()).args


class TestRateDistortionArgs:
    def test_should_accept_every_name_of_the_distance_vocabulary_when_parsing_the_distance_flag(self) -> None:
        args = tyro.cli(RateDistortionArgs, args=["--distance", "wasserstein", "sinkhorn", "jensen_shannon", "cosine"])

        assert args.distance == ["wasserstein", "sinkhorn", "jensen_shannon", "cosine"]


class TestPqSubquantizers:
    def test_should_use_one_subquantizer_for_smallest_budget(self) -> None:
        assert _pq_subquantizers(2) == 1

    def test_should_match_color_bits_at_largest_budget(self) -> None:
        assert _pq_subquantizers(16) == 4

    def test_should_clamp_to_at_least_one_subquantizer(self) -> None:
        assert _pq_subquantizers(1) == 1


class TestBuildBaselineFactory:
    def test_should_build_color_vq_baseline(self) -> None:
        factory = _build_baseline_factory(Mock(), SEED, primary_budget=2)

        assert isinstance(factory("color_vq", 2), ColorVqCompressionBaseline)

    def test_should_build_pq_baseline_for_pq_method(self) -> None:
        factory = _build_baseline_factory(Mock(), SEED, primary_budget=2)

        assert isinstance(factory("pq", 16), PQCompressionBaseline)

    def test_should_match_pq_subquantizers_to_color_bits(self) -> None:
        factory = _build_baseline_factory(Mock(), SEED, primary_budget=2)

        assert factory("pq", 16).num_subspaces == 4

    def test_should_set_pq_centroids_for_three_bit_subquantizers(self) -> None:
        factory = _build_baseline_factory(Mock(), SEED, primary_budget=2)

        assert factory("pq", 16).num_centroids == 8

    def test_should_build_gzip_baseline_only_at_primary_budget(self) -> None:
        factory = _build_baseline_factory(Mock(), SEED, primary_budget=2)

        assert isinstance(factory("gzip", 2), GzipCompressionBaseline)

    def test_should_skip_gzip_at_non_primary_budget(self) -> None:
        factory = _build_baseline_factory(Mock(), SEED, primary_budget=2)

        assert factory("gzip", 4) is None

    def test_should_raise_for_unknown_method(self) -> None:
        factory = _build_baseline_factory(Mock(), SEED, primary_budget=2)

        with pytest.raises(ValueError, match="Unknown method"):
            factory("unknown", 2)


class TestBuildEvaluateFactory:
    def test_should_build_evaluate_use_case_for_color_vq(self) -> None:
        factory = _build_evaluate_factory(
            RateDistortionArgs(), _distance_config(), Mock(), Mock(), Mock(), "wasserstein"
        )

        assert isinstance(factory("color_vq", 2), EvaluateUseCase)

    def test_should_evaluate_on_the_configured_splits_when_the_config_names_them(self) -> None:
        config = SynestheticConfig().with_overrides(
            {"dataset.train_split": "validation", "dataset.test_split": "train"}
        )
        factory = _build_evaluate_factory(RateDistortionArgs(), config, Mock(), Mock(), Mock(), "wasserstein")

        evaluate = factory("color_vq", 2)

        assert (evaluate.train_split, evaluate.test_split) == ("validation", "train")  # type: ignore[union-attr]

    def test_should_skip_downstream_evaluation_for_non_color_methods(self) -> None:
        factory = _build_evaluate_factory(
            RateDistortionArgs(), _distance_config(), Mock(), Mock(), Mock(), "wasserstein"
        )

        assert factory("pq", 2) is None

    def test_should_rank_with_the_swept_distance_over_the_budgets_grid_from_the_config_section(self, mocker) -> None:
        distance_factory = mocker.patch(f"{MODULE}.create_distance_calculator")
        config = _distance_config()
        factory = _build_evaluate_factory(RateDistortionArgs(), config, Mock(), Mock(), Mock(), "sinkhorn")

        factory("color_vq", 4)

        distance, codebook, distance_config = distance_factory.call_args.args
        assert (distance, codebook.num_bins, distance_config) == ("sinkhorn", 64, config.distance)


class TestBuildDatasetRepository:
    def test_should_build_the_document_corpus_for_documents_source(
        self, mocker, experiment_config: SynestheticConfig
    ) -> None:
        builder = mocker.patch(f"{MODULE}.create_document_corpus")

        result = _build_dataset_repository(
            RateDistortionArgs(source="documents", documents_dir="docs"), experiment_config
        )

        assert result is builder.return_value

    def test_should_pass_every_corpus_flag_to_the_document_corpus_builder(
        self, mocker, experiment_config: SynestheticConfig
    ) -> None:
        builder = mocker.patch(f"{MODULE}.create_document_corpus")
        args = RateDistortionArgs(
            source="documents",
            documents_dir="docs",
            min_paragraph_chars=150,
            paragraphs_per_work=300,
            split_strategy="paragraph",
            validation_fraction=0.3,
            test_fraction=0.1,
        )

        run = resolve_flags(args, experiment_config)

        _build_dataset_repository(run.args, run.config)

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

    def test_should_build_the_configured_dataset_through_the_registry_for_dataset_source(
        self, mocker, experiment_config: SynestheticConfig
    ) -> None:
        registry = mocker.patch(f"{MODULE}.create_dataset_repository")

        result = _build_dataset_repository(
            RateDistortionArgs(source="dataset"), experiment_config.with_overrides({"dataset.name": "newsgroups"})
        )

        assert (result, registry.call_args.args) == (registry.return_value, ("newsgroups",))


def _report_prose(report_path: Path) -> str:
    return " ".join(report_path.read_text(encoding="utf-8").splitlines())


def _reproduce_tokens(report_path: Path) -> list:
    lines = report_path.read_text(encoding="utf-8").splitlines()
    return shlex.split(lines[lines.index("```bash") + 1])


class TestRateDistortionCli:
    def _setup(self, mocker, tmp_path, frontier, config=None, **overrides) -> SimpleNamespace:
        mocker.patch(f"{MODULE}.SynestheticConfig").from_yaml.return_value = (
            SynestheticConfig() if config is None else config
        )
        dataset = mocker.patch(
            f"{MODULE}.create_dataset_repository", return_value=create_autospec(DatasetRepository, instance=True)
        )
        dataset.return_value.get_samples.return_value = [Mock(text="a"), Mock(text="b")]
        documents = mocker.patch(
            f"{MODULE}.create_document_corpus", return_value=create_autospec(DatasetRepository, instance=True)
        )
        documents.return_value.get_samples.return_value = [Mock(text="a"), Mock(text="b")]
        embedding = mocker.patch(f"{MODULE}.SentenceEmbeddingAdapter")
        embedding.return_value.encode_batch.return_value = np.zeros((2, 8), dtype=np.float32)
        load_color_mapper = mocker.patch(
            f"{MODULE}.load_color_mapper", return_value=create_autospec(ColorMapper, instance=True)
        )
        use_case = mocker.patch(f"{MODULE}.RateDistortionSweepUseCase")
        use_case.return_value.execute.return_value = frontier
        renderer = mocker.patch(
            f"{MODULE}.MatplotlibFigureRenderer", return_value=create_autospec(FigureRenderer, instance=True)
        )
        mocker.patch("builtins.print")
        args = RateDistortionArgs(
            output_path=str(tmp_path / "rate_distortion.md"),
            figure_path=str(tmp_path / "rate_distortion.png"),
            **overrides,
        )
        return SimpleNamespace(
            use_case=use_case,
            renderer=renderer,
            dataset=dataset,
            documents=documents,
            load_color_mapper=load_color_mapper,
            args=args,
        )

    def test_should_load_the_projector_of_the_requested_type_from_the_model_path(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, _frontier(), model_path="model.pth", mapper_type="supervised")

        main(context.args)

        context.load_color_mapper.assert_called_once_with("supervised", SynestheticConfig(), "model.pth")

    def test_should_exit_with_a_usage_error_when_the_mapper_type_is_unknown(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(RateDistortionArgs, args=["--mapper-type", "plain"])

        assert exited.value.code == 2

    def test_should_pass_budgets_to_the_sweep(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, _frontier())

        main(context.args)

        assert context.use_case.return_value.execute.call_args.kwargs["budgets"] == [2, 4, 8, 16]

    def test_should_pass_methods_to_the_sweep(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, _frontier(), methods=["color_vq", "gzip"])

        main(context.args)

        assert context.use_case.return_value.execute.call_args.kwargs["methods"] == ["color_vq", "gzip"]

    def test_should_forward_the_accuracy_toggle_to_the_sweep(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, _frontier(), with_accuracy=True)

        main(context.args)

        assert context.use_case.return_value.execute.call_args.kwargs["with_accuracy"] is True

    def test_should_write_the_report_to_the_output_path(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, _frontier())

        main(context.args)

        assert "Rate-distortion frontier" in (tmp_path / "rate_distortion.md").read_text()

    def test_should_call_the_colour_codecs_accuracy_k_nn_classification_accuracy_when_writing_the_report(
        self, mocker, tmp_path
    ) -> None:
        context = self._setup(mocker, tmp_path, _frontier())

        main(context.args)

        assert COLOUR_ACCURACY_SENTENCE in _report_prose(tmp_path / "rate_distortion.md")

    def test_should_record_the_with_accuracy_flag_in_the_reproduce_command(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, _frontier(), with_accuracy=True)

        main(context.args)

        assert "--with-accuracy" in (tmp_path / "rate_distortion.md").read_text()

    def test_should_record_the_accuracy_flag_as_switched_off_when_not_requested(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, _frontier(), with_accuracy=False)

        main(context.args)

        assert " --no-with-accuracy " in (tmp_path / "rate_distortion.md").read_text()

    def test_should_parse_back_to_the_resolved_args_when_reading_the_reproduce_line(self, mocker, tmp_path) -> None:
        context = self._setup(
            mocker, tmp_path, _frontier(), model_path="model.pth", mapper_type="supervised", k_neighbors=7
        )

        main(context.args)

        tokens = _reproduce_tokens(tmp_path / "rate_distortion.md")
        assert (tokens[:4], tyro.cli(RateDistortionArgs, args=tokens[4:])) == (
            ["tox", "-e", "rate_distortion", "--"],
            resolve_flags(context.args, SynestheticConfig()).args,
        )

    def test_should_record_the_configured_dataset_when_the_source_is_documents(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, _frontier(), source="documents", documents_dir="mydocs")

        main(context.args)

        tokens = _reproduce_tokens(tmp_path / "rate_distortion.md")
        assert tyro.cli(RateDistortionArgs, args=tokens[4:]).dataset == "ag_news"

    def test_should_render_the_figure_to_the_figure_path(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, _frontier())

        main(context.args)

        context.renderer.return_value.render_rate_distortion.assert_called_once_with(
            _frontier_arg(context), str(tmp_path / "rate_distortion.png")
        )

    def test_should_build_the_document_corpus_when_source_is_documents(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, _frontier(), source="documents", documents_dir="mydocs")

        main(context.args)

        assert context.documents.call_args.args[0].documents_dir == "mydocs"

    def test_should_record_the_documents_source_in_the_reproduce_command(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, _frontier(), source="documents")

        main(context.args)

        assert "--source documents" in (tmp_path / "rate_distortion.md").read_text()

    def test_should_record_the_output_path_in_the_reproduce_command(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, _frontier())

        main(context.args)

        assert f"--output-path {context.args.output_path}" in (tmp_path / "rate_distortion.md").read_text()

    def test_should_record_the_figure_path_in_the_reproduce_command(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, _frontier())

        main(context.args)

        assert f"--figure-path {context.args.figure_path}" in (tmp_path / "rate_distortion.md").read_text()


def _frontier_arg(context: SimpleNamespace) -> RateDistortionFrontier:
    return context.use_case.return_value.execute.return_value


def _accuracy_frontier(accuracies: dict) -> RateDistortionFrontier:
    return RateDistortionFrontier(
        [RateDistortionPoint("color_vq", bits, 5.0, accuracy) for bits, accuracy in accuracies.items()]
    )


def _configured(**overrides: object) -> SynestheticConfig:
    return SynestheticConfig().with_overrides(overrides)


def _swept_seeds(context: SimpleNamespace) -> list:
    return [call.kwargs["seed"] for call in context.use_case.return_value.execute.call_args_list]


class TestConfigBackedFlags:
    def test_should_sweep_the_configured_seed_alone_when_no_seeds_are_given(self, mocker, tmp_path) -> None:
        context = TestRateDistortionCli()._setup(mocker, tmp_path, _frontier(), _configured(**{"training.seed": 7}))

        main(context.args)

        assert _swept_seeds(context) == [7]

    def test_should_sweep_the_given_seeds_when_seeds_are_given(self, mocker, tmp_path) -> None:
        context = TestRateDistortionCli()._setup(
            mocker, tmp_path, _frontier(), _configured(**{"training.seed": 7}), seeds=[1, 2], with_accuracy=True
        )

        main(context.args)

        assert _swept_seeds(context) == [1, 2]

    def test_should_sweep_the_configured_distance_alone_when_no_distance_is_given(self, mocker, tmp_path) -> None:
        factory = mocker.patch(f"{MODULE}._build_evaluate_factory")
        context = TestRateDistortionCli()._setup(
            mocker, tmp_path, _frontier(), _configured(**{"distance.metric": "cosine"})
        )

        main(context.args)

        assert [call.args[-1] for call in factory.call_args_list] == ["cosine"]

    def test_should_draw_the_configured_cap_when_max_samples_is_omitted(self, mocker, tmp_path) -> None:
        context = TestRateDistortionCli()._setup(
            mocker, tmp_path, _frontier(), _configured(**{"dataset.max_samples": 400})
        )

        main(context.args)

        assert context.dataset.return_value.get_samples.call_args.kwargs["max_samples"] == 400

    def test_should_draw_the_whole_split_when_max_samples_is_all(self, mocker, tmp_path) -> None:
        context = TestRateDistortionCli()._setup(
            mocker, tmp_path, _frontier(), _configured(**{"dataset.max_samples": 400}), max_samples="all"
        )

        main(context.args)

        assert context.dataset.return_value.get_samples.call_args.kwargs["max_samples"] is None

    def test_should_record_the_whole_split_cap_as_all_in_the_reproduce_command(self, mocker, tmp_path) -> None:
        context = TestRateDistortionCli()._setup(mocker, tmp_path, _frontier(), max_samples="all")

        main(context.args)

        assert "--max-samples all " in (tmp_path / "rate_distortion.md").read_text()

    def test_should_draw_from_the_configured_dataset_when_the_dataset_flag_is_omitted(self, mocker, tmp_path) -> None:
        context = TestRateDistortionCli()._setup(mocker, tmp_path, _frontier(), _configured(**{"dataset.name": "imdb"}))

        main(context.args)

        context.dataset.assert_called_once_with("imdb")

    def test_should_cap_each_work_at_the_configured_paragraphs_when_the_flag_is_omitted(self, mocker, tmp_path) -> None:
        context = TestRateDistortionCli()._setup(
            mocker, tmp_path, _frontier(), _configured(**{"dataset.paragraphs_per_work": 300}), source="documents"
        )

        main(context.args)

        assert context.documents.call_args.args[0].paragraphs_per_work == 300

    def test_should_record_the_configured_seed_in_the_reproduce_command_when_no_seeds_are_given(
        self, mocker, tmp_path
    ) -> None:
        context = TestRateDistortionCli()._setup(mocker, tmp_path, _frontier(), _configured(**{"training.seed": 7}))

        main(context.args)

        assert " --seeds 7 " in (tmp_path / "rate_distortion.md").read_text()

    def test_should_reject_a_sweep_axis_before_any_encoding(self, mocker, tmp_path) -> None:
        context = TestRateDistortionCli()._setup(mocker, tmp_path, _frontier(), methods=[])

        with pytest.raises(ValueError, match="methods must name at least one value"):
            main(context.args)


class TestSweepGrid:
    def test_should_cross_every_distance_with_every_seed(self) -> None:
        args = RateDistortionArgs(distance=["jensen_shannon", "wasserstein"], seeds=[1, 2], with_accuracy=True)

        assert _sweep_grid(args) == [
            ("jensen_shannon", 1),
            ("jensen_shannon", 2),
            ("wasserstein", 1),
            ("wasserstein", 2),
        ]

    def test_should_sweep_a_single_cell_when_no_accuracy_is_requested(self) -> None:
        args = RateDistortionArgs(distance=["jensen_shannon", "wasserstein"], seeds=[1, 2], with_accuracy=False)

        assert _sweep_grid(args) == [("jensen_shannon", 1)]

    def test_should_sweep_every_method_only_on_the_primary_run(self) -> None:
        args = RateDistortionArgs(methods=["color_vq", "gzip"])

        assert (_run_methods(args, 0), _run_methods(args, 1)) == (["color_vq", "gzip"], ["color_vq"])


class TestDiagnosis:
    def test_should_average_the_accuracy_across_seeds_for_each_distance(self) -> None:
        runs = [
            SweepRun("jensen_shannon", 1, _accuracy_frontier({9.0: 0.70})),
            SweepRun("jensen_shannon", 2, _accuracy_frontier({9.0: 0.80})),
        ]

        points = _diagnosis(RateDistortionArgs(distance=["jensen_shannon"]), runs)

        assert points[0].mean_accuracy == pytest.approx(0.75, abs=1e-9)

    def test_should_report_the_seed_spread_across_runs(self) -> None:
        runs = [
            SweepRun("jensen_shannon", 1, _accuracy_frontier({9.0: 0.70})),
            SweepRun("jensen_shannon", 2, _accuracy_frontier({9.0: 0.80})),
        ]

        points = _diagnosis(RateDistortionArgs(distance=["jensen_shannon"]), runs)

        assert points[0].stdev_accuracy == pytest.approx(0.0707106781, abs=1e-6)

    def test_should_report_a_zero_spread_for_a_single_seed(self) -> None:
        runs = [SweepRun("wasserstein", 1, _accuracy_frontier({9.0: 0.70}))]

        points = _diagnosis(RateDistortionArgs(distance=["wasserstein"]), runs)

        assert points[0].stdev_accuracy == 0.0

    def test_should_ignore_points_without_a_measured_accuracy(self) -> None:
        runs = [SweepRun("wasserstein", 1, RateDistortionFrontier([RateDistortionPoint("color_vq", 9.0, 5.0, None)]))]

        assert _diagnosis(RateDistortionArgs(distance=["wasserstein"]), runs) == []

    def test_should_ignore_runs_measured_under_another_distance(self) -> None:
        runs = [SweepRun("jensen_shannon", 1, _accuracy_frontier({9.0: 0.70}))]

        assert _diagnosis(RateDistortionArgs(distance=["wasserstein"]), runs) == []


class TestInversionVerdict:
    def test_should_call_the_inversion_a_metric_artifact_when_only_one_distance_inverts(self) -> None:
        summary = _inversion_summary({"jensen_shannon": True, "wasserstein": False})

        assert "metric artifact" in summary and "jensen_shannon" in summary

    def test_should_refuse_to_attribute_the_shape_when_only_one_distance_was_measured(self) -> None:
        assert "cannot separate" in _inversion_summary({"jensen_shannon": True})

    def test_should_attribute_the_drop_to_the_bit_budget_when_every_distance_inverts(self) -> None:
        assert "property of the bit budget" in _inversion_summary({"jensen_shannon": True, "wasserstein": True})

    def test_should_state_only_what_the_run_shows_when_accuracy_peaks_at_the_widest_budget(self) -> None:
        assert _inversion_summary({"jensen_shannon": False, "wasserstein": False}) == (
            "No distance inverts: accuracy is highest at the widest budget under every distance."
        )

    def test_should_write_the_metric_artifact_verdict_when_one_distance_peaks_early(self) -> None:
        runs = [
            SweepRun("jensen_shannon", 1, _accuracy_frontier({9.0: 0.76, 12.0: 0.63})),
            SweepRun("wasserstein", 1, _accuracy_frontier({9.0: 0.78, 12.0: 0.80})),
        ]
        args = RateDistortionArgs(distance=["jensen_shannon", "wasserstein"])

        lines = _diagnosis_lines(args, _diagnosis(args, runs))

        assert any("metric artifact" in line for line in lines)

    def test_should_write_the_no_inversion_verdict_when_every_distance_peaks_widest(self) -> None:
        runs = [
            SweepRun("jensen_shannon", 1, _accuracy_frontier({9.0: 0.70, 12.0: 0.76})),
            SweepRun("wasserstein", 1, _accuracy_frontier({9.0: 0.78, 12.0: 0.80})),
        ]
        args = RateDistortionArgs(distance=["jensen_shannon", "wasserstein"])

        lines = _diagnosis_lines(args, _diagnosis(args, runs))

        assert NO_INVERSION_SUMMARY in lines

    def test_should_name_the_peak_budget_for_each_measured_distance(self) -> None:
        runs = [SweepRun("jensen_shannon", 1, _accuracy_frontier({9.0: 0.76, 12.0: 0.63}))]
        args = RateDistortionArgs(distance=["jensen_shannon"])

        lines = _diagnosis_lines(args, _diagnosis(args, runs))

        assert any("peaks at 9.00 bits (0.7600)" in line for line in lines)

    def test_should_emit_no_diagnosis_section_when_no_accuracy_was_measured(self) -> None:
        assert _diagnosis_lines(RateDistortionArgs(), []) == []

    def test_should_skip_a_distance_that_produced_no_measurement(self) -> None:
        runs = [SweepRun("jensen_shannon", 1, _accuracy_frontier({9.0: 0.76}))]
        args = RateDistortionArgs(distance=["jensen_shannon", "wasserstein"])

        lines = _diagnosis_lines(args, _diagnosis(args, runs))

        assert not any("Under `wasserstein`" in line for line in lines)


class TestComparableDiagnosis:
    def test_should_withhold_the_diagnosis_when_a_single_cell_was_swept(self) -> None:
        runs = [SweepRun("jensen_shannon", 1, _accuracy_frontier({9.0: 0.76}))]

        assert _comparable_diagnosis(RateDistortionArgs(distance=["jensen_shannon"]), runs) == []

    def test_should_report_the_diagnosis_when_more_than_one_cell_was_swept(self) -> None:
        runs = [
            SweepRun("jensen_shannon", 1, _accuracy_frontier({9.0: 0.76})),
            SweepRun("jensen_shannon", 2, _accuracy_frontier({9.0: 0.70})),
        ]

        assert _comparable_diagnosis(RateDistortionArgs(distance=["jensen_shannon"]), runs) != []


class TestSweepAxisValidation:
    def test_should_reject_an_empty_distance_list(self) -> None:
        with pytest.raises(ValueError, match="distance must name at least one value"):
            _reject_empty_sweep_axes(_resolved_args(distance=[]))

    def test_should_reject_an_empty_seed_list(self) -> None:
        with pytest.raises(ValueError, match="seeds must name at least one value"):
            _reject_empty_sweep_axes(_resolved_args(seeds=[]))

    def test_should_reject_an_empty_budget_list(self) -> None:
        with pytest.raises(ValueError, match="budgets must name at least one value"):
            _reject_empty_sweep_axes(_resolved_args(budgets=[]))

    def test_should_reject_a_repeated_distance(self) -> None:
        with pytest.raises(ValueError, match="distance must not repeat a value"):
            _reject_empty_sweep_axes(_resolved_args(distance=["wasserstein", "wasserstein"]))

    def test_should_reject_a_repeated_seed(self) -> None:
        with pytest.raises(ValueError, match="seeds must not repeat a value"):
            _reject_empty_sweep_axes(_resolved_args(seeds=[42, 42]))

    def test_should_reject_an_unknown_method(self) -> None:
        with pytest.raises(ValueError, match="Unknown method: bogus"):
            _reject_empty_sweep_axes(_resolved_args(methods=["bogus"]))

    def test_should_reject_a_budget_below_two_bins_per_dimension(self) -> None:
        with pytest.raises(ValueError, match="budgets must be at least 2"):
            _reject_empty_sweep_axes(_resolved_args(budgets=[0]))

    def test_should_refuse_sweep_axes_that_were_not_resolved(self) -> None:
        with pytest.raises(ValueError, match="read before resolve_flags filled it"):
            _reject_empty_sweep_axes(RateDistortionArgs())

    def test_should_accept_the_default_sweep_axes(self) -> None:
        assert _reject_empty_sweep_axes(_resolved_args()) is None


class TestSweepFanOut:
    def test_should_run_one_sweep_per_distance_and_seed_when_both_axes_are_swept(self, mocker, tmp_path) -> None:
        mocker.patch(f"{MODULE}._build_evaluate_factory", side_effect=lambda *factory_arguments: factory_arguments[-1])
        context = TestRateDistortionCli()._setup(
            mocker, tmp_path, _frontier(), distance=["jensen_shannon", "wasserstein"], seeds=[1, 2], with_accuracy=True
        )

        main(context.args)

        sweeps = zip(context.use_case.call_args_list, context.use_case.return_value.execute.call_args_list, strict=True)
        assert [(built.kwargs["evaluate_use_case_factory"], ran.kwargs["seed"]) for built, ran in sweeps] == [
            ("jensen_shannon", 1),
            ("jensen_shannon", 2),
            ("wasserstein", 1),
            ("wasserstein", 2),
        ]

    def test_should_pass_each_seed_through_to_the_sweep(self, mocker, tmp_path) -> None:
        context = TestRateDistortionCli()._setup(
            mocker, tmp_path, _frontier(), distance=["jensen_shannon", "wasserstein"], seeds=[1, 2], with_accuracy=True
        )

        main(context.args)

        seeds = [call.kwargs["seed"] for call in context.use_case.return_value.execute.call_args_list]
        assert seeds == [1, 2, 1, 2]

    def test_should_build_the_downstream_classifier_with_the_swept_distance(self, mocker, tmp_path) -> None:
        factory = mocker.patch(f"{MODULE}._build_evaluate_factory")
        context = TestRateDistortionCli()._setup(
            mocker, tmp_path, _frontier(), distance=["jensen_shannon", "wasserstein"], seeds=[1], with_accuracy=True
        )

        main(context.args)

        assert [call.args[-1] for call in factory.call_args_list] == ["jensen_shannon", "wasserstein"]

    def test_should_narrow_the_later_sweeps_to_the_color_codec(self, mocker, tmp_path) -> None:
        context = TestRateDistortionCli()._setup(
            mocker, tmp_path, _frontier(), distance=["jensen_shannon", "wasserstein"], seeds=[1], with_accuracy=True
        )

        main(context.args)

        methods = [call.kwargs["methods"] for call in context.use_case.return_value.execute.call_args_list]
        assert methods == [["color_vq", "gzip", "pq"], ["color_vq"]]
