import shlex
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call, create_autospec

import numpy as np
import pytest
import tyro

from colors_of_meaning.application.use_case.compare_structure_objectives_use_case import ArmRequest
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.objective_comparison import (
    ObjectiveArmResult,
    ObjectiveComparison,
)
from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository
from colors_of_meaning.domain.service.figure_renderer import FigureRenderer
from colors_of_meaning.infrastructure.ml.pytorch_color_mapper import PyTorchColorMapper
from colors_of_meaning.infrastructure.ml.structure_objectives import (
    cosine_centred,
    margin_ranking,
)
from colors_of_meaning.application.use_case.evaluate_use_case import EvaluateUseCase
from colors_of_meaning.application.use_case.retrieval_evaluate_use_case import (
    RetrievalEvaluateUseCase,
)
from colors_of_meaning.infrastructure.evaluation.pca_projection_control import (
    PcaProjectionControl,
)
from colors_of_meaning.interface.cli.compare_objectives import (
    BASELINE_ARM,
    COMMITTED_CONTROL,
    NOISE_CONTROL,
    PCA_CONTROL,
    UNCONSTRAINED_HEAD,
    UNCONSTRAINED_HEAD_PRECLAMP,
    CompareObjectivesArgs,
    TrainedMapperCache,
    _adoption_sentence,
    _adoption_verdict,
    _arm_objective,
    _bits_per_token,
    _arm_rows,
    _build_evaluate_factory,
    _build_lab_colors_factory,
    _build_mapper,
    _build_retrieval_factory,
    _downstream_arms,
    _format_metric,
    _format_recall,
    _held_out_embeddings,
    _format_margin,
    _margin_rows,
    _reject_unrunnable_request,
    _training_arm,
    main,
)

from colors_of_meaning.interface.cli.flag_resolution import resolve_flags
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig
from tests.colors_of_meaning.conftest import TrainingBatchSizes

MODULE = "colors_of_meaning.interface.cli.compare_objectives"
CHALLENGER_ARM = "delta_e_correlation"
EMBEDDING_DIM = 6


def _config(epochs: int = 1, **overrides: object) -> SynestheticConfig:
    return SynestheticConfig().with_overrides(
        {
            "projector.embedding_dim": EMBEDDING_DIM,
            "projector.hidden_dim_1": 5,
            "projector.hidden_dim_2": 4,
            "projector.dropout_rate": 0.0,
            "training.device": "cpu",
            "training.seed": 42,
            "training.epochs": epochs,
            "training.learning_rate": 0.01,
            "training.batch_size": 4,
            "codebook.bins_per_dimension": 2,
            "codebook.num_bins": 8,
            "dataset.train_split": "train",
            "dataset.test_split": "test",
            "dataset.max_samples": 8,
            **overrides,
        }
    )


def _embeddings(count: int = 6) -> np.ndarray:
    return np.random.default_rng(0).normal(size=(count, EMBEDDING_DIM)).astype(np.float32)


def _request(arm: str, seed: int = 42) -> ArmRequest:
    return ArmRequest(arm=arm, seed=seed, train_embeddings=_embeddings(), eval_embeddings=_embeddings(4))


def _arm(arm: str, mean_rho: float, accuracy: float = 0.8, stdev_rho: float = 0.02) -> ObjectiveArmResult:
    return ObjectiveArmResult(arm=arm, mean_rho=mean_rho, stdev_rho=stdev_rho, seeds=8, accuracy=accuracy)


def _held_artifact_comparison() -> ObjectiveComparison:
    return _comparison(
        _arm(BASELINE_ARM, -0.39, accuracy=0.63),
        _arm(CHALLENGER_ARM, -0.60, accuracy=0.73),
        controls=[_arm(COMMITTED_CONTROL, -0.38, accuracy=0.82)],
    )


def _comparison(*results: ObjectiveArmResult, controls=()) -> ObjectiveComparison:
    return ObjectiveComparison(results=list(results), baseline_arm=BASELINE_ARM, controls=list(controls))


def _committed_artifact(tmp_path) -> Path:
    artifact = tmp_path / "projector.pth"
    artifact.write_bytes(b"")
    return artifact


def _stash_checkpoint(train_use_case: Mock) -> float:
    train_use_case.call_args.kwargs["color_mapper"].epoch_checkpoints().append({"weights": 1})
    return 0.0


class TestArmRegistry:
    def test_should_resolve_the_named_objective_for_an_objective_arm(self) -> None:
        assert _arm_objective("margin_ranking") is margin_ranking

    def test_should_fall_back_to_the_baseline_objective_for_a_control(self) -> None:
        assert _arm_objective(NOISE_CONTROL) is cosine_centred

    def test_should_reject_an_arm_name_it_does_not_know(self) -> None:
        with pytest.raises(ValueError, match="Unknown arm: delta_e_corelation"):
            _arm_objective("delta_e_corelation")

    def test_should_train_the_preclamp_control_under_the_unconstrained_head_arm(self) -> None:
        assert _training_arm(UNCONSTRAINED_HEAD_PRECLAMP) == UNCONSTRAINED_HEAD

    def test_should_leave_an_ordinary_arm_as_its_own_training_arm(self) -> None:
        assert _training_arm(BASELINE_ARM) == BASELINE_ARM

    def test_should_remove_the_lab_head_for_the_unconstrained_control(self) -> None:
        mapper = _build_mapper(UNCONSTRAINED_HEAD, 42, _config())

        assert mapper.network.constrain_to_lab is False

    def test_should_keep_the_lab_head_for_an_objective_arm(self) -> None:
        mapper = _build_mapper(BASELINE_ARM, 42, _config())

        assert mapper.network.constrain_to_lab is True

    @pytest.mark.usefixtures("isolated_torch_rng")
    def test_should_train_an_arm_in_batches_of_the_configured_size(
        self, training_batch_sizes: TrainingBatchSizes
    ) -> None:
        mapper = _build_mapper(BASELINE_ARM, 42, _config(**{"training.batch_size": 8}))

        assert training_batch_sizes(mapper, _embeddings(20)) == [8, 8, 4]


class TestTrainedMapperCache:
    def _cache(self, mocker) -> SimpleNamespace:
        train_use_case = mocker.patch(f"{MODULE}.TrainColorMappingUseCase")
        cache = TrainedMapperCache(CompareObjectivesArgs(), _config(), _embeddings(4))
        return SimpleNamespace(cache=cache, train_use_case=train_use_case)

    def test_should_train_an_objective_arm_once_per_seed_when_it_is_requested_twice(self, mocker) -> None:
        train_use_case = mocker.patch(f"{MODULE}.TrainColorMappingUseCase")
        selection = _embeddings(4)
        cache = TrainedMapperCache(CompareObjectivesArgs(model_dir="runs/objectives"), _config(epochs=3), selection)
        first = _request(BASELINE_ARM, seed=7)

        cache.mapper(first)
        cache.mapper(_request(BASELINE_ARM, seed=7))

        train_use_case.return_value.execute.assert_called_once_with(
            embeddings=first.train_embeddings,
            evaluation_embeddings=selection,
            epochs=3,
            learning_rate=0.01,
            bins_per_dimension=2,
            model_name=f"runs/objectives/{BASELINE_ARM}_seed7.pth",
            codebook_name=f"{BASELINE_ARM}_seed7",
            seed=7,
        )

    def test_should_share_one_training_between_the_head_control_and_its_preclamp_twin(self, mocker) -> None:
        context = self._cache(mocker)

        first = context.cache.mapper(_request(UNCONSTRAINED_HEAD))
        second = context.cache.mapper(_request(UNCONSTRAINED_HEAD_PRECLAMP))

        assert first is second

    def test_should_leave_the_noise_control_untrained(self, mocker) -> None:
        context = self._cache(mocker)

        context.cache.mapper(_request(NOISE_CONTROL))

        assert context.train_use_case.call_count == 0

    def test_should_train_each_seed_separately_when_one_arm_is_requested_under_two_seeds(self, mocker) -> None:
        context = self._cache(mocker)

        context.cache.mapper(_request(BASELINE_ARM, seed=1))
        context.cache.mapper(_request(BASELINE_ARM, seed=2))

        trained_seeds = [
            trained.kwargs["seed"] for trained in context.train_use_case.return_value.execute.call_args_list
        ]
        assert trained_seeds == [1, 2]

    def test_should_select_the_checkpoint_on_the_held_out_selection_slice(self, mocker) -> None:
        context = self._cache(mocker)
        selection = context.cache._selection_embeddings

        context.cache.mapper(_request(BASELINE_ARM))

        assert context.train_use_case.return_value.execute.call_args.kwargs["evaluation_embeddings"] is selection


class TestLabColorsFactory:
    def test_should_project_the_pca_control_without_training(self, mocker) -> None:
        train_use_case = mocker.patch(f"{MODULE}.TrainColorMappingUseCase")
        cache = TrainedMapperCache(CompareObjectivesArgs(), _config(), _embeddings(4))

        _build_lab_colors_factory(cache)(_request(PCA_CONTROL))

        assert train_use_case.call_count == 0

    def test_should_project_the_pca_control_through_the_fitted_linear_map(self, mocker) -> None:
        mocker.patch(f"{MODULE}.TrainColorMappingUseCase")
        cache = TrainedMapperCache(CompareObjectivesArgs(), _config(), _embeddings(4))
        request = _request(PCA_CONTROL)

        colors = _build_lab_colors_factory(cache)(request)

        expected = (
            PcaProjectionControl(seed=request.seed).fit(request.train_embeddings).transform(request.eval_embeddings)
        )
        assert colors == expected

    def test_should_read_the_preclamp_control_from_the_raw_coordinates(self, mocker) -> None:
        mocker.patch(f"{MODULE}.TrainColorMappingUseCase")
        coordinates = np.full((4, 3), 900.0)
        mocker.patch.object(PyTorchColorMapper, "embed_batch_to_coordinates", return_value=coordinates)
        rescale = mocker.patch(f"{MODULE}.rescale_preserving_ranks", return_value=[])
        cache = TrainedMapperCache(CompareObjectivesArgs(), _config(), _embeddings(4))

        _build_lab_colors_factory(cache)(_request(UNCONSTRAINED_HEAD_PRECLAMP))

        assert rescale.call_args.args[0] is coordinates

    def test_should_read_an_objective_arm_through_the_clamped_lab_head(self, mocker) -> None:
        mocker.patch(f"{MODULE}.TrainColorMappingUseCase")
        cache = TrainedMapperCache(CompareObjectivesArgs(), _config(), _embeddings(4))
        request = _request(BASELINE_ARM)

        colors = _build_lab_colors_factory(cache)(request)

        expected = cache.mapper(request).embed_batch_to_lab(request.eval_embeddings)
        assert colors == expected


class TestDownstreamNomination:
    def test_should_honour_explicit_downstream_arms(self) -> None:
        args = CompareObjectivesArgs(downstream_arms=["margin_ranking"], downstream_controls=[])

        assert _downstream_arms(args, _comparison(_arm(BASELINE_ARM, -0.39))) == ["margin_ranking"]

    def test_should_nominate_the_baseline_and_the_strongest_challenger(self) -> None:
        comparison = _comparison(_arm(BASELINE_ARM, -0.39), _arm(CHALLENGER_ARM, -0.55), _arm("margin_ranking", -0.45))
        args = CompareObjectivesArgs(downstream_controls=[])

        assert _downstream_arms(args, comparison) == [BASELINE_ARM, CHALLENGER_ARM]

    def test_should_nominate_nothing_when_the_top_k_is_disabled(self) -> None:
        args = CompareObjectivesArgs(downstream_top_k=0)

        assert _downstream_arms(args, _comparison(_arm(BASELINE_ARM, -0.39))) == []

    def test_should_always_measure_the_committed_control_downstream(self) -> None:
        comparison = _comparison(_arm(BASELINE_ARM, -0.39), _arm(CHALLENGER_ARM, -0.55))

        assert _downstream_arms(CompareObjectivesArgs(), comparison)[-1] == COMMITTED_CONTROL

    def test_should_never_nominate_an_arm_that_is_not_backed_by_a_mapper(self) -> None:
        comparison = _comparison(_arm(BASELINE_ARM, -0.39), _arm(PCA_CONTROL, -0.70))
        args = CompareObjectivesArgs(downstream_controls=[])

        assert PCA_CONTROL not in _downstream_arms(args, comparison)

    def test_should_skip_a_downstream_control_that_was_not_requested_as_a_control(self) -> None:
        args = CompareObjectivesArgs(controls=[NOISE_CONTROL])

        assert COMMITTED_CONTROL not in _downstream_arms(args, _comparison(_arm(BASELINE_ARM, -0.39)))


class TestReportFormatting:
    def test_should_render_a_missing_metric_as_not_available(self) -> None:
        assert _format_metric(None) == "n/a"

    def test_should_render_a_measured_metric_to_four_decimals(self) -> None:
        assert _format_metric(0.8125) == "0.8125"

    def test_should_render_missing_recall_as_not_available(self) -> None:
        assert _format_recall(None) == "n/a"

    def test_should_render_recall_at_each_depth(self) -> None:
        assert _format_recall({5: 0.5, 1: 0.25}) == "1:0.2500 5:0.5000"

    def test_should_write_one_table_row_per_arm(self) -> None:
        rows = _arm_rows([_arm(BASELINE_ARM, -0.39), _arm(CHALLENGER_ARM, -0.45)])

        assert len(rows) == 4

    def test_should_mark_a_challenger_that_fails_the_rule(self) -> None:
        rows = _margin_rows(_comparison(_arm(BASELINE_ARM, -0.39), _arm(CHALLENGER_ARM, -0.40)))

        assert rows[-1].endswith("| no - margin under threshold |")

    def test_should_render_an_unmeasurable_margin_as_not_available(self) -> None:
        comparison = _comparison(_arm(BASELINE_ARM, -0.39, stdev_rho=0.0), _arm(CHALLENGER_ARM, -0.60, stdev_rho=0.0))

        assert _format_margin(comparison, comparison.challengers()[0]) == "n/a"

    def test_should_render_a_measurable_margin_in_pooled_sigma(self) -> None:
        comparison = _comparison(_arm(BASELINE_ARM, -0.40), _arm(CHALLENGER_ARM, -0.50))

        assert _format_margin(comparison, comparison.challengers()[0]) == "5.00"

    def test_should_mark_a_challenger_that_clears_the_rule(self) -> None:
        rows = _margin_rows(_comparison(_arm(BASELINE_ARM, -0.39), _arm(CHALLENGER_ARM, -0.60)))

        assert rows[-1].endswith("| yes |")

    def test_should_state_that_the_committed_projector_is_unchanged_when_the_baseline_holds(self) -> None:
        sentence = _adoption_sentence(_comparison(_arm(BASELINE_ARM, -0.39), _arm(CHALLENGER_ARM, -0.40)))

        assert "unchanged" in sentence

    def test_should_state_that_the_projector_is_retrained_when_a_challenger_wins(self) -> None:
        sentence = _adoption_sentence(_comparison(_arm(BASELINE_ARM, -0.39), _arm(CHALLENGER_ARM, -0.60)))

        assert "retrained" in sentence

    def test_should_hold_the_shipped_artifact_when_it_outscores_the_adopted_arm(self) -> None:
        assert "left in place" in _adoption_sentence(_held_artifact_comparison())

    def test_should_quote_both_accuracies_when_the_shipped_artifact_is_held(self) -> None:
        assert "0.8200 against the adopted arm's 0.7300" in _adoption_sentence(_held_artifact_comparison())

    def test_should_replace_the_shipped_artifact_when_the_adopted_arm_matches_its_accuracy(self) -> None:
        comparison = _comparison(
            _arm(BASELINE_ARM, -0.39),
            _arm(CHALLENGER_ARM, -0.60, accuracy=0.82),
            controls=[_arm(COMMITTED_CONTROL, -0.38, accuracy=0.82)],
        )

        assert "retrained" in _adoption_sentence(comparison)

    def test_should_replace_the_shipped_artifact_when_no_committed_control_was_scored(self) -> None:
        comparison = _comparison(
            _arm(BASELINE_ARM, -0.39),
            _arm(CHALLENGER_ARM, -0.60),
            controls=[_arm(NOISE_CONTROL, -0.05), _arm(PCA_CONTROL, -0.30)],
        )

        assert "retrained" in _adoption_sentence(comparison)

    def test_should_replace_the_shipped_artifact_when_it_was_not_measured_downstream(self) -> None:
        committed = ObjectiveArmResult(arm=COMMITTED_CONTROL, mean_rho=-0.38, stdev_rho=0.0, seeds=8)
        comparison = _comparison(_arm(BASELINE_ARM, -0.39), _arm(CHALLENGER_ARM, -0.60), controls=[committed])

        assert "retrained" in _adoption_sentence(comparison)

    def test_should_explain_a_challenger_rejected_for_a_margin_under_the_threshold(self) -> None:
        comparison = _comparison(_arm(BASELINE_ARM, -0.39), _arm(CHALLENGER_ARM, -0.40))

        assert _adoption_verdict(comparison, comparison.challengers()[0]) == "no - margin under threshold"

    def test_should_explain_a_challenger_rejected_for_an_unmeasured_accuracy(self) -> None:
        challenger = ObjectiveArmResult(arm=CHALLENGER_ARM, mean_rho=-0.60, stdev_rho=0.02, seeds=8)
        comparison = _comparison(_arm(BASELINE_ARM, -0.39), challenger)

        assert _adoption_verdict(comparison, challenger) == "no - accuracy not measured"

    def test_should_explain_a_challenger_rejected_by_the_accuracy_guard(self) -> None:
        comparison = _comparison(_arm(BASELINE_ARM, -0.39), _arm(CHALLENGER_ARM, -0.60, accuracy=0.5))

        assert _adoption_verdict(comparison, comparison.challengers()[0]) == "no - accuracy guard"

    def test_should_explain_a_challenger_rejected_for_an_unmeasurable_spread(self) -> None:
        comparison = _comparison(_arm(BASELINE_ARM, -0.39, stdev_rho=0.0), _arm(CHALLENGER_ARM, -0.60, stdev_rho=0.0))

        assert _adoption_verdict(comparison, comparison.challengers()[0]) == "no - seed spread is unmeasurable"

    def test_should_mark_a_qualifying_challenger_as_clearing_the_rule(self) -> None:
        comparison = _comparison(_arm(BASELINE_ARM, -0.39), _arm(CHALLENGER_ARM, -0.60))

        assert _adoption_verdict(comparison, comparison.challengers()[0]) == "yes"


class TestHeldOutSplit:
    def test_should_split_the_held_out_encoding_into_selection_and_structure_slices(self) -> None:
        dataset_repository = Mock()
        dataset_repository.get_samples.return_value = [Mock(text="a")] * 6
        embedding_adapter = Mock()
        embedding_adapter.encode_batch.return_value = _embeddings(6)
        args = CompareObjectivesArgs(selection_samples=2, structure_samples=4)

        selection, structure = _held_out_embeddings(dataset_repository, embedding_adapter, args, _config())

        assert (len(selection), len(structure)) == (2, 4)

    def test_should_request_both_slices_in_one_draw_from_the_test_split(self) -> None:
        dataset_repository = Mock()
        dataset_repository.get_samples.return_value = [Mock(text="a")] * 6
        embedding_adapter = Mock()
        embedding_adapter.encode_batch.return_value = _embeddings(6)
        args = CompareObjectivesArgs(selection_samples=2, structure_samples=4)

        _held_out_embeddings(dataset_repository, embedding_adapter, args, _config())

        assert dataset_repository.get_samples.call_args.kwargs["max_samples"] == 6


def _reproduce_line(report_path: Path) -> str:
    lines = report_path.read_text(encoding="utf-8").splitlines()
    return lines[lines.index("```bash") + 1]


def _training_draw(context: SimpleNamespace) -> object:
    return context.dataset.return_value.get_samples.call_args_list[0]


class TestCompareObjectivesCli:
    def _setup(self, mocker, tmp_path, config=None, **overrides) -> SimpleNamespace:
        mocker.patch(f"{MODULE}.SynestheticConfig").from_yaml.return_value = _config() if config is None else config
        dataset = mocker.patch(
            f"{MODULE}.create_dataset_repository", return_value=create_autospec(DatasetRepository, instance=True)
        )
        dataset.return_value.get_samples.return_value = [Mock(text="a")] * 6
        embedding = mocker.patch(f"{MODULE}.SentenceEmbeddingAdapter")
        embedding.return_value.encode_batch.return_value = _embeddings(6)
        load_codebook = mocker.patch(
            f"{MODULE}.load_codebook", return_value=ColorCodebook.create_uniform_grid(bins_per_dimension=2)
        )
        use_case = mocker.patch(f"{MODULE}.CompareStructureObjectivesUseCase")
        use_case.return_value.execute.return_value = _comparison(_arm(BASELINE_ARM, -0.39), _arm(CHALLENGER_ARM, -0.45))
        renderer = mocker.patch(
            f"{MODULE}.MatplotlibFigureRenderer", return_value=create_autospec(FigureRenderer, instance=True)
        )
        mocker.patch("builtins.print")
        args = CompareObjectivesArgs(
            output_path=str(tmp_path / "structure_objective.md"),
            figure_path=str(tmp_path / "structure_objective.png"),
            committed_model_path=str(_committed_artifact(tmp_path)),
            selection_samples=2,
            structure_samples=4,
            **overrides,
        )
        return SimpleNamespace(
            use_case=use_case,
            renderer=renderer,
            embedding=embedding,
            dataset=dataset,
            load_codebook=load_codebook,
            args=args,
        )

    def test_should_load_the_named_codebook_when_a_codebook_name_is_given(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, codebook_name="codebook_64")

        main(context.args)

        context.load_codebook.assert_called_once_with("codebook_64")

    def test_should_exit_with_a_usage_error_when_the_retired_codebook_path_flag_is_given(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(CompareObjectivesArgs, args=["--codebook-path", "codebook_64"])

        assert exited.value.code == 2

    def test_should_draw_the_embeddings_from_the_named_dataset_through_the_registry(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, dataset="newsgroups")

        main(context.args)

        assert context.dataset.call_args_list == [call("newsgroups")]

    def test_should_draw_the_embeddings_from_the_configured_dataset_when_the_flag_is_omitted(
        self, mocker, tmp_path
    ) -> None:
        context = self._setup(mocker, tmp_path, _config(**{"dataset.name": "imdb"}))

        main(context.args)

        assert context.dataset.call_args_list == [call("imdb")]

    def test_should_cap_the_training_draw_at_the_configured_max_samples_when_train_samples_is_omitted(
        self, mocker, tmp_path
    ) -> None:
        context = self._setup(mocker, tmp_path, _config(**{"dataset.max_samples": 7}))

        main(context.args)

        assert _training_draw(context).kwargs["max_samples"] == 7

    def test_should_draw_the_whole_training_split_when_train_samples_is_all(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, train_samples="all")

        main(context.args)

        assert _training_draw(context).kwargs["max_samples"] is None

    def test_should_rank_with_the_configured_distance_when_the_flag_is_omitted(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, _config(**{"distance.metric": "cosine"}))

        main(context.args)

        assert "--distance cosine " in (tmp_path / "structure_objective.md").read_text()

    def test_should_write_the_report_to_the_output_path(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path)

        main(context.args)

        assert "Structure objective alignment" in (tmp_path / "structure_objective.md").read_text()

    def test_should_parse_back_to_the_resolved_args_when_reading_the_reproduce_line(self, mocker, tmp_path) -> None:
        config = _config(**{"dataset.max_samples": 7})
        context = self._setup(
            mocker, tmp_path, config, downstream_arms=[BASELINE_ARM, CHALLENGER_ARM], model_dir="objectives"
        )

        main(context.args)

        tokens = shlex.split(_reproduce_line(tmp_path / "structure_objective.md"))
        assert (tokens[:4], tyro.cli(CompareObjectivesArgs, args=tokens[4:])) == (
            ["tox", "-e", "compare_objectives", "--"],
            resolve_flags(context.args, config).args,
        )

    def test_should_name_the_codebook_with_the_codebook_name_flag_in_the_reproduce_command(
        self, mocker, tmp_path
    ) -> None:
        context = self._setup(mocker, tmp_path, codebook_name="codebook_64")

        main(context.args)

        assert "--codebook-name codebook_64 " in _reproduce_line(tmp_path / "structure_objective.md")

    def test_should_record_the_adoption_rule_parameters_in_the_reproduce_command(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path)

        main(context.args)

        assert "--adoption-threshold-sigma 2.0 --max-accuracy-drop 0.01 " in _reproduce_line(
            tmp_path / "structure_objective.md"
        )

    def test_should_record_every_seed_in_the_reproduce_command(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, seeds=[1, 2])

        main(context.args)

        assert " --seeds 1 2 " in _reproduce_line(tmp_path / "structure_objective.md")

    def test_should_write_one_report_row_per_arm(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path)

        main(context.args)

        report = (tmp_path / "structure_objective.md").read_text()
        assert report.count(f"| {BASELINE_ARM} |") == 1

    def test_should_record_the_adopted_arm_in_the_report(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path)

        main(context.args)

        assert "Adopted arm" in (tmp_path / "structure_objective.md").read_text()

    def test_should_render_the_final_comparison_to_the_figure_path(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path)
        nominating = _comparison(_arm(BASELINE_ARM, -0.39), _arm(CHALLENGER_ARM, -0.45))
        final = _comparison(_arm(BASELINE_ARM, -0.41), _arm(CHALLENGER_ARM, -0.52))
        context.use_case.return_value.execute.side_effect = [nominating, final]

        main(context.args)

        context.renderer.return_value.render_objective_comparison.assert_called_once_with(
            final, context.args.figure_path
        )

    def test_should_forward_the_requested_arms_to_the_use_case(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, arms=[BASELINE_ARM])

        main(context.args)

        assert context.use_case.return_value.execute.call_args.kwargs["arms"] == [BASELINE_ARM]

    def test_should_nominate_downstream_arms_on_a_second_pass(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path)

        main(context.args)

        assert context.use_case.return_value.execute.call_args.kwargs["downstream_arms"] == [
            BASELINE_ARM,
            CHALLENGER_ARM,
            COMMITTED_CONTROL,
        ]

    def test_should_pin_the_downstream_seeds_on_the_second_pass(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, downstream_seeds=[7, 8])

        main(context.args)

        assert context.use_case.return_value.execute.call_args.kwargs["downstream_seeds"] == [7, 8]

    def test_should_withhold_the_decision_log_on_the_nominating_pass(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path)

        main(context.args)

        assert context.use_case.return_value.execute.call_args_list[0].kwargs["log_decision"] is False

    def test_should_derive_the_downstream_bit_budget_from_the_loaded_codebook(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path)

        main(context.args)

        assert context.use_case.call_args.kwargs["downstream_bits_per_token"] == 3.0

    def test_should_run_a_single_pass_when_no_downstream_arm_is_nominated(self, mocker, tmp_path) -> None:
        context = self._setup(
            mocker, tmp_path, downstream_top_k=0, arms=[BASELINE_ARM], seeds=[3], controls=[NOISE_CONTROL]
        )

        main(context.args)

        context.use_case.return_value.execute.assert_called_once_with(
            train_embeddings=ANY,
            eval_embeddings=ANY,
            arms=[BASELINE_ARM],
            seeds=[3],
            baseline_arm=BASELINE_ARM,
            controls=[NOISE_CONTROL],
            log_decision=False,
            correlation_id=ANY,
        )

    def test_should_repeat_the_requested_axes_on_the_downstream_pass_when_arms_are_nominated(
        self, mocker, tmp_path
    ) -> None:
        context = self._setup(
            mocker,
            tmp_path,
            arms=[BASELINE_ARM, CHALLENGER_ARM],
            seeds=[3],
            controls=[NOISE_CONTROL, COMMITTED_CONTROL],
            downstream_seeds=[5],
        )

        main(context.args)

        context.use_case.return_value.execute.assert_called_with(
            train_embeddings=ANY,
            eval_embeddings=ANY,
            arms=[BASELINE_ARM, CHALLENGER_ARM],
            seeds=[3],
            baseline_arm=BASELINE_ARM,
            controls=[NOISE_CONTROL, COMMITTED_CONTROL],
            downstream_arms=[BASELINE_ARM, CHALLENGER_ARM, COMMITTED_CONTROL],
            downstream_seeds=[5],
            correlation_id=ANY,
        )

    def test_should_score_the_structure_slice_against_the_training_split_on_both_passes(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path)
        train = _embeddings(6)
        held_out = np.random.default_rng(1).normal(size=(6, EMBEDDING_DIM)).astype(np.float32)
        context.embedding.return_value.encode_batch.side_effect = [train, held_out]

        main(context.args)

        passes = context.use_case.return_value.execute.call_args_list
        passed = [(run.kwargs["train_embeddings"] is train, run.kwargs["eval_embeddings"].tolist()) for run in passes]
        assert passed == [(True, held_out[2:].tolist())] * 2

    def test_should_still_log_the_decision_when_no_downstream_arm_is_nominated(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path, downstream_top_k=0)

        main(context.args)

        execute = context.use_case.return_value.execute
        context.use_case.return_value.log_decision.assert_called_once_with(
            execute.return_value, execute.call_args.kwargs["correlation_id"]
        )

    def test_should_thread_one_correlation_id_through_both_passes(self, mocker, tmp_path) -> None:
        context = self._setup(mocker, tmp_path)

        main(context.args)

        ids = {call.kwargs["correlation_id"] for call in context.use_case.return_value.execute.call_args_list}
        assert len(ids) == 1


@pytest.mark.usefixtures("isolated_torch_rng")
class TestDownstreamFactories:
    def _cache(self, mocker) -> TrainedMapperCache:
        mocker.patch(f"{MODULE}.TrainColorMappingUseCase")
        return TrainedMapperCache(CompareObjectivesArgs(), _config(), _embeddings(4))

    def test_should_build_a_classification_use_case_over_the_trained_mapper(self, mocker) -> None:
        factory = _build_evaluate_factory(
            self._cache(mocker),
            CompareObjectivesArgs(),
            _config(**{"distance.metric": "jensen_shannon"}),
            Mock(),
            ColorCodebook.create_uniform_grid(bins_per_dimension=2),
        )

        assert isinstance(factory(_request(BASELINE_ARM)), EvaluateUseCase)

    def test_should_build_a_retrieval_use_case_over_the_trained_mapper(self, mocker) -> None:
        factory = _build_retrieval_factory(
            self._cache(mocker),
            CompareObjectivesArgs(),
            _config(**{"distance.metric": "jensen_shannon"}),
            Mock(),
            ColorCodebook.create_uniform_grid(bins_per_dimension=2),
        )

        assert isinstance(factory(_request(BASELINE_ARM)), RetrievalEvaluateUseCase)

    @pytest.mark.parametrize("build_factory", [_build_evaluate_factory, _build_retrieval_factory])
    def test_should_rank_with_the_requested_distance_over_the_codebook_when_building_a_downstream_use_case(
        self, mocker, build_factory
    ) -> None:
        distance_factory = mocker.patch(f"{MODULE}.create_distance_calculator")
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=2)
        config = _config(**{"distance.metric": "cosine"})
        factory = build_factory(self._cache(mocker), CompareObjectivesArgs(), config, Mock(), codebook)

        factory(_request(BASELINE_ARM))

        distance_factory.assert_called_once_with("cosine", codebook, config.distance)

    @pytest.mark.parametrize("build_factory", [_build_evaluate_factory, _build_retrieval_factory])
    def test_should_draw_the_configured_splits_when_building_a_downstream_use_case(self, mocker, build_factory) -> None:
        mocker.patch(f"{MODULE}.create_dataset_repository")
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=2)
        config = _config(**{"dataset.train_split": "validation", "dataset.test_split": "train"})
        factory = build_factory(self._cache(mocker), CompareObjectivesArgs(), config, Mock(), codebook)

        use_case = factory(_request(BASELINE_ARM))

        assert (use_case.train_split, use_case.test_split) == ("validation", "train")

    @pytest.mark.parametrize("build_factory", [_build_evaluate_factory, _build_retrieval_factory])
    def test_should_draw_from_the_repository_the_registry_builds_for_the_named_dataset_when_building_a_use_case(
        self, mocker, build_factory
    ) -> None:
        registry = mocker.patch(f"{MODULE}.create_dataset_repository")
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=2)
        config = _config(**{"dataset.name": "imdb"})
        factory = build_factory(self._cache(mocker), CompareObjectivesArgs(), config, Mock(), codebook)

        use_case = factory(_request(BASELINE_ARM))

        assert (registry.call_args.args, use_case.dataset_repository) == (("imdb",), registry.return_value)


class TestCommittedControl:
    def test_should_read_the_committed_artifact_from_disk_instead_of_training(self, mocker) -> None:
        train_use_case = mocker.patch(f"{MODULE}.TrainColorMappingUseCase")
        load_weights = mocker.patch.object(PyTorchColorMapper, "load_weights")
        cache = TrainedMapperCache(CompareObjectivesArgs(), _config(), _embeddings(4))

        cache.mapper(_request(COMMITTED_CONTROL))

        assert load_weights.call_count == 1 and train_use_case.call_count == 0

    def test_should_load_the_committed_artifact_from_the_configured_path(self, mocker) -> None:
        load_weights = mocker.patch.object(PyTorchColorMapper, "load_weights")
        args = CompareObjectivesArgs(committed_model_path="artifacts/models/other.pth")
        cache = TrainedMapperCache(args, _config(), _embeddings(4))

        cache.mapper(_request(COMMITTED_CONTROL))

        assert load_weights.call_args.args[0] == "artifacts/models/other.pth"

    def test_should_release_the_epoch_checkpoints_after_training_an_arm(self, mocker) -> None:
        train_use_case = mocker.patch(f"{MODULE}.TrainColorMappingUseCase")
        train_use_case.return_value.execute.side_effect = lambda **kwargs: _stash_checkpoint(train_use_case)
        cache = TrainedMapperCache(CompareObjectivesArgs(), _config(), _embeddings(4))

        mapper = cache.mapper(_request(BASELINE_ARM))

        assert mapper.epoch_checkpoints() == []


class TestRequestValidation:
    def test_should_reject_a_misspelled_arm_before_any_training(self) -> None:
        args = CompareObjectivesArgs(arms=[BASELINE_ARM, "delta_e_corelation"])

        with pytest.raises(ValueError, match="Unknown arm: delta_e_corelation"):
            _reject_unrunnable_request(args)

    def test_should_reject_a_misspelled_control_before_any_training(self) -> None:
        args = CompareObjectivesArgs(controls=["nosie"])

        with pytest.raises(ValueError, match="Unknown arm: nosie"):
            _reject_unrunnable_request(args)

    def test_should_reject_an_arm_list_without_the_baseline(self) -> None:
        args = CompareObjectivesArgs(arms=[CHALLENGER_ARM])

        with pytest.raises(ValueError, match="must include the baseline arm"):
            _reject_unrunnable_request(args)

    def test_should_reject_a_downstream_arm_that_is_not_backed_by_a_mapper(self) -> None:
        args = CompareObjectivesArgs(downstream_arms=[PCA_CONTROL])

        with pytest.raises(ValueError, match="Unknown downstream arm: pca3"):
            _reject_unrunnable_request(args)

    def test_should_reject_an_empty_seed_list(self) -> None:
        args = CompareObjectivesArgs(seeds=[])

        with pytest.raises(ValueError, match="seeds must name at least one value"):
            _reject_unrunnable_request(args)

    def test_should_reject_a_repeated_seed(self) -> None:
        args = CompareObjectivesArgs(seeds=[42, 42])

        with pytest.raises(ValueError, match="seeds must not repeat a value"):
            _reject_unrunnable_request(args)

    def test_should_reject_an_arm_that_is_also_listed_as_a_control(self) -> None:
        args = CompareObjectivesArgs(controls=[BASELINE_ARM, NOISE_CONTROL])

        with pytest.raises(ValueError, match="an arm cannot also be a control"):
            _reject_unrunnable_request(args)

    def test_should_reject_an_empty_k_value_list(self) -> None:
        args = CompareObjectivesArgs(k_values=[])

        with pytest.raises(ValueError, match="k-values must name at least one value"):
            _reject_unrunnable_request(args)

    def test_should_reject_explicit_downstream_arms_without_the_baseline(self) -> None:
        args = CompareObjectivesArgs(downstream_arms=["margin_ranking"])

        with pytest.raises(ValueError, match="downstream arms must include the baseline arm"):
            _reject_unrunnable_request(args)

    def test_should_reject_a_missing_committed_projector(self, tmp_path) -> None:
        args = CompareObjectivesArgs(committed_model_path=str(tmp_path / "absent.pth"))

        with pytest.raises(FileNotFoundError, match="Committed projector not found"):
            _reject_unrunnable_request(args)

    def test_should_skip_the_artifact_check_when_the_committed_control_is_not_requested(self, tmp_path) -> None:
        args = CompareObjectivesArgs(
            controls=[NOISE_CONTROL], downstream_controls=[], committed_model_path=str(tmp_path / "absent.pth")
        )

        assert _reject_unrunnable_request(args) is None

    def test_should_accept_the_default_request(self, tmp_path) -> None:
        args = CompareObjectivesArgs(committed_model_path=str(_committed_artifact(tmp_path)))

        assert _reject_unrunnable_request(args) is None


class TestBitsPerToken:
    def test_should_derive_the_bit_budget_from_the_codebook_size(self) -> None:
        assert _bits_per_token(ColorCodebook.create_uniform_grid(bins_per_dimension=16)) == 12.0

    def test_should_derive_a_smaller_bit_budget_from_a_smaller_codebook(self) -> None:
        assert _bits_per_token(ColorCodebook.create_uniform_grid(bins_per_dimension=4)) == 6.0
