import json
import logging
import math
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, List, Optional, Sequence, Tuple
from unittest.mock import Mock, call, create_autospec, patch

import numpy as np
import numpy.typing as npt
import pytest
import tyro
from assertpy import assert_that

from colors_of_meaning.domain.model.ablation_result import AblationResult
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.evaluation_result import EvaluationResult
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.interface.cli.ablate import (
    AblateArgs,
    MAX_STRUCTURE_SAMPLES,
    main,
    _build_classifier_factory,
    _structure_sample_budget,
)
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig

ABLATE = "colors_of_meaning.interface.cli.ablate"
RUN_CONFIG = SynestheticConfig().with_overrides({"dataset.max_samples": 100})
TRAINING_COLOURS = [
    LabColor(l=20.0, a=10.0, b=-10.0),
    LabColor(l=50.0, a=-40.0, b=30.0),
    LabColor(l=80.0, a=5.0, b=60.0),
]
TRAINING_DOCUMENTS = ["First sentence. Second one!", "A third sentence."]


def _scripted_results() -> List[AblationResult]:
    result = EvaluationResult(accuracy=0.81, macro_f1=0.79, recall_at_k={}, mrr=0.7)
    return [
        AblationResult("grid4096", "wasserstein", result, -0.6),
        AblationResult("grid4096", "cosine", result, -0.55),
    ]


def _training_sentence_embeddings() -> npt.NDArray:
    return np.repeat(np.arange(len(TRAINING_COLOURS), dtype=np.float32)[:, None], 4, axis=0).reshape(-1, 1)


def _colour_of(embedding_row: npt.NDArray) -> LabColor:
    return TRAINING_COLOURS[int(embedding_row[0])]


def _projector() -> Mock:
    projector = create_autospec(ColorMapper, instance=True)
    projector.embed_batch_to_lab.side_effect = lambda embeddings: [_colour_of(row) for row in embeddings]
    return projector


def _dataset() -> Mock:
    dataset = Mock()
    dataset.get_samples.return_value = [Mock(text=text) for text in TRAINING_DOCUMENTS]
    return dataset


def _embedder() -> Mock:
    embedder = Mock()
    embedder.encode_batch.return_value = np.zeros((1, 1), dtype=np.float32)
    embedder.encode_corpus_sentences.return_value = _training_sentence_embeddings()
    return embedder


@contextmanager
def _patched_collaborators(
    config: SynestheticConfig = RUN_CONFIG, load_color_mapper: Optional[Mock] = None
) -> Iterator[SimpleNamespace]:
    with ExitStack() as stack:
        patched = SimpleNamespace(
            config_class=stack.enter_context(patch(f"{ABLATE}.SynestheticConfig")),
            registry=stack.enter_context(patch(f"{ABLATE}.create_dataset_repository", return_value=_dataset())),
            embedder_class=stack.enter_context(patch(f"{ABLATE}.SentenceEmbeddingAdapter", return_value=_embedder())),
            load_color_mapper=stack.enter_context(
                patch(f"{ABLATE}.load_color_mapper", load_color_mapper or Mock(return_value=_projector()))
            ),
            use_case_class=stack.enter_context(patch(f"{ABLATE}.AblationSweepUseCase")),
            print=stack.enter_context(patch("builtins.print")),
        )
        patched.config_class.from_yaml.return_value = config
        stack.enter_context(patch(f"{ABLATE}.SpearmanStructurePreservationEvaluator"))
        stack.enter_context(patch(f"{ABLATE}.SklearnMetricsCalculator"))
        yield patched


def _ablate_args(
    output_path: Path,
    distance: Tuple[str, ...] = ("wasserstein", "cosine"),
    dataset_name: Optional[str] = None,
    mapper_type: str = "unconstrained",
    codebooks: Optional[Sequence[str]] = ("grid4096=grid:16",),
) -> AblateArgs:
    args = AblateArgs(
        config="configs/base.yaml",
        dataset=dataset_name,
        distance=list(distance),
        model_path="model.pth",
        mapper_type=mapper_type,
        output_path=str(output_path),
    )
    if codebooks is not None:
        args.codebooks = list(codebooks)
    return args


def _run_main(
    tmp_path: Path,
    scripted_results: List[AblationResult],
    distance: Tuple[str, ...] = ("wasserstein", "cosine"),
    dataset_name: Optional[str] = None,
    config: SynestheticConfig = RUN_CONFIG,
    mapper_type: str = "unconstrained",
    load_color_mapper: Optional[Mock] = None,
    codebooks: Optional[Sequence[str]] = ("grid4096=grid:16",),
) -> SimpleNamespace:
    output_path = tmp_path / "sweep.json"
    with _patched_collaborators(config, load_color_mapper) as patched:
        patched.output_path = output_path
        patched.use_case_class.return_value.execute.return_value = scripted_results
        main(_ablate_args(output_path, distance, dataset_name, mapper_type, codebooks))
    return patched


def _swept_codebooks(patched: SimpleNamespace) -> List[Tuple[str, int]]:
    return [(label, codebook.num_bins) for label, codebook in patched.use_case_class.call_args.kwargs["codebooks"]]


def _palette_warnings(caplog: pytest.LogCaptureFixture) -> List[int]:
    return [vars(record)["palette_size"] for record in caplog.records if record.levelno == logging.WARNING]


def _written_row(patched: SimpleNamespace) -> dict:
    return json.loads(patched.output_path.read_text())[0]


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
        load_color_mapper = Mock(return_value=_projector())

        _run_main(tmp_path, _scripted_results(), mapper_type="structured", load_color_mapper=load_color_mapper)

        load_color_mapper.assert_called_once_with("structured", RUN_CONFIG, "model.pth")

    def test_should_default_to_a_grid_and_a_learned_palette_at_two_matched_sizes_when_args_created(self) -> None:
        args = AblateArgs()

        assert args.codebooks == [
            "grid1000=grid:10",
            "learned1000=learned:1000",
            "grid4096=grid:16",
            "learned4096=learned:4096",
        ]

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
        patched = _run_main(tmp_path, _scripted_results(), distance=("sinkhorn", "cosine"))

        assert patched.use_case_class.call_args.kwargs["metric_names"] == ["sinkhorn", "cosine"]

    def test_should_sweep_over_the_repository_the_registry_builds_for_the_named_dataset(self, tmp_path: Path) -> None:
        patched = _run_main(tmp_path, _scripted_results(), dataset_name="newsgroups")

        assert (patched.registry.call_args.args, patched.use_case_class.call_args.kwargs["dataset_repository"]) == (
            ("newsgroups",),
            patched.registry.return_value,
        )

    def test_should_sweep_over_the_configured_dataset_when_the_dataset_flag_is_omitted(self, tmp_path: Path) -> None:
        config = RUN_CONFIG.with_overrides({"dataset.name": "imdb"})

        patched = _run_main(tmp_path, _scripted_results(), config=config)

        patched.registry.assert_called_once_with("imdb")

    def test_should_sweep_on_the_configured_splits_when_the_config_names_them(self, tmp_path: Path) -> None:
        config = RUN_CONFIG.with_overrides({"dataset.train_split": "validation", "dataset.test_split": "train"})

        patched = _run_main(tmp_path, _scripted_results(), config=config)

        assert (
            patched.use_case_class.call_args.kwargs["train_split"],
            patched.use_case_class.call_args.kwargs["test_split"],
        ) == ("validation", "train")

    def test_should_write_artifact_with_row_per_cell_when_main_runs(self, tmp_path: Path) -> None:
        patched = _run_main(tmp_path, _scripted_results())

        written = json.loads(patched.output_path.read_text())

        assert_that(written).is_length(2)

    def test_should_print_row_per_cell_when_main_runs(self, tmp_path: Path) -> None:
        patched = _run_main(tmp_path, _scripted_results())

        data_rows = [line for line in _printed_lines(patched.print) if line.startswith("grid4096 |")]

        assert len(data_rows) == 2

    def test_should_write_the_bits_per_token_and_the_distinct_colours_of_each_cells_codebook(
        self, tmp_path: Path
    ) -> None:
        results = [AblationResult("grid1000", "wasserstein", _scripted_results()[0].result, -0.6)]

        patched = _run_main(tmp_path, results, codebooks=("grid1000=grid:10",))

        assert (_written_row(patched)["bits_per_token"], _written_row(patched)["distinct_colours"]) == (
            math.log2(1000),
            1000,
        )

    def test_should_print_the_bits_per_token_and_the_distinct_colours_in_each_row(self, tmp_path: Path) -> None:
        results = [AblationResult("grid1000", "wasserstein", _scripted_results()[0].result, -0.6)]

        patched = _run_main(tmp_path, results, codebooks=("grid1000=grid:10",))

        assert "grid1000 | wasserstein | 9.97 | 1000 | 0.8100 | 0.7900 | -0.6000" in _printed_lines(patched.print)

    def test_should_head_the_table_with_the_bits_per_token_and_the_distinct_colours(self, tmp_path: Path) -> None:
        patched = _run_main(tmp_path, _scripted_results())

        assert (
            "codebook | metric | bits_per_token | distinct_colours | accuracy | macro_f1 | structure_correlation"
            in _printed_lines(patched.print)
        )

    def test_should_count_only_the_distinct_colours_of_a_learned_palette_larger_than_its_training_colours(
        self, tmp_path: Path
    ) -> None:
        results = [AblationResult("learned64", "wasserstein", _scripted_results()[0].result, -0.6)]

        patched = _run_main(tmp_path, results, codebooks=("learned64=learned:64",))

        assert (_written_row(patched)["bits_per_token"], _written_row(patched)["distinct_colours"]) == (6.0, 3)


class TestAblateCodebooks:
    def test_should_build_the_default_codebooks_at_their_matched_sizes_when_no_codebook_artifact_exists(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)

        patched = _run_main(tmp_path, [], codebooks=None)

        assert _swept_codebooks(patched) == [
            ("grid1000", 1000),
            ("learned1000", 1000),
            ("grid4096", 4096),
            ("learned4096", 4096),
        ]

    def test_should_create_no_codebook_directory_when_building_the_default_codebooks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)

        _run_main(tmp_path, [], codebooks=None)

        assert not (tmp_path / "artifacts").exists()

    def test_should_fit_the_learned_palette_on_the_configured_training_draw_when_a_learned_spec_is_given(
        self, tmp_path: Path
    ) -> None:
        config = RUN_CONFIG.with_overrides({"dataset.train_split": "validation", "training.seed": 7})

        patched = _run_main(tmp_path, [], config=config, codebooks=("learned8=learned:8",))

        assert patched.registry.return_value.get_samples.call_args_list[0] == call(
            split="validation", max_samples=100, seed=7
        )

    def test_should_fit_the_learned_palette_of_the_given_size_with_the_configured_seed_when_a_learned_spec_is_given(
        self, tmp_path: Path
    ) -> None:
        config = RUN_CONFIG.with_overrides({"training.seed": 7})

        with patch(f"{ABLATE}.LearnedColorCodebookFactory") as factory_class:
            factory_class.return_value.build.return_value = ColorCodebook.create_uniform_grid(bins_per_dimension=2)
            _run_main(tmp_path, [], config=config, codebooks=("learned8=learned:8",))

        assert factory_class.return_value.build.call_args.args[1:] == (8, 7)

    def test_should_encode_the_training_sentences_once_in_one_batch_when_two_learned_specs_are_given(
        self, tmp_path: Path
    ) -> None:
        config = RUN_CONFIG.with_overrides({"training.batch_size": 16})

        patched = _run_main(tmp_path, [], config=config, codebooks=("a=learned:2", "b=learned:3"))

        assert patched.embedder_class.return_value.encode_corpus_sentences.call_args_list == [
            call(TRAINING_DOCUMENTS, batch_size=16)
        ]

    def test_should_encode_no_training_sentences_when_no_learned_spec_is_given(self, tmp_path: Path) -> None:
        patched = _run_main(tmp_path, [], codebooks=("grid8=grid:2",))

        assert patched.embedder_class.return_value.encode_corpus_sentences.call_args_list == []

    def test_should_fit_the_learned_palette_through_the_projector_on_the_training_sentences(
        self, tmp_path: Path
    ) -> None:
        patched = _run_main(tmp_path, [], codebooks=("learned3=learned:3",))

        palette = patched.use_case_class.call_args.kwargs["codebooks"][0][1]
        np.testing.assert_allclose(
            sorted((colour.l, colour.a, colour.b) for colour in palette.colors),
            sorted((colour.l, colour.a, colour.b) for colour in TRAINING_COLOURS),
            atol=1e-4,
        )

    def test_should_warn_once_per_learned_palette_larger_than_the_distinct_training_colours(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=ABLATE):
            _run_main(tmp_path, [], codebooks=("a=learned:4", "b=grid:2", "c=learned:64"))

        assert _palette_warnings(caplog) == [4, 64]

    def test_should_warn_with_the_distinct_training_colours_when_a_learned_palette_is_larger(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=ABLATE):
            _run_main(tmp_path, [], codebooks=("a=learned:4",))

        assert vars(caplog.records[-1])["distinct_training_colours"] == 3

    def test_should_not_warn_when_the_learned_palette_fits_within_the_distinct_training_colours(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=ABLATE):
            _run_main(tmp_path, [], codebooks=("a=learned:3", "b=learned:2"))

        assert _palette_warnings(caplog) == []

    @pytest.mark.parametrize(
        "codebooks, error",
        [
            (("grid16",), ValueError),
            (("a=grid:ten",), ValueError),
            (("a=uniform:16",), ValueError),
            (("coarse=grid:1",), ValueError),
            (("a=grid:16", "a=learned:64"), ValueError),
            (("a=grid:16", "b=codebook_that_was_never_saved"), FileNotFoundError),
        ],
    )
    def test_should_fail_before_embedding_anything_when_a_codebook_spec_is_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        codebooks: Tuple[str, ...],
        error: type,
    ) -> None:
        monkeypatch.chdir(tmp_path)

        with _patched_collaborators() as patched, pytest.raises(error):
            main(_ablate_args(tmp_path / "sweep.json", codebooks=codebooks))

        assert (patched.embedder_class.mock_calls, patched.registry.mock_calls, list(tmp_path.iterdir())) == (
            [],
            [],
            [],
        )
