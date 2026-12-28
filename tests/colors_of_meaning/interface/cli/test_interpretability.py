import shlex
from dataclasses import replace
from pathlib import Path
from typing import List, Tuple, cast
from unittest.mock import Mock, create_autospec, patch

import pytest
import tyro

from colors_of_meaning.domain.service.color_mapper import ColorMapper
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
    AxisSpread,
    ConfidenceInterval,
    InterpretabilityReport,
)
from colors_of_meaning.infrastructure.dataset.ag_news_dataset_adapter import AGNewsDatasetAdapter
from colors_of_meaning.infrastructure.dataset.imdb_dataset_adapter import IMDBDatasetAdapter
from colors_of_meaning.infrastructure.dataset.newsgroups_dataset_adapter import NewsgroupsDatasetAdapter
from colors_of_meaning.interface.cli.interpretability import (
    InterpretabilityArgs,
    _build_use_case,
    _claimed_rows,
    _corpus,
    _diagnostic_rows,
    _load_mapper,
    _provenance_line,
    _report_lines,
    _specificity_rows,
    _spread_line,
    _untrained_mapper_factory,
    _validate_args,
    main,
)
from colors_of_meaning.shared.synesthetic_config import StructuredMapperConfig, SynestheticConfig

CLI = "colors_of_meaning.interface.cli.interpretability"
INTERPRETABILITY_CONFIG = "configs/interpretability.yaml"


def _association(
    axis: str = LIGHTNESS_AXIS,
    signal: str = SENTIMENT_SIGNAL,
    dataset: str = "IMDB",
    score: float = 0.60024,
    difference_low: float = 0.38251,
) -> AxisAssociation:
    return AxisAssociation(
        axis=axis,
        signal=signal,
        dataset=dataset,
        statistic="point-biserial",
        score=score,
        interval=ConfidenceInterval(0.58104, 0.61949),
        untrained_upper=0.15722,
        label_free_reference=0.18641,
        reference_difference_interval=ConfidenceInterval(difference_low, 0.44287),
        full_embedding_reference=0.64913,
    )


def _specificity(axis: str, claimed: str, values: Tuple[float, float, float, float]) -> AxisSpecificity:
    signals = (SENTIMENT_SIGNAL, CONCRETENESS_SIGNAL, PLACEHOLDER_CONCRETENESS_SIGNAL, LENGTH_SIGNAL)
    return AxisSpecificity(axis, "IMDB", claimed, dict(zip(signals, values, strict=True)))


def _report() -> InterpretabilityReport:
    return InterpretabilityReport(
        claimed=(
            _association(),
            _association(axis=HUE_AXIS, signal=TOPIC_SIGNAL, dataset="AG News", score=0.30841, difference_low=-0.0583),
        ),
        diagnostics=(_association(axis=HUE_AXIS, score=0.14931),),
        specificity=(
            _specificity(LIGHTNESS_AXIS, SENTIMENT_SIGNAL, (0.60024, -0.00987, -0.05121, -0.07671)),
            _specificity(CHROMA_AXIS, CONCRETENESS_SIGNAL, (-0.35681, 0.15702, 0.21651, 0.24472)),
        ),
        spreads=(
            AxisSpread(LIGHTNESS_AXIS, "IMDB", 7.012, 36.61, 58.84),
            AxisSpread(CHROMA_AXIS, "IMDB", 1.18, 70.58, 74.49),
        ),
        occupied_hue_bins=14,
        hue_bin_count=16,
    )


def _config_with(num_clusters: int = 16, seed: int = 42) -> SynestheticConfig:
    config = SynestheticConfig.from_yaml(INTERPRETABILITY_CONFIG)
    structured = cast(StructuredMapperConfig, config.structured_mapper)
    return replace(
        config,
        training=replace(config.training, seed=seed),
        structured_mapper=replace(structured, num_clusters=num_clusters),
    )


def _args(**overrides: object) -> InterpretabilityArgs:
    return InterpretabilityArgs(**overrides)  # type: ignore[arg-type]


def _report_text(**overrides: object) -> str:
    return "\n".join(_report_lines(_args(**overrides), _report()))


class TestInterpretabilityArgs:
    def test_should_use_four_thousand_test_documents_when_not_told_otherwise(self) -> None:
        assert _args().max_samples == 4000

    def test_should_use_both_topic_datasets_when_not_told_otherwise(self) -> None:
        assert _args().topic_datasets == ["ag_news", "newsgroups"]

    def test_should_use_fifty_untrained_networks_when_not_told_otherwise(self) -> None:
        assert _args().null_seeds == 50

    def test_should_read_the_glasgow_norms_from_artifacts_when_not_told_otherwise(self) -> None:
        assert _args().concreteness_norms == "artifacts/lexicons/glasgow_norms.csv"

    def test_should_raise_when_topic_datasets_and_models_differ_in_length(self) -> None:
        with pytest.raises(ValueError, match="topic"):
            _validate_args(_args(topic_datasets=["ag_news"], topic_models=["a.pth", "b.pth"]))

    def test_should_accept_the_arguments_when_topic_datasets_and_models_match(self) -> None:
        assert _validate_args(_args(topic_datasets=["ag_news"], topic_models=["a.pth"])) is None


class TestInterpretabilityCorpora:
    @patch("colors_of_meaning.infrastructure.dataset.newsgroups_dataset_adapter.fetch_20newsgroups", Mock())
    @pytest.mark.parametrize(
        "dataset, adapter_class",
        [("imdb", IMDBDatasetAdapter), ("ag_news", AGNewsDatasetAdapter), ("newsgroups", NewsgroupsDatasetAdapter)],
    )
    def test_should_draw_the_train_then_test_split_from_the_dataset_adapter_when_building_a_corpus(
        self, dataset: str, adapter_class: type
    ) -> None:
        config = SynestheticConfig.from_yaml(INTERPRETABILITY_CONFIG)
        with patch.object(adapter_class, "get_samples", return_value=[]) as get_samples:
            _corpus(dataset, create_autospec(ColorMapper, instance=True), config, 4000)

        assert [drawn.kwargs["split"] for drawn in get_samples.call_args_list] == ["train", "test"]

    def test_should_use_the_configured_size_and_seed_when_drawing_the_training_split(self) -> None:
        config = SynestheticConfig.from_yaml(INTERPRETABILITY_CONFIG)
        with patch.object(IMDBDatasetAdapter, "get_samples", return_value=[]) as get_samples:
            _corpus("imdb", Mock(), config, 4000)

        assert get_samples.call_args_list[0].kwargs == {"split": "train", "max_samples": 2000, "seed": 42}

    def test_should_use_the_requested_size_and_seed_when_drawing_the_test_split(self) -> None:
        config = SynestheticConfig.from_yaml(INTERPRETABILITY_CONFIG)
        with patch.object(IMDBDatasetAdapter, "get_samples", return_value=[]) as get_samples:
            _corpus("imdb", Mock(), config, 4000)

        assert get_samples.call_args_list[1].kwargs == {"split": "test", "max_samples": 4000, "seed": 42}

    @patch("colors_of_meaning.infrastructure.dataset.newsgroups_dataset_adapter.fetch_20newsgroups", Mock())
    def test_should_name_twenty_newsgroups_when_building_its_corpus(self) -> None:
        config = SynestheticConfig.from_yaml(INTERPRETABILITY_CONFIG)
        with patch.object(NewsgroupsDatasetAdapter, "get_samples", return_value=[]):
            corpus = _corpus("newsgroups", Mock(), config, 10)

        assert corpus.name == "20 Newsgroups"

    def test_should_keep_the_given_mapper_when_building_a_corpus(self) -> None:
        mapper = Mock()
        config = SynestheticConfig.from_yaml(INTERPRETABILITY_CONFIG)
        with patch.object(AGNewsDatasetAdapter, "get_samples", return_value=[]):
            corpus = _corpus("ag_news", mapper, config, 10)

        assert corpus.mapper is mapper


class TestInterpretabilityProjectors:
    def test_should_load_the_weights_when_loading_a_projector(self) -> None:
        with patch(f"{CLI}.create_color_mapper") as create:
            _load_mapper(Mock(), "projector.pth")

        create.return_value.load_weights.assert_called_once_with("projector.pth")

    def test_should_build_the_structured_architecture_when_loading_a_projector(self) -> None:
        with patch(f"{CLI}.create_color_mapper") as create:
            _load_mapper(Mock(), "projector.pth")

        assert create.call_args.args[0] == "structured"


class TestInterpretabilityUntrainedNetworks:
    def test_should_use_the_given_seed_when_building_an_untrained_network(self) -> None:
        config = SynestheticConfig.from_yaml(INTERPRETABILITY_CONFIG)
        with patch(f"{CLI}.create_color_mapper") as create:
            _untrained_mapper_factory(config)(7)

        assert create.call_args.args[1].training.seed == 7

    def test_should_build_the_structured_architecture_when_building_an_untrained_network(self) -> None:
        config = SynestheticConfig.from_yaml(INTERPRETABILITY_CONFIG)
        with patch(f"{CLI}.create_color_mapper") as create:
            _untrained_mapper_factory(config)(7)

        assert create.call_args.args[0] == "structured"

    def test_should_leave_the_run_seed_unchanged_when_building_an_untrained_network(self) -> None:
        config = SynestheticConfig.from_yaml(INTERPRETABILITY_CONFIG)
        with patch(f"{CLI}.create_color_mapper"):
            _untrained_mapper_factory(config)(7)

        assert config.training.seed == 42


class TestInterpretabilityUseCaseComposition:
    def test_should_take_the_cluster_count_when_choosing_hue_bins(self) -> None:
        with patch(f"{CLI}.SentenceEmbeddingAdapter"):
            use_case = _build_use_case(_args(), _config_with(num_clusters=12), Mock())

        assert use_case._estimator.hue_bin_count() == 12

    def test_should_pass_the_requested_resample_count_when_building_the_estimator(self) -> None:
        config = SynestheticConfig.from_yaml(INTERPRETABILITY_CONFIG)
        with patch(f"{CLI}.SentenceEmbeddingAdapter"), patch(f"{CLI}.SklearnInterpretabilityEvaluator") as evaluator:
            _build_use_case(_args(bootstrap_resamples=250), config, Mock())

        assert evaluator.call_args.kwargs["bootstrap_resamples"] == 250

    def test_should_seed_the_estimator_from_the_config_when_building_it(self) -> None:
        with patch(f"{CLI}.SentenceEmbeddingAdapter"), patch(f"{CLI}.SklearnInterpretabilityEvaluator") as evaluator:
            _build_use_case(_args(), _config_with(seed=7), Mock())

        assert evaluator.call_args.kwargs["seed"] == 7

    def test_should_seed_the_references_from_the_config_when_building_them(self) -> None:
        with patch(f"{CLI}.SentenceEmbeddingAdapter"), patch(f"{CLI}.SklearnInterpretabilityReferences") as references:
            _build_use_case(_args(), _config_with(seed=7), Mock())

        references.assert_called_once_with(seed=7)

    def test_should_read_the_configured_resource_when_scoring_the_placeholder(self) -> None:
        config = SynestheticConfig.from_yaml(INTERPRETABILITY_CONFIG)
        with patch(f"{CLI}.SentenceEmbeddingAdapter"), patch(f"{CLI}.TsvConcretenessLexicon") as placeholder:
            _build_use_case(_args(), config, Mock())

        placeholder.assert_called_once_with(resource_name="concreteness_placeholder.tsv")

    def test_should_use_the_given_glasgow_lexicon_when_scoring_concreteness(self) -> None:
        lexicon = Mock()
        config = SynestheticConfig.from_yaml(INTERPRETABILITY_CONFIG)
        with patch(f"{CLI}.SentenceEmbeddingAdapter"):
            use_case = _build_use_case(_args(), config, lexicon)

        assert use_case._concreteness_lexicon is lexicon

    def test_should_use_the_requested_number_when_building_untrained_networks(self) -> None:
        config = SynestheticConfig.from_yaml(INTERPRETABILITY_CONFIG)
        with patch(f"{CLI}.SentenceEmbeddingAdapter"):
            use_case = _build_use_case(_args(null_seeds=3), config, Mock())

        assert use_case._null_seeds == 3


class TestInterpretabilityReportRows:
    def test_should_state_the_three_facts_when_formatting_a_claimed_row(self) -> None:
        assert _claimed_rows(_report())[2] == (
            "| lightness <-> sentiment (point-biserial) | IMDB | 0.6002 [0.581, 0.619] | 0.157 | 0.186 | "
            "+0.4138 [0.383, 0.443] | 0.649 | yes | yes | yes |"
        )

    def test_should_mark_specificity_not_applicable_when_formatting_a_topic_row(self) -> None:
        assert _claimed_rows(_report())[3].endswith("| yes | no | n/a |")

    def test_should_show_the_untrained_percentile_when_formatting_a_diagnostic_row(self) -> None:
        assert (
            _diagnostic_rows(_report())[2]
            == "| hue <-> sentiment (point-biserial) | IMDB | 0.1493 [0.581, 0.619] | 0.157 | yes |"
        )

    def test_should_print_each_value_under_its_header_when_the_signals_arrive_reversed(self) -> None:
        chroma = _specificity(CHROMA_AXIS, CONCRETENESS_SIGNAL, (-0.35681, 0.15702, 0.21651, 0.24472))
        reversed_chroma = replace(chroma, associations=dict(reversed(list(chroma.associations.items()))))

        rows = _specificity_rows(replace(_report(), specificity=(reversed_chroma,)))

        assert rows[2] == "| chroma | concreteness | -0.3568 | 0.1570 | 0.2165 | 0.2447 | no |"

    def test_should_keep_signs_to_four_decimals_when_formatting_specificity(self) -> None:
        assert _specificity_rows(_report())[3] == "| chroma | concreteness | -0.3568 | 0.1570 | 0.2165 | 0.2447 | no |"

    def test_should_state_one_decimal_and_bins_used_when_formatting_spread(self) -> None:
        assert _spread_line(_report()) == (
            "Spread on the IMDB test documents: lightness SD 7.0 (p5-p95 36.6-58.8); "
            "chroma SD 1.2 (p5-p95 70.6-74.5); hue uses 14 of 16 bins."
        )


class TestInterpretabilityReportText:
    def test_should_omit_verdict_words_when_writing_the_report(self) -> None:
        assert "VALIDATED" not in _report_text() and "FALSIFIED" not in _report_text()

    def test_should_disclose_the_embedding_window_when_writing_the_report(self) -> None:
        assert "256 word-pieces" in _report_text()

    def test_should_cite_the_glasgow_norms_when_writing_the_report(self) -> None:
        assert "https://doi.org/10.3758/s13428-018-1099-3" in _report_text()

    def test_should_state_lightness_was_trained_toward_its_signal_when_writing_the_report(self) -> None:
        assert "lightness against the sentiment label it was trained toward" in " ".join(_report_text().split())

    def test_should_not_claim_every_signal_is_untrained_when_writing_the_report(self) -> None:
        assert "a signal it was not trained on" not in " ".join(_report_text().split())

    def test_should_explain_the_hue_probe_is_no_ceiling_when_writing_the_report(self) -> None:
        assert "not a ceiling" in _report_text()

    def test_should_state_the_untrained_network_count_when_writing_the_report(self) -> None:
        assert "7 untrained networks" in _report_text(null_seeds=7)

    def test_should_state_the_resample_count_when_writing_the_report(self) -> None:
        assert "250 paired bootstrap resamples" in _report_text(bootstrap_resamples=250)

    def test_should_end_with_a_reproduce_line_that_parses_back_to_the_args_when_writing_the_report(self) -> None:
        args = _args(topic_datasets=["newsgroups"], topic_models=["topic.pth"], output_path="out/axes.md")

        tokens = shlex.split(_report_lines(args, _report())[-3])

        assert (tokens[:4], tyro.cli(InterpretabilityArgs, args=tokens[4:])) == (
            ["tox", "-e", "interpretability", "--"],
            args,
        )

    def test_should_include_every_flag_when_building_the_reproduce_command(self) -> None:
        command = _report_lines(_args(max_samples=12, null_seeds=3, bootstrap_resamples=9), _report())[-3]

        assert command.endswith(
            "--max-samples 12 --null-seeds 3 --bootstrap-resamples 9 --output-path reports/interpretability.md"
        )

    def test_should_list_each_topic_dataset_when_building_the_reproduce_command(self) -> None:
        assert "--topic-datasets ag_news newsgroups" in _report_lines(_args(), _report())[-3]

    def test_should_name_the_library_versions_when_building_the_provenance_line(self) -> None:
        assert _provenance_line().startswith("Library versions: numpy ")


class TestInterpretabilityMain:
    def _run(self, tmp_path: Path, **overrides: object) -> Tuple[Mock, Path]:
        output = tmp_path / "reports" / "interpretability.md"
        use_case = Mock()
        use_case.execute.return_value = _report()
        args = _args(output_path=str(output), topic_datasets=["ag_news"], topic_models=["topic.pth"], **overrides)
        with (
            patch(f"{CLI}.GlasgowConcretenessLexicon") as lexicon,
            patch(f"{CLI}._build_use_case", return_value=use_case),
            patch(f"{CLI}._load_mapper") as load_mapper,
            patch(f"{CLI}._corpus") as corpus,
            patch("builtins.print"),
        ):
            lexicon.return_value.__len__.return_value = 4682
            main(args)
        self.load_mapper_calls: List[str] = [call.args[1] for call in load_mapper.call_args_list]
        self.corpus_datasets: List[str] = [call.args[0] for call in corpus.call_args_list]
        self.corpus_test_sizes: List[int] = [call.args[3] for call in corpus.call_args_list]
        return use_case, output

    def test_should_write_the_report_when_run(self, tmp_path: Path) -> None:
        _, output = self._run(tmp_path)

        assert output.read_text(encoding="utf-8").startswith("# What each color axis carries")

    def test_should_load_the_shipped_and_topic_projectors_when_run(self, tmp_path: Path) -> None:
        self._run(tmp_path, structured_model="shipped.pth")

        assert self.load_mapper_calls == ["shipped.pth", "topic.pth"]

    def test_should_build_imdb_and_topic_corpora_when_run(self, tmp_path: Path) -> None:
        self._run(tmp_path)

        assert self.corpus_datasets == ["imdb", "ag_news"]

    def test_should_draw_the_requested_test_size_for_every_corpus_when_run(self, tmp_path: Path) -> None:
        self._run(tmp_path, max_samples=123)

        assert self.corpus_test_sizes == [123, 123]

    def test_should_raise_before_loading_anything_when_the_topic_lists_differ(self, tmp_path: Path) -> None:
        with patch(f"{CLI}.GlasgowConcretenessLexicon") as lexicon, pytest.raises(ValueError):
            main(_args(topic_datasets=["ag_news"], topic_models=[], output_path=str(tmp_path / "r.md")))

        lexicon.assert_not_called()

    def test_should_log_the_glasgow_lexicon_size_when_starting(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("INFO", logger=CLI):
            self._run(tmp_path)

        assert vars(caplog.records[0])["glasgow_words"] == 4682
