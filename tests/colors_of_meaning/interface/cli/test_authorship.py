import shlex
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Tuple
from unittest.mock import Mock

import pytest
import tyro

from colors_of_meaning.application.use_case.evaluate_use_case import EvaluateUseCase
from colors_of_meaning.domain.model.authorship_report import (
    AuthorshipCorpus,
    AuthorshipHeldOut,
    AuthorshipReport,
    AuthorshipScalingPoint,
)
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.infrastructure.dataset.dataset_registry import DocumentCorpusOptions
from colors_of_meaning.infrastructure.evaluation.tfidf_classifier import TFIDFClassifier
from colors_of_meaning.infrastructure.ml.jensen_shannon_distance_calculator import JensenShannonDistanceCalculator
from colors_of_meaning.infrastructure.ml.wasserstein_distance_calculator import WassersteinDistanceCalculator
from colors_of_meaning.infrastructure.ml.distance_calculator_factory import SINKHORN_SHORTLIST_SIZE
from colors_of_meaning.interface.cli.authorship import (
    DEFAULT_METHODS,
    AuthorshipArgs,
    _authors_works_rows,
    _build_classifier,
    _build_color_classifier,
    _build_color_mapper,
    _build_evaluate_factory,
    _build_scaling_sweep,
    _corpus_summary,
    _document_corpus_options,
    _format_bits,
    _held_out_rows,
    _provenance_line,
    _report_lines,
    _reproduce_command,
    _scaling_rows,
    _split_rows,
    _visualize_command,
    main,
)
from colors_of_meaning.interface.cli.flag_resolution import resolve_flags
from colors_of_meaning.interface.cli.visualize_documents import VisualizeDocumentsArgs
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig

MODULE = "colors_of_meaning.interface.cli.authorship"
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
DOCUMENTS_YAML = str(REPOSITORY_ROOT / "configs" / "documents.yaml")
DOCUMENTS_CONFIG = SynestheticConfig().with_overrides(
    {"distance.metric": "jensen_shannon", "dataset.paragraphs_per_work": 300}
)
OTHER_SPLITS_CONFIG = DOCUMENTS_CONFIG.with_overrides(
    {"dataset.train_split": "validation", "dataset.test_split": "train"}
)


def _resolved(args: AuthorshipArgs, config: SynestheticConfig = DOCUMENTS_CONFIG) -> AuthorshipArgs:
    return resolve_flags(args, config).args


def _corpus(test_works_per_author: Optional[List[Tuple[str, int]]] = None) -> AuthorshipCorpus:
    return AuthorshipCorpus(
        authors_works=[("austen", 6), ("darwin", 4)],
        split_counts=[("train", 100), ("validation", 20), ("test", 30)],
        test_works_per_author=[("austen", 1), ("darwin", 1)]
        if test_works_per_author is None
        else test_works_per_author,
    )


def _report(corpus: Optional[AuthorshipCorpus] = None) -> AuthorshipReport:
    return AuthorshipReport(
        corpus=_corpus() if corpus is None else corpus,
        held_out=[
            AuthorshipHeldOut("color", 78.1, 0.108, 0.106),
            AuthorshipHeldOut("tfidf", None, 0.372, 0.347),
        ],
        chance=0.0455,
        scaling=[AuthorshipScalingPoint(60, 5340, 0.092, 0.016)],
    )


class TestAuthorshipArgs:
    def test_should_default_to_the_documents_config(self) -> None:
        assert AuthorshipArgs().config == "configs/documents.yaml"

    def test_should_default_the_scaling_manifest_path(self) -> None:
        assert AuthorshipArgs().scaling_manifest == "reports/data/authorship_scaling.json"

    def test_should_run_both_colour_controls_and_hnsw_by_default_when_no_methods_are_given(self) -> None:
        assert AuthorshipArgs().methods == ["color", "document_color", "document_code", "tfidf", "hnsw"]

    def test_should_share_the_default_methods_list_when_no_methods_are_given(self) -> None:
        assert AuthorshipArgs().methods == DEFAULT_METHODS

    def test_should_rank_held_out_paragraphs_by_jensen_shannon_when_the_default_config_runs(self) -> None:
        config = SynestheticConfig.from_yaml(str(REPOSITORY_ROOT / AuthorshipArgs().config))

        assert _resolved(AuthorshipArgs(), config).distance == "jensen_shannon"


class TestFormatBits:
    def test_should_render_a_dash_when_bits_are_absent(self) -> None:
        assert _format_bits(None) == "—"

    def test_should_render_whole_bits_without_decimals(self) -> None:
        assert _format_bits(12.0) == "12"

    def test_should_render_bits_to_one_decimal_when_they_are_fractional(self) -> None:
        assert _format_bits(78.14) == "78.1"


def _config(distance: str, smoothing_epsilon: float = 1e-6) -> SynestheticConfig:
    return SynestheticConfig().with_overrides(
        {"distance.metric": distance, "distance.smoothing_epsilon": smoothing_epsilon}
    )


def _held_out_distance_calculator(mocker, config: SynestheticConfig) -> object:
    classifier_class = mocker.patch(f"{MODULE}.ColorHistogramClassifier")
    codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=2)

    _build_color_classifier(AuthorshipArgs(), config, Mock(), Mock(), codebook)

    return classifier_class.call_args.args[2]


class TestHeldOutDistance:
    def test_should_rank_by_wasserstein_when_the_distance_is_wasserstein(self, mocker) -> None:
        calculator = _held_out_distance_calculator(mocker, _config("wasserstein"))

        assert isinstance(calculator, WassersteinDistanceCalculator)

    def test_should_rank_by_jensen_shannon_when_the_distance_is_jensen_shannon(self, mocker) -> None:
        calculator = _held_out_distance_calculator(mocker, _config("jensen_shannon"))

        assert isinstance(calculator, JensenShannonDistanceCalculator)

    def test_should_smooth_jensen_shannon_with_the_config_epsilon_when_it_is_the_distance(self, mocker) -> None:
        calculator = _held_out_distance_calculator(mocker, _config("jensen_shannon", smoothing_epsilon=3e-7))

        assert calculator.smoothing_epsilon == 3e-7  # type: ignore[attr-defined]

    def test_should_rank_held_out_paragraphs_with_the_factory_over_the_loaded_codebook(self, mocker) -> None:
        mocker.patch(f"{MODULE}.ColorHistogramClassifier")
        distance_factory = mocker.patch(f"{MODULE}.create_distance_calculator")
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=2)
        config = _config("cosine")

        _build_color_classifier(AuthorshipArgs(), config, Mock(), Mock(), codebook)

        distance_factory.assert_called_once_with("cosine", codebook, config.distance)

    def test_should_run_the_scaling_sweep_under_the_runs_distance_and_distance_config(self, mocker) -> None:
        sweep = mocker.patch(f"{MODULE}.AuthorshipScalingSweep")
        config = _config("wasserstein", smoothing_epsilon=3e-7)

        _build_scaling_sweep(AuthorshipArgs(), config, Mock(), Mock())

        kwargs = sweep.call_args.kwargs
        assert (kwargs["metric"], kwargs["distance_config"]) == ("wasserstein", config.distance)


class TestCorpusSummary:
    def test_should_read_the_authors_and_works_from_the_adapter(self) -> None:
        adapter = Mock()
        adapter.works_per_author.return_value = [("austen", 6)]
        adapter.get_samples.return_value = [Mock(), Mock()]

        corpus = _corpus_summary(adapter, seed=42)

        assert corpus.authors_works == [("austen", 6)]

    def test_should_count_the_paragraphs_in_each_split(self) -> None:
        adapter = Mock()
        adapter.works_per_author.return_value = [("austen", 6)]
        adapter.get_samples.return_value = [Mock(), Mock(), Mock()]

        corpus = _corpus_summary(adapter, seed=42)

        assert corpus.split_counts == [("train", 3), ("validation", 3), ("test", 3)]

    def test_should_carry_the_held_out_works_of_each_author_when_summarising_the_corpus(self) -> None:
        adapter = Mock()
        adapter.works_per_author.return_value = [("austen", 6)]
        adapter.test_works_per_author.return_value = [("austen", 1)]
        adapter.get_samples.return_value = [Mock()]

        corpus = _corpus_summary(adapter, seed=42)

        assert corpus.test_works_per_author == [("austen", 1)]


CORPUS_FLAGS = AuthorshipArgs(
    documents_dir="docs",
    min_paragraph_chars=150,
    paragraphs_per_work=90,
    split_strategy="paragraph",
    validation_fraction=0.3,
    test_fraction=0.1,
)
CORPUS_FLAG_OPTIONS = DocumentCorpusOptions(
    documents_dir="docs",
    min_paragraph_chars=150,
    paragraphs_per_work=90,
    split_strategy="paragraph",
    validation_fraction=0.3,
    test_fraction=0.1,
)


class TestDocumentCorpusOptions:
    def test_should_carry_every_corpus_flag_into_the_document_corpus_options(self) -> None:
        run = resolve_flags(CORPUS_FLAGS, DOCUMENTS_CONFIG)

        assert _document_corpus_options(run.args, run.config) == CORPUS_FLAG_OPTIONS


class TestBuildColorMapper:
    def test_should_load_the_projector_of_the_requested_type_from_the_model_path(self, mocker) -> None:
        load_color_mapper = mocker.patch(f"{MODULE}.load_color_mapper")

        _build_color_mapper(AuthorshipArgs(model_path="model.pth", mapper_type="structured"), DOCUMENTS_CONFIG)

        load_color_mapper.assert_called_once_with("structured", DOCUMENTS_CONFIG, "model.pth")

    def test_should_exit_with_a_usage_error_when_the_mapper_type_is_unknown(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(AuthorshipArgs, args=["--mapper-type", "plain"])

        assert exited.value.code == 2


class TestBuildClassifier:
    def test_should_build_the_tfidf_classifier(self) -> None:
        classifier = _build_classifier("tfidf", AuthorshipArgs(), DOCUMENTS_CONFIG, Mock(), Mock(), Mock())

        assert isinstance(classifier, TFIDFClassifier)

    def test_should_build_the_color_classifier(self, mocker) -> None:
        color = mocker.patch(f"{MODULE}.ColorHistogramClassifier")

        result = _build_classifier("color", AuthorshipArgs(), DOCUMENTS_CONFIG, Mock(), Mock(), Mock())

        assert result is color.return_value

    def test_should_raise_for_an_unknown_method(self) -> None:
        with pytest.raises(ValueError, match="Unknown method"):
            _build_classifier("bogus", AuthorshipArgs(), DOCUMENTS_CONFIG, Mock(), Mock(), Mock())

    @pytest.mark.parametrize("method", ["document_color", "document_code"])
    def test_should_build_a_document_colour_classifier_when_the_method_is_a_control(self, mocker, method: str) -> None:
        mocker.patch(f"{MODULE}.DocumentColorRetrievalCore")
        classifier_class = mocker.patch(f"{MODULE}.DocumentColorClassifier")

        result = _build_classifier(method, AuthorshipArgs(), DOCUMENTS_CONFIG, Mock(), Mock(), Mock())

        assert result is classifier_class.return_value

    def test_should_store_lab_colours_without_a_codebook_when_the_method_is_document_color(self, mocker) -> None:
        core_class = mocker.patch(f"{MODULE}.DocumentColorRetrievalCore")
        mocker.patch(f"{MODULE}.DocumentColorClassifier")

        _build_classifier("document_color", AuthorshipArgs(), DOCUMENTS_CONFIG, Mock(), Mock(), Mock())

        assert core_class.call_args.kwargs["codebook"] is None

    def test_should_store_palette_codes_with_the_loaded_codebook_when_the_method_is_document_code(self, mocker) -> None:
        core_class = mocker.patch(f"{MODULE}.DocumentColorRetrievalCore")
        mocker.patch(f"{MODULE}.DocumentColorClassifier")
        codebook = Mock()

        _build_classifier("document_code", AuthorshipArgs(), DOCUMENTS_CONFIG, Mock(), Mock(), codebook)

        assert core_class.call_args.kwargs["codebook"] is codebook

    def test_should_vote_with_the_configured_neighbour_count_when_the_method_is_a_control(self, mocker) -> None:
        mocker.patch(f"{MODULE}.DocumentColorRetrievalCore")
        classifier_class = mocker.patch(f"{MODULE}.DocumentColorClassifier")

        _build_classifier("document_code", AuthorshipArgs(k_neighbors=7), DOCUMENTS_CONFIG, Mock(), Mock(), Mock())

        assert classifier_class.call_args.kwargs["k"] == 7

    def test_should_build_the_hnsw_classifier_with_the_configured_neighbour_count_when_the_method_is_hnsw(
        self, mocker
    ) -> None:
        hnsw_class = mocker.patch(f"{MODULE}.HNSWClassifier")
        embedding_adapter = Mock()

        _build_classifier("hnsw", AuthorshipArgs(k_neighbors=7), DOCUMENTS_CONFIG, embedding_adapter, Mock(), Mock())

        assert hnsw_class.call_args == ((embedding_adapter,), {"k": 7})


class TestBuildEvaluateFactory:
    def test_should_build_an_evaluate_use_case_for_a_method(self) -> None:
        factory = _build_evaluate_factory(AuthorshipArgs(), DOCUMENTS_CONFIG, Mock(), Mock(), Mock(), Mock())

        assert isinstance(factory("tfidf"), EvaluateUseCase)

    def test_should_evaluate_each_method_on_the_configured_splits_when_the_config_names_them(self) -> None:
        factory = _build_evaluate_factory(AuthorshipArgs(), OTHER_SPLITS_CONFIG, Mock(), Mock(), Mock(), Mock())

        evaluate = factory("tfidf")

        assert (evaluate.train_split, evaluate.test_split) == ("validation", "train")


class TestBuildScalingSweep:
    def test_should_return_the_sweep_run_callable(self, mocker) -> None:
        sweep = mocker.patch(f"{MODULE}.AuthorshipScalingSweep")

        result = _build_scaling_sweep(AuthorshipArgs(), DOCUMENTS_CONFIG, Mock(), Mock())

        assert result is sweep.return_value.run

    def test_should_default_the_sweep_to_a_single_worker(self, mocker) -> None:
        sweep = mocker.patch(f"{MODULE}.AuthorshipScalingSweep")

        _build_scaling_sweep(AuthorshipArgs(), DOCUMENTS_CONFIG, Mock(), Mock())

        assert sweep.call_args.kwargs["scaling_workers"] == 1

    def test_should_run_the_sweep_on_the_configured_splits_when_the_config_names_them(self, mocker) -> None:
        sweep = mocker.patch(f"{MODULE}.AuthorshipScalingSweep")

        _build_scaling_sweep(AuthorshipArgs(), OTHER_SPLITS_CONFIG, Mock(), Mock())

        assert (sweep.call_args.kwargs["train_split"], sweep.call_args.kwargs["test_split"]) == ("validation", "train")

    def test_should_pass_the_requested_scaling_workers_to_the_sweep(self, mocker) -> None:
        sweep = mocker.patch(f"{MODULE}.AuthorshipScalingSweep")

        _build_scaling_sweep(AuthorshipArgs(scaling_workers=4), DOCUMENTS_CONFIG, Mock(), Mock())

        assert sweep.call_args.kwargs["scaling_workers"] == 4


class TestReportRows:
    def test_should_render_a_row_per_author(self) -> None:
        assert "| austen | 6 |" in _authors_works_rows(_corpus())

    def test_should_render_a_row_per_split(self) -> None:
        assert "| validation | 20 |" in _split_rows(_corpus())

    def test_should_render_the_color_held_out_row(self) -> None:
        assert "| color | 78.1 | 0.1080 | 0.1060 |" in _held_out_rows(_report())

    def test_should_head_the_bits_column_as_bits_per_document_when_writing_held_out_rows(self) -> None:
        assert _held_out_rows(_report())[0] == "| method | bits/doc | test accuracy | macro-F1 |"

    def test_should_append_the_chance_row(self) -> None:
        assert "| chance | — | 0.0455 | — |" in _held_out_rows(_report())

    def test_should_render_the_scaling_row_with_times_chance(self) -> None:
        assert "| 60 | 5340 | 0.092 ± 0.016 | 2.02× |" in _scaling_rows(_report())


class TestProvenanceLine:
    def test_should_record_the_numpy_version(self) -> None:
        assert "numpy" in _provenance_line()

    def test_should_record_the_scikit_learn_version(self) -> None:
        assert "scikit-learn" in _provenance_line()


def _tokens(command: str) -> List[str]:
    return shlex.split(command)


EVALUATION_RUN = AuthorshipArgs(
    config=DOCUMENTS_YAML,
    model_path="model.pth",
    codebook_name="codebook_64",
    mapper_type="structured",
    documents_dir="docs",
    paragraphs_per_work=60,
    min_paragraph_chars=150,
)


class TestReproduceCommand:
    def test_should_reference_the_authorship_env(self) -> None:
        assert _tokens(_reproduce_command(_resolved(AuthorshipArgs())))[:4] == ["tox", "-e", "authorship", "--"]

    def test_should_name_the_methods_when_a_subset_runs(self) -> None:
        command = _reproduce_command(_resolved(AuthorshipArgs(methods=["color", "tfidf"])))

        assert "--k-neighbors 5 --methods color tfidf " in command

    def test_should_name_the_split_strategy_when_it_is_not_the_default(self) -> None:
        assert "--split-strategy paragraph " in _reproduce_command(
            _resolved(AuthorshipArgs(split_strategy="paragraph"))
        )

    def test_should_parse_back_to_the_run_without_its_execution_only_flags_when_reading_the_line(self) -> None:
        args = _resolved(replace(EVALUATION_RUN, scaling_workers=4, refresh_scaling=True, scaling_seeds=3))

        parsed = tyro.cli(AuthorshipArgs, args=_tokens(_reproduce_command(args))[4:])

        assert parsed == replace(args, scaling_workers=1, refresh_scaling=False)

    def test_should_end_the_report_with_the_authorship_line_when_writing_the_report(self) -> None:
        args = _resolved(EVALUATION_RUN)

        lines = _report_lines(args, _report(), 4096, "jensen_shannon", "test")

        assert lines[-3] == _reproduce_command(args)


class TestVisualizeCommand:
    def test_should_reference_the_visualize_documents_env(self) -> None:
        assert _tokens(_visualize_command(_resolved(EVALUATION_RUN)))[:4] == ["tox", "-e", "visualize_documents", "--"]

    def test_should_show_the_figures_cap_from_the_yaml_when_the_evaluation_overrides_it(self) -> None:
        assert "--paragraphs-per-work 300 " in _visualize_command(_resolved(EVALUATION_RUN))

    def test_should_parse_back_to_the_figures_run_resolved_against_the_yaml_when_reading_the_line(self) -> None:
        parsed = tyro.cli(VisualizeDocumentsArgs, args=_tokens(_visualize_command(_resolved(EVALUATION_RUN)))[4:])

        assert parsed == VisualizeDocumentsArgs(
            config=DOCUMENTS_YAML,
            model_path="model.pth",
            codebook_name="codebook_64",
            mapper_type="structured",
            documents_dir="docs",
            paragraphs_per_work=300,
        )

    def test_should_embed_the_figures_line_in_the_report_when_writing_the_report(self) -> None:
        args = _resolved(EVALUATION_RUN)

        lines = _report_lines(args, _report(), 4096, "jensen_shannon", "test")

        assert lines[lines.index("```bash") + 1] == _visualize_command(args)


class TestReportLines:
    @pytest.fixture(autouse=True)
    def _load_the_documents_config_without_reading_the_yaml(self, mocker) -> None:
        mocker.patch(f"{MODULE}.SynestheticConfig").from_yaml.return_value = DOCUMENTS_CONFIG

    def test_should_title_the_report(self) -> None:
        lines = _report_lines(_resolved(AuthorshipArgs()), _report(), 4096, "jensen_shannon", "test")

        assert lines[0].startswith("# Authorship by colour")

    def test_should_embed_the_a4_gallery_figure(self) -> None:
        lines = _report_lines(_resolved(AuthorshipArgs()), _report(), 4096, "jensen_shannon", "test")

        assert "![Per-book A4 colour signatures](figures/documents_a4_gallery.png)" in lines

    def test_should_point_to_the_lossless_codec(self) -> None:
        lines = _report_lines(_resolved(AuthorshipArgs()), _report(), 4096, "jensen_shannon", "test")

        assert any("Lossless A4 colour-barcode" in line for line in lines)

    @pytest.mark.parametrize(
        "retired_phrase",
        [
            "training, evaluating",
            "This report trains",
            "keeps every word",
            "bits/token",
            "settle into",
            "Each book's leading paragraphs",
            "shortlist",
            "re-rank",
            "approximate HNSW",
            "ties keep their cosine order",
        ],
    )
    def test_should_not_carry_retired_prose_when_the_report_is_written(self, retired_phrase: str) -> None:
        assert retired_phrase not in _report_text(AuthorshipArgs())

    @pytest.mark.parametrize(
        "phrase",
        [
            "# Authorship by colour: evaluating and testing against `documents/`",
            "distribution over a 4,096-colour palette (12 bits per sentence code).",
            "The colour row ranks every training paragraph by jensen_shannon distance between the smoothed "
            "histograms; a distance tie goes to the earlier training paragraph.",
            "It votes for the most common author among the 5 nearest",
            "The document_color control embeds each whole paragraph, maps it through the projector to one colour "
            "and stores that colour as three float32.",
            "stores that colour as its 12-bit palette code.",
            "Each control row ranks every training paragraph by Euclidean Lab distance",
            "a tie goes to the smaller summed distance, then the lower label",
            "document_code often votes with more than 5",
            "ranks the full 384-dim whole-paragraph embedding by approximate cosine similarity (HNSW)",
            "logistic regression over a 5,000-term TF-IDF vocabulary, not a vote",
            "Each whole-text row (document_color, document_code, hnsw) sees at most 256 word-pieces of its "
            "paragraph, while the colour histogram sees every sentence",
            "The sweep and its manifest use Jensen-Shannon distance:",
            "The projector was trained with author labels on whole-paragraph embeddings. Each control row gives it "
            "a whole paragraph, as in training, while the colour histogram feeds it sentences",
            "The colour rows use a supervised author-contrastive projector.",
            "Its checkpoint was selected on one-code-per-paragraph validation accuracy, a noisy selection",
            "every reference paragraph was in its training set",
            "measured for this checkpoint only, not as a general cost of 12-bit colour",
            "The test set is 2 works, one per author (30 paragraphs), so a difference of a few points",
            "the size of the representation each method compares per training paragraph, not the memory of its "
            "evaluation index: 12 bits per sentence code for colour, three float32 for document_color, one 12-bit "
            "code for document_code, none for tfidf (—), 384 float32 for hnsw.",
            "Colour evaluation keeps a dense 4,096-bin histogram per training paragraph.",
            "A seeded sample of up to 2,000 paragraphs from the train split at the `paragraphs_per_work` cap set in "
            "`configs/documents.yaml`,",
            "Points are coloured by author from a ten-colour palette, so when there are more than ten authors "
            "several share a colour.",
        ],
    )
    def test_should_state_each_row_definition_when_every_method_runs(self, phrase: str) -> None:
        assert phrase in _report_text(AuthorshipArgs())

    def test_should_not_mention_the_controls_when_only_colour_and_tfidf_run(self) -> None:
        assert "document_c" not in _report_text(AuthorshipArgs(methods=["color", "tfidf"]))

    def test_should_not_attribute_a_full_embedding_split_when_hnsw_does_not_run(self) -> None:
        assert "full-embedding" not in _report_text(AuthorshipArgs(methods=["color", "document_code"]))

    def test_should_not_attribute_a_split_to_12_bit_colour_when_no_code_based_row_runs(self) -> None:
        assert "full-embedding" not in _report_text(AuthorshipArgs(methods=["document_color", "hnsw"]))

    def test_should_not_describe_the_projector_kind_when_no_row_uses_the_projector(self) -> None:
        assert "The colour rows use" not in _report_text(AuthorshipArgs(methods=["tfidf", "hnsw"]))

    def test_should_name_the_mapper_type_when_the_projector_is_not_supervised(self) -> None:
        text = _report_text(AuthorshipArgs(mapper_type="structured"))

        assert "The colour rows use the `structured` projector." in text

    def test_should_round_the_code_bits_to_one_decimal_when_the_palette_is_not_a_power_of_two(self) -> None:
        text = _report_text(AuthorshipArgs(), palette_size=1000)

        assert "distribution over a 1,000-colour palette (10.0 bits per sentence code)." in text

    def test_should_omit_the_projector_paragraph_when_no_row_uses_the_projector(self) -> None:
        assert "The projector was trained" not in _report_text(AuthorshipArgs(methods=["tfidf", "hnsw"]))

    def test_should_omit_the_controls_caveat_when_the_colour_row_does_not_run(self) -> None:
        text = _report_text(AuthorshipArgs(methods=["document_color", "hnsw"]))

        assert "Each control row gives it a whole paragraph" not in text

    def test_should_omit_the_truncation_caveat_when_no_whole_text_row_runs(self) -> None:
        assert "256 word-pieces" not in _report_text(AuthorshipArgs(methods=["color", "tfidf"]))

    def test_should_state_the_test_paragraphs_when_authors_do_not_each_hold_out_one_work(self) -> None:
        text = _report_text(AuthorshipArgs(), _report(_corpus(test_works_per_author=[("austen", 2), ("darwin", 1)])))

        assert "The test set is 30 paragraphs from 2 authors, so a difference" in text

    def test_should_count_the_evaluated_split_when_the_config_tests_on_another_split(self) -> None:
        text = _report_text(AuthorshipArgs(), test_split="validation")

        assert "The test set is 20 paragraphs from 2 authors, so a difference" in text

    def test_should_state_the_loaded_palette_when_it_is_not_4096_colours(self) -> None:
        text = _report_text(AuthorshipArgs(), palette_size=1024)

        assert "distribution over a 1,024-colour palette (10 bits per sentence code)." in text

    def test_should_name_exact_earth_mover_ranking_when_the_distance_is_wasserstein(self) -> None:
        text = _report_text(AuthorshipArgs(distance="wasserstein"))

        assert (
            "The colour row ranks every training paragraph by exact Earth-Mover distance over the colours each "
            "paragraph uses; a distance tie goes to the earlier training paragraph."
        ) in text

    def test_should_state_that_sinkhorn_ranks_only_the_exact_earth_mover_shortlist_when_the_distance_is_sinkhorn(
        self,
    ) -> None:
        text = _report_text(AuthorshipArgs(distance="sinkhorn"))

        assert (
            "The colour row ranks by entropic (Sinkhorn) Earth-Mover distance only the training paragraphs whose "
            f"histograms are among the {SINKHORN_SHORTLIST_SIZE} nearest distinct histograms by exact Earth-Mover "
            "distance, so the ranking is approximate; a distance tie goes to the earlier training paragraph."
        ) in text

    def test_should_state_the_neighbour_count_as_search_depth_when_it_exceeds_the_sinkhorn_shortlist(self) -> None:
        text = _report_text(AuthorshipArgs(distance="sinkhorn", k_neighbors=150))

        assert "among the 150 nearest distinct histograms by exact Earth-Mover distance" in text

    def test_should_name_the_manifests_distance_when_describing_the_scaling_sweep(self) -> None:
        text = _report_text(AuthorshipArgs(distance="jensen_shannon"), scaling_distance="wasserstein")

        assert "The sweep and its manifest use exact Earth-Mover distance:" in text


def _report_text(
    args: AuthorshipArgs,
    report: Optional[AuthorshipReport] = None,
    palette_size: int = 4096,
    scaling_distance: str = "jensen_shannon",
    test_split: str = "test",
) -> str:
    resolved = _resolved(args)
    lines = _report_lines(resolved, _report() if report is None else report, palette_size, scaling_distance, test_split)
    return " ".join(lines)


def _jensen_shannon_manifest(tmp_path: Path) -> str:
    manifest_path = tmp_path / "authorship_scaling.json"
    manifest_path.write_text('{"distance": "jensen_shannon", "points": []}\n')
    return str(manifest_path)


class TestMain:
    def _adapter(self) -> Mock:
        adapter = Mock()
        adapter.works_per_author.return_value = [("austen", 6)]
        adapter.test_works_per_author.return_value = [("austen", 1)]
        adapter.get_samples.return_value = [Mock(), Mock()]
        return adapter

    def _patch_main(
        self, mocker, adapter: Mock, report: AuthorshipReport, config: SynestheticConfig = DOCUMENTS_CONFIG
    ) -> Mock:
        mocker.patch(f"{MODULE}.SynestheticConfig").from_yaml.return_value = config
        corpus = mocker.patch(f"{MODULE}.create_document_corpus", return_value=adapter)
        mocker.patch(f"{MODULE}.SentenceEmbeddingAdapter")
        mocker.patch(f"{MODULE}._build_color_mapper")
        mocker.patch(f"{MODULE}.load_codebook").return_value.num_bins = 4096
        mocker.patch(f"{MODULE}._build_evaluate_factory")
        mocker.patch(f"{MODULE}._build_scaling_sweep")
        use_case = mocker.patch(f"{MODULE}.AuthorshipReportUseCase")
        use_case.return_value.execute.return_value = report
        mocker.patch("builtins.print")
        return corpus

    def test_should_write_the_report_to_the_output_path(self, mocker, tmp_path: Path) -> None:
        self._patch_main(mocker, self._adapter(), _report())
        output_path = str(tmp_path / "documents_authorship.md")

        main(AuthorshipArgs(output_path=output_path))

        assert "Authorship by colour" in Path(output_path).read_text()

    def test_should_reuse_the_committed_manifest_when_run_with_the_distance_it_records(
        self, mocker, tmp_path: Path
    ) -> None:
        self._patch_main(mocker, self._adapter(), _report())
        output_path = tmp_path / "documents_authorship.md"

        main(AuthorshipArgs(distance="jensen_shannon", output_path=str(output_path)))

        assert "use Jensen-Shannon distance:" in output_path.read_text().splitlines()

    def test_should_refuse_a_manifest_of_another_distance_before_loading_the_corpus(
        self, mocker, tmp_path: Path
    ) -> None:
        self._patch_main(mocker, self._adapter(), _report())
        corpus = mocker.patch(f"{MODULE}.create_document_corpus")

        with pytest.raises(ValueError, match="computed with jensen_shannon, but this run uses --distance wasserstein"):
            main(
                AuthorshipArgs(
                    distance="wasserstein",
                    scaling_manifest=_jensen_shannon_manifest(tmp_path),
                    output_path=str(tmp_path / "x.md"),
                )
            )

        assert corpus.call_count == 0

    def test_should_accept_a_manifest_of_another_distance_when_the_scaling_is_refreshed(
        self, mocker, tmp_path: Path
    ) -> None:
        self._patch_main(mocker, self._adapter(), _report())
        output_path = tmp_path / "documents_authorship.md"

        main(
            AuthorshipArgs(
                distance="wasserstein",
                refresh_scaling=True,
                scaling_manifest=_jensen_shannon_manifest(tmp_path),
                output_path=str(output_path),
            )
        )

        assert "Authorship by colour" in output_path.read_text()

    def test_should_refuse_a_manifest_of_another_distance_than_the_configured_one_when_the_flag_is_omitted(
        self, mocker, tmp_path: Path
    ) -> None:
        self._patch_main(mocker, self._adapter(), _report(), _config("wasserstein"))

        with pytest.raises(ValueError, match="but this run uses --distance wasserstein"):
            main(AuthorshipArgs(scaling_manifest=_jensen_shannon_manifest(tmp_path), output_path=str(tmp_path / "x")))

    def test_should_describe_the_configured_test_split_when_the_config_tests_on_another_split(
        self, mocker, tmp_path: Path
    ) -> None:
        self._patch_main(mocker, self._adapter(), _report(), OTHER_SPLITS_CONFIG)
        output_path = tmp_path / "documents_authorship.md"

        main(AuthorshipArgs(scaling_manifest=_jensen_shannon_manifest(tmp_path), output_path=str(output_path)))

        assert "The test set is 100 paragraphs from 2 authors, so a difference" in output_path.read_text()

    def test_should_cap_each_work_at_the_configured_paragraphs_when_the_flag_is_omitted(
        self, mocker, tmp_path: Path
    ) -> None:
        corpus = self._patch_main(mocker, self._adapter(), _report())

        main(AuthorshipArgs(output_path=str(tmp_path / "x.md")))

        assert corpus.call_args.args[0].paragraphs_per_work == 300

    def test_should_build_the_reference_corpus_from_the_corpus_flags(self, mocker, tmp_path: Path) -> None:
        self._patch_main(mocker, self._adapter(), _report())
        builder = mocker.patch(f"{MODULE}.create_document_corpus", return_value=self._adapter())

        main(replace(CORPUS_FLAGS, output_path=str(tmp_path / "x.md")))

        builder.assert_called_once_with(CORPUS_FLAG_OPTIONS)

    def test_should_evaluate_against_the_corpus_the_registry_built(self, mocker, tmp_path: Path) -> None:
        adapter = self._adapter()
        self._patch_main(mocker, adapter, _report())
        evaluate_factory = mocker.patch(f"{MODULE}._build_evaluate_factory")

        main(AuthorshipArgs(output_path=str(tmp_path / "x.md")))

        assert evaluate_factory.call_args.args[2] is adapter

    def test_should_raise_when_no_authors_qualify(self, mocker, tmp_path: Path) -> None:
        adapter = Mock()
        adapter.works_per_author.return_value = []
        adapter.get_samples.return_value = []
        self._patch_main(mocker, adapter, _report())

        with pytest.raises(ValueError, match="No qualifying authors"):
            main(AuthorshipArgs(output_path=str(tmp_path / "x.md")))
