from contextlib import ExitStack
from types import SimpleNamespace
from typing import List, Tuple
from unittest.mock import Mock, call, create_autospec, patch

import numpy as np
import numpy.typing as npt
import pytest
import tyro

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.repository.color_codebook_repository import ColorCodebookRepository
from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository
from colors_of_meaning.domain.service.classifier import Classifier
from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.domain.service.figure_renderer import FigureRenderer
from colors_of_meaning.interface.cli.flag_resolution import resolve_flags
from colors_of_meaning.interface.cli.visualize import VisualizeArgs, main
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig

VISUALIZE = "colors_of_meaning.interface.cli.visualize"
LABEL_NAMES = ["World", "Sports"]
SAMPLES_BY_SPLIT = {
    "train": [
        EvaluationSample(text="match report", label=1, split="train"),
        EvaluationSample(text="summit talks", label=0, split="train"),
    ],
    "test": [
        EvaluationSample(text="election night", label=0, split="test"),
        EvaluationSample(text="final score", label=1, split="test"),
    ],
    "validation": [
        EvaluationSample(text="trade deal", label=0, split="validation"),
        EvaluationSample(text="cup final", label=1, split="validation"),
    ],
}


def _dataset() -> Mock:
    dataset = create_autospec(DatasetRepository, instance=True)
    dataset.get_samples.side_effect = lambda split, max_samples=None, seed=None: SAMPLES_BY_SPLIT[split]
    dataset.get_label_names.return_value = LABEL_NAMES
    return dataset


def _configured(**overrides: object) -> SynestheticConfig:
    return SynestheticConfig().with_overrides(overrides)


DEFAULT_CONFIG = SynestheticConfig()
OTHER_SPLITS_CONFIG = _configured(**{"dataset.train_split": "validation", "dataset.test_split": "train"})
ENCODED_LABELS = [1, 0]


ENCODED_DOCUMENTS = [
    ColoredDocument.from_color_sequence([0, 1], num_bins=8, document_id="viz_0"),
    ColoredDocument.from_color_sequence([2], num_bins=8, document_id="viz_1"),
]


def _run_document_visualization(args: VisualizeArgs, config: SynestheticConfig = DEFAULT_CONFIG) -> SimpleNamespace:
    with ExitStack() as stack:
        patched = SimpleNamespace(
            config_class=stack.enter_context(patch(f"{VISUALIZE}.SynestheticConfig")),
            dataset_class=stack.enter_context(patch(f"{VISUALIZE}.create_dataset_repository")),
            encode_samples=stack.enter_context(patch(f"{VISUALIZE}._encode_samples")),
            create_classifier=stack.enter_context(patch(f"{VISUALIZE}._create_classifier")),
            renderer_class=stack.enter_context(patch(f"{VISUALIZE}.MatplotlibFigureRenderer")),
            use_case_class=stack.enter_context(patch(f"{VISUALIZE}.VisualizeDocumentsUseCase", autospec=True)),
        )
        patched.print = stack.enter_context(patch("builtins.print"))
        patched.config_class.from_yaml.return_value = config
        patched.dataset_class.return_value = _dataset()
        patched.encode_samples.return_value = (ENCODED_DOCUMENTS, ENCODED_LABELS)
        patched.renderer_class.return_value = create_autospec(FigureRenderer, instance=True)
        patched.create_classifier.return_value = create_autospec(Classifier, instance=True)
        patched.create_classifier.return_value.predict.return_value = [1, 1]
        main(args)
    return patched


class TestVisualizeArgs:
    def test_should_create_args_with_defaults(self) -> None:
        args = VisualizeArgs()

        assert args.visualization_type == "codebook"

    def test_should_have_default_codebook_name(self) -> None:
        args = VisualizeArgs()

        assert args.codebook_name == "codebook_4096"

    def test_should_have_default_output_dir(self) -> None:
        args = VisualizeArgs()

        assert args.output_dir == "reports/figures"

    def test_should_draw_500_figure_samples_by_default(self) -> None:
        args = VisualizeArgs()

        assert args.figure_samples == 500

    def test_should_read_the_figure_sample_cap_when_parsing_the_figure_samples_flag(self) -> None:
        assert tyro.cli(VisualizeArgs, args=["--figure-samples", "40"]).figure_samples == 40

    def test_should_exit_with_a_usage_error_when_the_retired_max_samples_flag_is_given(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(VisualizeArgs, args=["--max-samples", "40"])

        assert exited.value.code == 2


class TestVisualizeCLICodebook:
    @patch(f"{VISUALIZE}.SynestheticConfig", Mock(from_yaml=Mock(return_value=SynestheticConfig())))
    @patch(f"{VISUALIZE}.MatplotlibFigureRenderer")
    @patch(f"{VISUALIZE}.FileColorCodebookRepository")
    @patch(f"{VISUALIZE}.VisualizeCodebookUseCase", autospec=True)
    @patch("builtins.print")
    def test_should_render_the_stored_codebook_into_the_output_dir_when_type_is_codebook(
        self,
        _mock_print: Mock,
        mock_use_case_class: Mock,
        mock_repo_class: Mock,
        mock_renderer_class: Mock,
    ) -> None:
        mock_repo_class.return_value = create_autospec(ColorCodebookRepository, instance=True)
        mock_renderer_class.return_value = create_autospec(FigureRenderer, instance=True)

        main(VisualizeArgs(visualization_type="codebook", output_dir="out"))

        mock_use_case_class.assert_called_once_with(mock_repo_class.return_value, mock_renderer_class.return_value)
        mock_use_case_class.return_value.execute.assert_called_once_with("codebook_4096", "out/codebook_palette.png")

    @patch(f"{VISUALIZE}.SynestheticConfig", Mock(from_yaml=Mock(return_value=SynestheticConfig())))
    @patch("colors_of_meaning.interface.cli.visualize.MatplotlibFigureRenderer")
    @patch("colors_of_meaning.interface.cli.visualize.FileColorCodebookRepository")
    @patch("colors_of_meaning.interface.cli.visualize.VisualizeCodebookUseCase")
    @patch("builtins.print")
    def test_should_pass_codebook_name_to_use_case(
        self,
        mock_print: Mock,
        mock_use_case_class: Mock,
        mock_repo_class: Mock,
        mock_renderer_class: Mock,
    ) -> None:
        mock_use_case = Mock()
        mock_use_case_class.return_value = mock_use_case

        args = VisualizeArgs(visualization_type="codebook", codebook_name="test_codebook")
        main(args)

        mock_use_case.execute.assert_called_once_with("test_codebook", "reports/figures/codebook_palette.png")


class TestVisualizeCLIHistograms:
    def test_should_encode_the_test_split_with_the_named_model_and_codebook_when_type_is_histograms(self) -> None:
        args = VisualizeArgs(visualization_type="histograms", model_path="model.pth", codebook_name="codebook_64")

        patched = _run_document_visualization(args)

        patched.encode_samples.assert_called_once_with(
            SAMPLES_BY_SPLIT["test"], resolve_flags(args, DEFAULT_CONFIG).args, DEFAULT_CONFIG
        )

    def test_should_render_the_encoded_documents_under_their_labels_when_type_is_histograms(self) -> None:
        patched = _run_document_visualization(VisualizeArgs(visualization_type="histograms", output_dir="out"))

        patched.use_case_class.return_value.execute_histograms.assert_called_once_with(
            ENCODED_DOCUMENTS, ENCODED_LABELS, LABEL_NAMES, "out/document_histograms.png"
        )

    @patch("colors_of_meaning.interface.cli.visualize._encode_samples")
    @patch("colors_of_meaning.interface.cli.visualize.SynestheticConfig")
    @patch("colors_of_meaning.interface.cli.visualize.create_dataset_repository")
    @patch("colors_of_meaning.interface.cli.visualize.MatplotlibFigureRenderer")
    @patch("colors_of_meaning.interface.cli.visualize.VisualizeDocumentsUseCase")
    @patch("builtins.print")
    def test_should_load_dataset_samples_for_histograms(
        self,
        mock_print: Mock,
        mock_use_case_class: Mock,
        mock_renderer_class: Mock,
        mock_dataset_class: Mock,
        mock_config_class: Mock,
        mock_encode_samples: Mock,
    ) -> None:
        mock_config_class.from_yaml.return_value = SynestheticConfig()
        mock_dataset = Mock()
        mock_sample = Mock()
        mock_sample.label = 0
        mock_dataset.get_samples.return_value = [mock_sample]
        mock_dataset.get_label_names.return_value = ["Class A"]
        mock_dataset_class.return_value = mock_dataset
        mock_encode_samples.return_value = ([Mock()], [0])
        mock_use_case = Mock()
        mock_use_case_class.return_value = mock_use_case

        args = VisualizeArgs(visualization_type="histograms", figure_samples=100)
        main(args)

        mock_dataset.get_samples.assert_called_once_with(split="test", max_samples=100, seed=42)


class TestVisualizeDatasetSetup:
    @pytest.mark.parametrize("visualization_type", ["histograms", "projection", "confusion_matrix"])
    def test_should_load_the_named_dataset_through_the_registry_when_drawing_documents(
        self, visualization_type: str
    ) -> None:
        patched = _run_document_visualization(VisualizeArgs(visualization_type=visualization_type, dataset="imdb"))

        patched.dataset_class.assert_called_once_with("imdb")

    @pytest.mark.parametrize("visualization_type", ["histograms", "projection", "confusion_matrix"])
    def test_should_load_the_configured_dataset_when_the_dataset_flag_is_omitted(self, visualization_type: str) -> None:
        patched = _run_document_visualization(
            VisualizeArgs(visualization_type=visualization_type), _configured(**{"dataset.name": "newsgroups"})
        )

        patched.dataset_class.assert_called_once_with("newsgroups")

    def test_should_announce_the_dataset_by_its_display_name_when_drawing_documents(self) -> None:
        patched = _run_document_visualization(VisualizeArgs(visualization_type="projection", dataset="imdb"))

        assert patched.print.call_args_list[0] == call("Loading IMDB dataset...")


class TestVisualizeSeededDraws:
    @pytest.mark.parametrize("visualization_type", ["histograms", "projection"])
    def test_should_draw_the_figure_samples_with_the_configured_seed_when_drawing_documents(
        self, visualization_type: str
    ) -> None:
        patched = _run_document_visualization(
            VisualizeArgs(visualization_type=visualization_type, figure_samples=30), _configured(**{"training.seed": 7})
        )

        assert patched.dataset_class.return_value.get_samples.call_args_list == [
            call(split="test", max_samples=30, seed=7)
        ]

    def test_should_draw_both_splits_with_the_configured_seed_when_type_is_confusion_matrix(self) -> None:
        patched = _run_document_visualization(
            VisualizeArgs(visualization_type="confusion_matrix", figure_samples=30), _configured(**{"training.seed": 7})
        )

        assert patched.dataset_class.return_value.get_samples.call_args_list == [
            call(split="train", max_samples=30, seed=7),
            call(split="test", max_samples=30, seed=7),
        ]


class TestVisualizeConfiguredSplits:
    @pytest.mark.parametrize("visualization_type", ["histograms", "projection"])
    def test_should_encode_the_configured_test_split_when_drawing_documents(self, visualization_type: str) -> None:
        patched = _run_document_visualization(VisualizeArgs(visualization_type=visualization_type), OTHER_SPLITS_CONFIG)

        assert patched.encode_samples.call_args.args[0] == SAMPLES_BY_SPLIT["train"]

    def test_should_fit_on_the_configured_train_split_and_predict_the_configured_test_split_when_type_is_confusion_matrix(
        self,
    ) -> None:
        patched = _run_document_visualization(VisualizeArgs(visualization_type="confusion_matrix"), OTHER_SPLITS_CONFIG)

        assert patched.create_classifier.return_value.mock_calls == [
            call.fit(SAMPLES_BY_SPLIT["validation"]),
            call.predict(SAMPLES_BY_SPLIT["train"]),
        ]


class TestVisualizeCLIProjection:
    def test_should_project_the_encoded_documents_under_their_labels_when_type_is_projection(self) -> None:
        patched = _run_document_visualization(VisualizeArgs(visualization_type="projection", output_dir="out"))

        patched.use_case_class.return_value.execute_projection.assert_called_once_with(
            ENCODED_DOCUMENTS, ENCODED_LABELS, LABEL_NAMES, "out/tsne_projection.png"
        )


class TestVisualizeCLIConfusionMatrix:
    def test_should_render_the_test_labels_against_the_predictions_when_type_is_confusion_matrix(self) -> None:
        patched = _run_document_visualization(
            VisualizeArgs(visualization_type="confusion_matrix", method="hnsw", output_dir="out")
        )

        patched.use_case_class.return_value.execute_confusion_matrix.assert_called_once_with(
            [0, 1], [1, 1], LABEL_NAMES, "out/confusion_matrix_hnsw.png"
        )

    def test_should_fit_on_the_train_split_before_predicting_the_test_split_when_type_is_confusion_matrix(
        self,
    ) -> None:
        patched = _run_document_visualization(VisualizeArgs(visualization_type="confusion_matrix"))

        assert patched.create_classifier.return_value.mock_calls == [
            call.fit(SAMPLES_BY_SPLIT["train"]),
            call.predict(SAMPLES_BY_SPLIT["test"]),
        ]


class TestVisualizeCLIUnknownType:
    def test_should_raise_error_for_unknown_visualization_type(self) -> None:
        args = VisualizeArgs()
        args.visualization_type = "invalid"  # type: ignore

        with pytest.raises(ValueError, match="Unknown visualization type: invalid"):
            main(args)


class TestEncodeSamples:
    @patch("colors_of_meaning.interface.cli.visualize.EncodeDocumentUseCase")
    @patch("colors_of_meaning.interface.cli.visualize.QuantizedColorMapper")
    @patch("colors_of_meaning.interface.cli.visualize.load_codebook")
    @patch("colors_of_meaning.interface.cli.visualize.load_color_mapper")
    @patch("colors_of_meaning.interface.cli.visualize.SentenceEmbeddingAdapter")
    @patch("builtins.print")
    def test_should_encode_samples_to_colored_documents(
        self,
        mock_print: Mock,
        mock_embedding_class: Mock,
        mock_mapper_class: Mock,
        mock_load_codebook: Mock,
        mock_quantized_class: Mock,
        mock_encode_class: Mock,
    ) -> None:
        from colors_of_meaning.interface.cli.visualize import _encode_samples

        mock_config = SynestheticConfig()

        mock_embedding = Mock()
        mock_embedding.encode_document_sentences.return_value = np.zeros((2, 1), dtype=np.float32)
        mock_embedding_class.return_value = mock_embedding

        mock_mapper = Mock()
        mock_mapper_class.return_value = mock_mapper

        mock_codebook = Mock()
        mock_load_codebook.return_value = mock_codebook

        mock_encode = Mock()
        mock_doc = Mock()
        mock_encode.execute.return_value = mock_doc
        mock_encode_class.return_value = mock_encode

        mock_sample = Mock()
        mock_sample.text = "test text"

        documents, _ = _encode_samples([mock_sample], VisualizeArgs(), mock_config)

        assert len(documents) == 1

    @patch("colors_of_meaning.interface.cli.visualize.EncodeDocumentUseCase")
    @patch("colors_of_meaning.interface.cli.visualize.QuantizedColorMapper")
    @patch("colors_of_meaning.interface.cli.visualize.load_codebook")
    @patch("colors_of_meaning.interface.cli.visualize.load_color_mapper")
    @patch("colors_of_meaning.interface.cli.visualize.SentenceEmbeddingAdapter")
    @patch("builtins.print")
    def test_should_print_progress_every_100_samples(
        self,
        mock_print: Mock,
        mock_embedding_class: Mock,
        mock_mapper_class: Mock,
        mock_load_codebook: Mock,
        mock_quantized_class: Mock,
        mock_encode_class: Mock,
    ) -> None:
        from colors_of_meaning.interface.cli.visualize import _encode_samples

        mock_config = SynestheticConfig()

        mock_embedding = Mock()
        mock_embedding.encode_document_sentences.return_value = np.zeros((2, 1), dtype=np.float32)
        mock_embedding_class.return_value = mock_embedding

        mock_load_codebook.return_value = Mock()

        mock_encode = Mock()
        mock_encode.execute.return_value = Mock()
        mock_encode_class.return_value = mock_encode

        samples = [Mock(text=f"text {i}") for i in range(100)]
        _encode_samples(samples, VisualizeArgs(), mock_config)

        mock_print.assert_called_once_with("  Encoded 100/100 documents")


def _sentences_of(text: str) -> npt.NDArray:
    sentence_count = len([sentence for sentence in text.split(".") if sentence.strip()])
    return np.full((sentence_count, 1), 50.0, dtype=np.float32)


def _encode_with_real_quantisation(samples: List[EvaluationSample]) -> Tuple[List[ColoredDocument], List[int]]:
    from colors_of_meaning.interface.cli.visualize import _encode_samples

    projector = create_autospec(ColorMapper, instance=True)
    projector.embed_batch_to_lab.side_effect = lambda embeddings: [LabColor(l=50.0, a=0.0, b=0.0) for _ in embeddings]
    with ExitStack() as stack:
        embedder_class = stack.enter_context(patch(f"{VISUALIZE}.SentenceEmbeddingAdapter"))
        embedder_class.return_value.encode_document_sentences.side_effect = _sentences_of
        stack.enter_context(patch(f"{VISUALIZE}.load_color_mapper", return_value=projector))
        stack.enter_context(
            patch(f"{VISUALIZE}.load_codebook", return_value=ColorCodebook.create_uniform_grid(bins_per_dimension=2))
        )
        stack.enter_context(patch("builtins.print"))
        return _encode_samples(samples, VisualizeArgs(), SynestheticConfig())


SAMPLES_WITH_A_SENTENCELESS_DOCUMENT = [
    EvaluationSample(text="One. Two.", label=3, split="test"),
    EvaluationSample(text="   ", label=0, split="test"),
    EvaluationSample(text="Three.", label=1, split="test"),
]


class TestEncodeSamplesWithoutSentences:
    def test_should_keep_the_labels_of_only_the_documents_with_sentences_when_encoding_samples(self) -> None:
        _, labels = _encode_with_real_quantisation(SAMPLES_WITH_A_SENTENCELESS_DOCUMENT)

        assert labels == [3, 1]

    def test_should_encode_each_document_with_sentences_under_its_sample_index_when_one_has_none(self) -> None:
        documents, _ = _encode_with_real_quantisation(SAMPLES_WITH_A_SENTENCELESS_DOCUMENT)

        assert [(document.document_id, float(document.histogram.sum())) for document in documents] == [
            ("viz_0", 1.0),
            ("viz_2", 1.0),
        ]


class TestVisualizeMapperType:
    def test_should_default_to_the_unconstrained_mapper_type_when_no_mapper_type_is_given(self) -> None:
        assert VisualizeArgs().mapper_type == "unconstrained"

    def test_should_exit_with_a_usage_error_when_the_mapper_type_is_unknown(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(VisualizeArgs, args=["--mapper-type", "plain"])

        assert exited.value.code == 2

    def test_should_load_the_projector_of_the_requested_type_from_the_model_path_when_building_the_color_classifier(
        self, experiment_config: SynestheticConfig
    ) -> None:
        from colors_of_meaning.interface.cli.visualize import _create_classifier

        with ExitStack() as stack:
            load_color_mapper = stack.enter_context(
                patch(f"{VISUALIZE}.load_color_mapper", return_value=create_autospec(ColorMapper, instance=True))
            )
            for collaborator in ("load_codebook", "create_distance_calculator", "SentenceEmbeddingAdapter"):
                stack.enter_context(patch(f"{VISUALIZE}.{collaborator}"))
            _create_classifier(
                VisualizeArgs(method="color", model_path="structured.pth", mapper_type="structured"), experiment_config
            )

        load_color_mapper.assert_called_once_with("structured", experiment_config, "structured.pth")

    def test_should_load_the_projector_of_the_requested_type_from_the_model_path_when_encoding_samples(
        self, experiment_config: SynestheticConfig
    ) -> None:
        from colors_of_meaning.interface.cli.visualize import _encode_samples

        with ExitStack() as stack:
            load_color_mapper = stack.enter_context(
                patch(f"{VISUALIZE}.load_color_mapper", return_value=create_autospec(ColorMapper, instance=True))
            )
            for collaborator in ("load_codebook", "EncodeDocumentUseCase", "SentenceEmbeddingAdapter"):
                stack.enter_context(patch(f"{VISUALIZE}.{collaborator}"))
            _encode_samples([], VisualizeArgs(model_path="structured.pth", mapper_type="structured"), experiment_config)

        load_color_mapper.assert_called_once_with("structured", experiment_config, "structured.pth")


class TestCreateClassifier:
    @patch("colors_of_meaning.interface.cli.visualize.TFIDFClassifier")
    def test_should_create_tfidf_classifier(self, mock_tfidf_class: Mock) -> None:
        from colors_of_meaning.interface.cli.visualize import _create_classifier

        mock_classifier = Mock()
        mock_tfidf_class.return_value = mock_classifier

        args = VisualizeArgs(method="tfidf")
        result = _create_classifier(args, SynestheticConfig())

        assert result == mock_classifier

    @patch("colors_of_meaning.interface.cli.visualize.SentenceEmbeddingAdapter")
    @patch("colors_of_meaning.interface.cli.visualize.HNSWClassifier")
    def test_should_create_hnsw_classifier(
        self,
        mock_hnsw_class: Mock,
        mock_embedding_class: Mock,
    ) -> None:
        from colors_of_meaning.interface.cli.visualize import _create_classifier

        mock_classifier = Mock()
        mock_hnsw_class.return_value = mock_classifier

        args = VisualizeArgs(method="hnsw", k_neighbors=3)
        result = _create_classifier(args, SynestheticConfig())

        assert result == mock_classifier

    @patch("colors_of_meaning.interface.cli.visualize.EncodeDocumentUseCase")
    @patch("colors_of_meaning.interface.cli.visualize.QuantizedColorMapper")
    @patch("colors_of_meaning.interface.cli.visualize.load_codebook")
    @patch("colors_of_meaning.interface.cli.visualize.load_color_mapper")
    @patch("colors_of_meaning.interface.cli.visualize.SentenceEmbeddingAdapter")
    @patch("colors_of_meaning.interface.cli.visualize.ColorHistogramClassifier")
    @patch("colors_of_meaning.interface.cli.visualize.create_distance_calculator")
    def test_should_create_color_classifier(
        self,
        mock_distance_factory: Mock,
        mock_color_classifier_class: Mock,
        mock_embedding_class: Mock,
        mock_mapper_class: Mock,
        mock_load_codebook: Mock,
        mock_quantized_class: Mock,
        mock_encode_class: Mock,
    ) -> None:
        from colors_of_meaning.interface.cli.visualize import _create_classifier

        mock_config = SynestheticConfig()

        mock_codebook = Mock()
        mock_load_codebook.return_value = mock_codebook

        mock_classifier = Mock()
        mock_color_classifier_class.return_value = mock_classifier

        args = VisualizeArgs(method="color")
        result = _create_classifier(args, mock_config)

        assert result == mock_classifier
        mock_distance_factory.assert_called_once_with(mock_config.distance.metric, mock_codebook, mock_config.distance)

    def test_should_raise_for_unknown_method(self) -> None:
        from colors_of_meaning.interface.cli.visualize import _create_classifier

        args = VisualizeArgs()
        args.method = "invalid"  # type: ignore

        with pytest.raises(ValueError, match="Unknown method: invalid"):
            _create_classifier(args, SynestheticConfig())
