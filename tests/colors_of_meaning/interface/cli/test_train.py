from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, create_autospec, patch
import numpy as np
import pytest

from colors_of_meaning.interface.cli.train import (
    main,
    TrainArgs,
    _apply_determinism,
    _select_evaluation_embeddings,
    _create_color_mapper,
    _create_codebook_factory,
    _load_supervised_data,
    _load_texts_from_file,
    _load_training_data,
    _load_documents_data,
    _build_document_corpus,
    _resolve_paragraphs_per_work,
    _maybe_build_validation_selector,
    _build_validation_selector,
    _print_selection_score,
    _configure_supervised_mapper,
    _configure_structured_mapper,
    _uses_label_sentiment,
    _execute_training,
)
from colors_of_meaning.infrastructure.dataset.dataset_registry import DocumentCorpusOptions
from colors_of_meaning.infrastructure.ml.learned_color_codebook_factory import (
    LearnedColorCodebookFactory,
)
from colors_of_meaning.infrastructure.ml.pytorch_color_mapper import PyTorchColorMapper
from colors_of_meaning.infrastructure.ml.structured_pytorch_color_mapper import (
    StructuredPyTorchColorMapper,
)
from colors_of_meaning.infrastructure.ml.supervised_pytorch_color_mapper import (
    SupervisedPyTorchColorMapper,
)
from colors_of_meaning.domain.repository.color_codebook_repository import ColorCodebookRepository
from colors_of_meaning.domain.service.color_mapper import ColorMapper

TRAIN = "colors_of_meaning.interface.cli.train"
EMBEDDED_TEXTS = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])


def _training_config() -> Mock:
    config = Mock()
    config.training.batch_size = 16
    config.training.epochs = 10
    config.training.learning_rate = 0.001
    config.training.seed = 42
    config.codebook.bins_per_dimension = 4
    config.codebook.num_bins = 64
    return config


def _run_training_main(args: TrainArgs) -> SimpleNamespace:
    with ExitStack() as stack:
        patched = SimpleNamespace(
            config_class=stack.enter_context(patch(f"{TRAIN}.SynestheticConfig")),
            seed_everything=stack.enter_context(patch(f"{TRAIN}.seed_everything")),
            adapter_class=stack.enter_context(patch(f"{TRAIN}.SentenceEmbeddingAdapter")),
            create_mapper=stack.enter_context(patch(f"{TRAIN}._create_color_mapper")),
            repository_class=stack.enter_context(patch(f"{TRAIN}.FileColorCodebookRepository")),
            use_case_class=stack.enter_context(patch(f"{TRAIN}.TrainColorMappingUseCase", autospec=True)),
        )
        stack.enter_context(patch("builtins.print"))
        patched.config_class.from_yaml.return_value = _training_config()
        patched.repository_class.return_value = create_autospec(ColorCodebookRepository, instance=True)
        patched.adapter_class.return_value.encode_batch.return_value = EMBEDDED_TEXTS
        patched.create_mapper.return_value = create_autospec(ColorMapper, instance=True)
        patched.use_case_class.return_value.execute.return_value = -0.5
        main(args)
    return patched


def _texts_file(tmp_path: Path) -> str:
    dataset_path = tmp_path / "train.txt"
    dataset_path.write_text("text1\ntext2\n\ntext3\n")
    return str(dataset_path)


class TestDocumentsSource:
    @patch(f"{TRAIN}.create_document_corpus")
    def test_should_pass_every_corpus_flag_to_the_document_corpus_builder(self, mock_builder: Mock) -> None:
        args = TrainArgs(
            source="documents",
            documents_dir="docs",
            min_paragraph_chars=150,
            paragraphs_per_work=90,
            split_strategy="paragraph",
            validation_fraction=0.3,
            test_fraction=0.1,
        )

        _build_document_corpus(args, Mock())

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

    @patch(f"{TRAIN}.create_document_corpus")
    def test_should_take_the_configured_paragraphs_per_work_when_the_flag_is_omitted(self, mock_builder: Mock) -> None:
        config = Mock()
        config.dataset.paragraphs_per_work = 300

        _build_document_corpus(TrainArgs(source="documents"), config)

        assert mock_builder.call_args.args[0].paragraphs_per_work == 300

    @patch(f"{TRAIN}.create_document_corpus")
    def test_should_return_the_corpus_the_builder_made(self, mock_builder: Mock) -> None:
        assert _build_document_corpus(TrainArgs(source="documents"), Mock()) is mock_builder.return_value

    @patch("builtins.print")
    @patch(f"{TRAIN}.create_document_corpus")
    def test_should_return_author_labels_for_supervised_documents(self, mock_adapter: Mock, _print: Mock) -> None:
        mock_adapter.return_value.get_samples.return_value = [Mock(text="a", label=0), Mock(text="b", label=1)]

        _texts, labels, _sentiment = _load_documents_data(
            TrainArgs(source="documents", mapper_type="supervised"), Mock()
        )

        assert list(labels) == [0, 1]

    @patch("builtins.print")
    @patch(f"{TRAIN}.create_document_corpus")
    def test_should_return_no_labels_for_unconstrained_documents(self, mock_adapter: Mock, _print: Mock) -> None:
        mock_adapter.return_value.get_samples.return_value = [Mock(text="a", label=0)]

        _texts, labels, _sentiment = _load_documents_data(
            TrainArgs(source="documents", mapper_type="unconstrained"), Mock()
        )

        assert labels is None

    @patch("colors_of_meaning.interface.cli.train._load_documents_data")
    def test_should_route_to_documents_loader_when_source_is_documents(self, mock_load_documents: Mock) -> None:
        mock_load_documents.return_value = (["t"], None, None)

        result = _load_training_data(TrainArgs(source="documents"), Mock())

        assert result == (["t"], None, None)

    def test_should_override_paragraphs_per_work_when_argument_is_provided(self) -> None:
        config = Mock()
        config.dataset.paragraphs_per_work = 60

        assert _resolve_paragraphs_per_work(TrainArgs(paragraphs_per_work=300), config) == 300

    def test_should_fall_back_to_config_paragraphs_per_work_when_not_overridden(self) -> None:
        config = Mock()
        config.dataset.paragraphs_per_work = 300

        assert _resolve_paragraphs_per_work(TrainArgs(), config) == 300


class TestValidationSelection:
    def test_should_return_no_selector_when_selecting_on_structure(self) -> None:
        result = _maybe_build_validation_selector(
            TrainArgs(select_on="structure"), Mock(), Mock(), np.zeros((2, 2)), np.array([0, 1])
        )

        assert result is None

    def test_should_raise_when_validation_selection_lacks_documents_source(self) -> None:
        with pytest.raises(ValueError, match="requires --source documents"):
            _maybe_build_validation_selector(
                TrainArgs(select_on="validation", source="dataset"), Mock(), Mock(), np.zeros((2, 2)), np.array([0, 1])
            )

    def test_should_raise_when_validation_selection_lacks_labels(self) -> None:
        with pytest.raises(ValueError, match="requires --mapper-type supervised"):
            _maybe_build_validation_selector(
                TrainArgs(select_on="validation", source="documents"), Mock(), Mock(), np.zeros((2, 2)), None
            )

    @patch("colors_of_meaning.interface.cli.train._build_validation_selector")
    def test_should_build_selector_for_valid_validation_selection(self, mock_build: Mock) -> None:
        result = _maybe_build_validation_selector(
            TrainArgs(select_on="validation", source="documents"), Mock(), Mock(), np.zeros((2, 2)), np.array([0, 1])
        )

        assert result is mock_build.return_value

    @patch("colors_of_meaning.interface.cli.train.ValidationAccuracyCheckpointSelector")
    @patch("colors_of_meaning.interface.cli.train.create_distance_calculator")
    @patch("colors_of_meaning.interface.cli.train.EncodeDocumentUseCase")
    @patch("colors_of_meaning.interface.cli.train.QuantizedColorMapper")
    @patch("colors_of_meaning.interface.cli.train.ColorCodebook")
    @patch("colors_of_meaning.interface.cli.train.SentenceEmbeddingAdapter")
    @patch("colors_of_meaning.interface.cli.train._build_document_corpus")
    @patch("builtins.print")
    def test_should_construct_the_selector_from_the_validation_split(
        self,
        _print: Mock,
        mock_corpus: Mock,
        _embed: Mock,
        _codebook: Mock,
        _quantized: Mock,
        _encode: Mock,
        _distance: Mock,
        mock_selector: Mock,
    ) -> None:
        mock_corpus.return_value.get_samples.return_value = [Mock(text="a", label=0), Mock(text="b", label=1)]
        config = Mock()
        config.training.batch_size = 8
        config.codebook.bins_per_dimension = 2

        result = _build_validation_selector(
            TrainArgs(source="documents"), config, Mock(), np.zeros((4, 2)), np.array([0, 0, 1, 1])
        )

        assert result is mock_selector.return_value

    def test_should_score_checkpoints_with_the_configured_distance_over_the_configured_uniform_grid(self) -> None:
        config = Mock()
        config.training.batch_size = 8
        config.codebook.bins_per_dimension = 2
        config.distance.metric = "cosine"
        with ExitStack() as stack:
            stack.enter_context(patch("builtins.print"))
            stack.enter_context(patch(f"{TRAIN}.SentenceEmbeddingAdapter"))
            stack.enter_context(patch(f"{TRAIN}.ValidationAccuracyCheckpointSelector"))
            corpus = stack.enter_context(patch(f"{TRAIN}._build_document_corpus"))
            distance_factory = stack.enter_context(patch(f"{TRAIN}.create_distance_calculator"))
            corpus.return_value.get_samples.return_value = [Mock(text="a", label=0), Mock(text="b", label=1)]

            _build_validation_selector(
                TrainArgs(source="documents"), config, Mock(), np.zeros((4, 2)), np.array([0, 0, 1, 1])
            )

        metric, codebook, distance_config = distance_factory.call_args.args
        assert (metric, codebook.num_bins, distance_config) == ("cosine", 8, config.distance)

    def test_should_refuse_validation_selection_on_a_learned_codebook_before_loading_any_data(self) -> None:
        args = TrainArgs(select_on="validation", source="documents", mapper_type="supervised", codebook_mode="learned")
        with patch(f"{TRAIN}._load_training_data") as load_training_data:
            with pytest.raises(ValueError, match="cannot be combined with --codebook-mode learned"):
                main(args)

        assert load_training_data.call_count == 0

    @patch("builtins.print")
    def test_should_print_validation_accuracy_when_selecting_on_validation(self, mock_print: Mock) -> None:
        _print_selection_score(TrainArgs(select_on="validation"), 0.42)

        assert "Validation authorship accuracy" in mock_print.call_args.args[0]

    @patch("builtins.print")
    def test_should_print_structure_correlation_when_selecting_on_structure(self, mock_print: Mock) -> None:
        _print_selection_score(TrainArgs(select_on="structure"), -0.3)

        assert "Structure-preservation correlation" in mock_print.call_args.args[0]


class TestCreateColorMapper:
    @patch("colors_of_meaning.interface.cli.train.SynestheticConfig")
    def test_should_create_unconstrained_mapper(self, mock_config_class: Mock) -> None:
        mock_config = Mock()
        mock_config.projector.embedding_dim = 10
        mock_config.projector.hidden_dim_1 = 8
        mock_config.projector.hidden_dim_2 = 4
        mock_config.projector.dropout_rate = 0.1
        mock_config.training.device = "cpu"
        mock_config.training.seed = 42

        args = TrainArgs(mapper_type="unconstrained")

        mapper = _create_color_mapper(args, mock_config)

        assert isinstance(mapper, PyTorchColorMapper)

    @patch("colors_of_meaning.interface.cli.train.SynestheticConfig")
    def test_should_create_structured_mapper(self, mock_config_class: Mock) -> None:
        mock_config = Mock()
        mock_config.projector.embedding_dim = 10
        mock_config.projector.hidden_dim_1 = 8
        mock_config.projector.hidden_dim_2 = 4
        mock_config.projector.dropout_rate = 0.1
        mock_config.training.device = "cpu"
        mock_config.training.seed = 42
        mock_config.structured_mapper.alpha = 1.0
        mock_config.structured_mapper.beta = 1.0
        mock_config.structured_mapper.gamma = 1.0
        mock_config.structured_mapper.num_clusters = 16
        mock_config.structured_mapper.max_chroma = 128.0
        mock_config.structured_mapper.sentiment_source = "none"
        mock_config.structured_mapper.concreteness_resource = "concreteness_placeholder.tsv"

        args = TrainArgs(mapper_type="structured")

        mapper = _create_color_mapper(args, mock_config)

        assert isinstance(mapper, StructuredPyTorchColorMapper)

    @patch("colors_of_meaning.interface.cli.train.SynestheticConfig")
    def test_should_inject_concreteness_lexicon_into_structured_mapper_when_creating_mapper(
        self, mock_config_class: Mock
    ) -> None:
        mock_config = Mock()
        mock_config.projector.embedding_dim = 10
        mock_config.projector.hidden_dim_1 = 8
        mock_config.projector.hidden_dim_2 = 4
        mock_config.projector.dropout_rate = 0.1
        mock_config.training.device = "cpu"
        mock_config.training.seed = 42
        mock_config.structured_mapper.alpha = 1.0
        mock_config.structured_mapper.beta = 1.0
        mock_config.structured_mapper.gamma = 1.0
        mock_config.structured_mapper.num_clusters = 16
        mock_config.structured_mapper.max_chroma = 128.0
        mock_config.structured_mapper.sentiment_source = "none"
        mock_config.structured_mapper.concreteness_resource = "concreteness_placeholder.tsv"

        mapper = _create_color_mapper(TrainArgs(mapper_type="structured"), mock_config)

        assert mapper._concreteness_lexicon is not None

    @patch("colors_of_meaning.interface.cli.train.SynestheticConfig")
    def test_should_create_supervised_mapper(self, mock_config_class: Mock) -> None:
        mock_config = Mock()
        mock_config.projector.embedding_dim = 10
        mock_config.projector.hidden_dim_1 = 8
        mock_config.projector.hidden_dim_2 = 4
        mock_config.projector.dropout_rate = 0.1
        mock_config.training.device = "cpu"
        mock_config.training.seed = 42
        mock_config.supervised_mapper.classification_weight = 0.1
        mock_config.supervised_mapper.num_classes = 4

        args = TrainArgs(mapper_type="supervised")

        mapper = _create_color_mapper(args, mock_config)

        assert isinstance(mapper, SupervisedPyTorchColorMapper)


class TestLoadSupervisedData:
    @patch(f"{TRAIN}.create_dataset_repository")
    def test_should_load_the_configured_dataset_through_the_registry(self, mock_registry: Mock) -> None:
        mock_registry.return_value.get_samples.return_value = [Mock(text="hello", label=0)]
        config = Mock()
        config.dataset.name = "newsgroups"

        _load_supervised_data(config)

        mock_registry.assert_called_once_with("newsgroups")

    @patch(f"{TRAIN}.create_dataset_repository")
    def test_should_load_texts_and_labels_from_dataset(self, mock_create_adapter: Mock) -> None:
        mock_adapter = Mock()
        mock_sample_1 = Mock(text="hello world", label=0)
        mock_sample_2 = Mock(text="foo bar", label=1)
        mock_adapter.get_samples.return_value = [mock_sample_1, mock_sample_2]
        mock_create_adapter.return_value = mock_adapter

        mock_config = Mock()
        mock_config.dataset.name = "ag_news"
        mock_config.dataset.train_split = "train"
        mock_config.dataset.max_samples = None

        texts, labels = _load_supervised_data(mock_config)

        assert texts == ["hello world", "foo bar"]
        assert list(labels) == [0, 1]

    @patch(f"{TRAIN}.create_dataset_repository")
    def test_should_forward_configured_seed_to_get_samples(self, mock_create_adapter: Mock) -> None:
        mock_adapter = Mock()
        mock_adapter.get_samples.return_value = [Mock(text="hello", label=0)]
        mock_create_adapter.return_value = mock_adapter

        mock_config = Mock()
        mock_config.dataset.name = "ag_news"
        mock_config.dataset.train_split = "train"
        mock_config.dataset.max_samples = 5
        mock_config.training.seed = 7

        _load_supervised_data(mock_config)

        assert mock_adapter.get_samples.call_args[1]["seed"] == 7


class TestLoadTextsFromFile:
    def test_should_load_texts_from_file(self, tmp_path: Path) -> None:
        file_path = tmp_path / "texts.txt"
        file_path.write_text("hello\nworld\n\nfoo\n")

        texts = _load_texts_from_file(str(file_path))

        assert texts == ["hello", "world", "foo"]


class TestConfigureSupervisedMapper:
    def test_should_set_labels_on_supervised_mapper(self) -> None:
        mapper = SupervisedPyTorchColorMapper(input_dim=10, device="cpu", num_classes=3)
        labels = np.array([0, 1, 2])

        _configure_supervised_mapper(mapper, labels)

        assert mapper._training_labels is not None

    def test_should_skip_non_supervised_mapper(self) -> None:
        mapper = Mock()

        _configure_supervised_mapper(mapper, np.array([0, 1]))

        mapper.set_training_labels.assert_not_called()


class TestExecuteTraining:
    @patch(f"{TRAIN}.FileColorCodebookRepository")
    @patch(f"{TRAIN}.TrainColorMappingUseCase", autospec=True)
    @patch("builtins.print")
    def test_should_train_on_the_configured_schedule_into_the_named_outputs_when_training(
        self,
        _mock_print: Mock,
        mock_use_case_class: Mock,
        mock_repo_class: Mock,
    ) -> None:
        mock_repo_class.return_value = create_autospec(ColorCodebookRepository, instance=True)
        mock_use_case_class.return_value.execute.return_value = -0.5
        args = TrainArgs(output_model="model.pth", output_codebook="codebook_64", codebook_mode="learned")
        embeddings = np.array([[1.0, 2.0], [3.0, 4.0]])

        _execute_training(args, _training_config(), create_autospec(ColorMapper, instance=True), embeddings)

        mock_use_case_class.return_value.execute.assert_called_once_with(
            embeddings=embeddings,
            evaluation_embeddings=ANY,
            epochs=10,
            learning_rate=0.001,
            bins_per_dimension=4,
            model_name="model.pth",
            codebook_name="codebook_64",
            codebook_mode="learned",
            num_bins=64,
            seed=42,
        )

    @patch(f"{TRAIN}.FileColorCodebookRepository")
    @patch(f"{TRAIN}.TrainColorMappingUseCase", autospec=True)
    @patch("builtins.print")
    def test_should_select_checkpoints_on_a_seeded_capped_subset_when_the_embeddings_exceed_the_cap(
        self,
        _mock_print: Mock,
        mock_use_case_class: Mock,
        mock_repo_class: Mock,
    ) -> None:
        mock_repo_class.return_value = create_autospec(ColorCodebookRepository, instance=True)
        mock_use_case_class.return_value.execute.return_value = -0.5
        embeddings = np.arange(600, dtype=np.float64).reshape(300, 2)

        _execute_training(TrainArgs(), _training_config(), create_autospec(ColorMapper, instance=True), embeddings)

        np.testing.assert_array_equal(
            mock_use_case_class.return_value.execute.call_args.kwargs["evaluation_embeddings"],
            embeddings[np.random.default_rng(42).permutation(300)[:256]],
        )

    @patch("colors_of_meaning.interface.cli.train.FileColorCodebookRepository")
    @patch("colors_of_meaning.interface.cli.train.TrainColorMappingUseCase")
    @patch("builtins.print")
    def test_should_inject_learned_codebook_factory_into_use_case_when_training(
        self,
        mock_print: Mock,
        mock_use_case_class: Mock,
        mock_repo_class: Mock,
    ) -> None:
        mock_use_case = Mock()
        mock_use_case.execute.return_value = -0.5
        mock_use_case_class.return_value = mock_use_case

        mock_config = Mock()
        mock_config.training.epochs = 10
        mock_config.training.learning_rate = 0.001
        mock_config.training.seed = 42
        mock_config.codebook.bins_per_dimension = 4
        mock_config.codebook.num_bins = 64

        _execute_training(TrainArgs(), mock_config, Mock(), np.array([[1.0, 2.0], [3.0, 4.0]]))

        assert isinstance(mock_use_case_class.call_args.kwargs["codebook_factory"], LearnedColorCodebookFactory)

    @patch("colors_of_meaning.interface.cli.train.FileColorCodebookRepository")
    @patch("colors_of_meaning.interface.cli.train.TrainColorMappingUseCase")
    @patch("builtins.print")
    def test_should_thread_codebook_mode_into_use_case_execute_when_training(
        self,
        mock_print: Mock,
        mock_use_case_class: Mock,
        mock_repo_class: Mock,
    ) -> None:
        mock_use_case = Mock()
        mock_use_case.execute.return_value = -0.5
        mock_use_case_class.return_value = mock_use_case

        mock_config = Mock()
        mock_config.training.epochs = 10
        mock_config.training.learning_rate = 0.001
        mock_config.training.seed = 42
        mock_config.codebook.bins_per_dimension = 4
        mock_config.codebook.num_bins = 64

        _execute_training(TrainArgs(codebook_mode="learned"), mock_config, Mock(), np.array([[1.0, 2.0]]))

        assert mock_use_case.execute.call_args.kwargs["codebook_mode"] == "learned"


class TestCreateCodebookFactory:
    def test_should_default_codebook_mode_to_uniform_when_not_specified(self) -> None:
        assert TrainArgs().codebook_mode == "uniform"

    def test_should_create_learned_codebook_factory_for_mapper(self) -> None:
        factory = _create_codebook_factory(Mock())

        assert isinstance(factory, LearnedColorCodebookFactory)


class TestTrainCLI:
    def test_should_load_the_config_from_the_given_path_when_training(self, tmp_path: Path) -> None:
        patched = _run_training_main(TrainArgs(config="custom.yaml", dataset_path=_texts_file(tmp_path)))

        patched.config_class.from_yaml.assert_called_once_with("custom.yaml")

    def test_should_embed_the_non_blank_dataset_lines_once_when_training(self, tmp_path: Path) -> None:
        patched = _run_training_main(TrainArgs(dataset_path=_texts_file(tmp_path)))

        patched.adapter_class.return_value.encode_batch.assert_called_once_with(
            ["text1", "text2", "text3"], batch_size=16, show_progress=True
        )

    def test_should_train_the_created_mapper_on_the_embedded_texts_when_training(self, tmp_path: Path) -> None:
        patched = _run_training_main(TrainArgs(dataset_path=_texts_file(tmp_path)))

        assert patched.use_case_class.call_args.kwargs["color_mapper"] is patched.create_mapper.return_value
        assert patched.use_case_class.return_value.execute.call_args.kwargs["embeddings"] is EMBEDDED_TEXTS

    @patch("colors_of_meaning.interface.cli.train.SynestheticConfig")
    @patch("colors_of_meaning.interface.cli.train.SentenceEmbeddingAdapter")
    @patch("colors_of_meaning.interface.cli.train._create_color_mapper")
    @patch("colors_of_meaning.interface.cli.train._load_supervised_data")
    @patch("colors_of_meaning.interface.cli.train._execute_training")
    @patch("builtins.print")
    def test_should_execute_supervised_training_workflow(
        self,
        mock_print: Mock,
        mock_execute: Mock,
        mock_load_supervised: Mock,
        mock_create_mapper: Mock,
        mock_adapter_class: Mock,
        mock_config_class: Mock,
        tmp_path: Path,
    ) -> None:
        mock_config = Mock()
        mock_config.training.batch_size = 32
        mock_config.training.seed = 42
        mock_config.dataset.name = "ag_news"
        mock_config_class.from_yaml.return_value = mock_config

        mock_load_supervised.return_value = (["text1", "text2"], np.array([0, 1]))

        mock_adapter = Mock()
        mock_adapter.encode_batch.return_value = np.array([[1.0, 2.0], [3.0, 4.0]])
        mock_adapter_class.return_value = mock_adapter

        mock_mapper = SupervisedPyTorchColorMapper(input_dim=2, device="cpu", num_classes=2)
        mock_create_mapper.return_value = mock_mapper

        config_path = tmp_path / "config.yaml"
        config_path.write_text("dummy")

        args = TrainArgs(
            config=str(config_path),
            mapper_type="supervised",
        )

        main(args)

        mock_load_supervised.assert_called_once_with(mock_config)
        assert mock_mapper._training_labels is not None


class TestApplyDeterminism:
    def test_should_enable_deterministic_algorithms_when_flag_is_set(self) -> None:
        mock_config = Mock()
        mock_config.training.seed = 42

        with patch("torch.use_deterministic_algorithms") as mock_use_deterministic:
            _apply_determinism(TrainArgs(deterministic=True), mock_config)

        mock_use_deterministic.assert_called_once_with(True)

    def test_should_not_enable_deterministic_algorithms_by_default(self) -> None:
        mock_config = Mock()
        mock_config.training.seed = 42

        with patch("torch.use_deterministic_algorithms") as mock_use_deterministic:
            _apply_determinism(TrainArgs(), mock_config)

        mock_use_deterministic.assert_not_called()


class TestSelectEvaluationEmbeddings:
    def test_should_select_evaluation_embeddings_deterministically(self) -> None:
        embeddings = np.arange(40, dtype=np.float32).reshape(20, 2)

        first = _select_evaluation_embeddings(embeddings, seed=5)
        second = _select_evaluation_embeddings(embeddings, seed=5)

        assert np.array_equal(first, second)

    def test_should_cap_evaluation_embeddings_to_maximum(self) -> None:
        embeddings = np.arange(40, dtype=np.float32).reshape(20, 2)

        selected = _select_evaluation_embeddings(embeddings, seed=5, max_evaluation_samples=8)

        assert len(selected) == 8


class TestConfigureStructuredMapper:
    def test_should_set_training_texts_on_structured_mapper(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=2, device="cpu")

        _configure_structured_mapper(mapper, ["a", "b"], None)

        assert mapper._training_texts == ["a", "b"]

    def test_should_set_sentiment_scores_on_structured_mapper_when_dataset_has_labels(self) -> None:
        mapper = StructuredPyTorchColorMapper(input_dim=2, device="cpu")

        _configure_structured_mapper(mapper, ["a", "b"], np.array([0, 1]))

        assert mapper._sentiment_scores is not None

    def test_should_skip_structured_configuration_for_non_structured_mapper(self) -> None:
        mapper = Mock()

        _configure_structured_mapper(mapper, ["a"], None)

        mapper.set_training_texts.assert_not_called()


class TestUsesLabelSentiment:
    def test_should_use_label_sentiment_when_structured_source_is_labels(self) -> None:
        config = Mock()
        config.structured_mapper.sentiment_source = "labels"

        assert _uses_label_sentiment(TrainArgs(mapper_type="structured"), config) is True

    def test_should_not_use_label_sentiment_when_source_is_none(self) -> None:
        config = Mock()
        config.structured_mapper.sentiment_source = "none"

        assert _uses_label_sentiment(TrainArgs(mapper_type="structured"), config) is False


class TestLoadTrainingData:
    @patch("colors_of_meaning.interface.cli.train._load_supervised_data")
    @patch("builtins.print")
    def test_should_load_sentiment_scores_when_structured_source_is_labels(
        self, mock_print: Mock, mock_load: Mock
    ) -> None:
        mock_load.return_value = (["t1", "t2"], np.array([0, 1]))
        config = Mock()
        config.structured_mapper.sentiment_source = "labels"

        _, labels, sentiment = _load_training_data(TrainArgs(mapper_type="structured"), config)

        assert labels is None and sentiment is not None

    @patch("colors_of_meaning.interface.cli.train._load_supervised_data")
    @patch("builtins.print")
    def test_should_load_configured_dataset_texts_when_structured_source_is_none(
        self, mock_print: Mock, mock_load: Mock
    ) -> None:
        mock_load.return_value = (["t1", "t2"], np.array([3, 1]))
        config = Mock()
        config.structured_mapper.sentiment_source = "none"

        texts, _, _ = _load_training_data(TrainArgs(mapper_type="structured"), config)

        assert texts == ["t1", "t2"]

    @patch("colors_of_meaning.interface.cli.train._load_supervised_data")
    @patch("builtins.print")
    def test_should_not_use_dataset_labels_when_structured_source_is_none(
        self, mock_print: Mock, mock_load: Mock
    ) -> None:
        mock_load.return_value = (["t1", "t2"], np.array([3, 1]))
        config = Mock()
        config.structured_mapper.sentiment_source = "none"

        _, labels, sentiment = _load_training_data(TrainArgs(mapper_type="structured"), config)

        assert labels is None and sentiment is None

    @patch("colors_of_meaning.interface.cli.train._load_supervised_data")
    @patch("builtins.print")
    def test_should_ignore_dataset_path_when_mapper_is_structured(
        self, mock_print: Mock, mock_load: Mock, tmp_path: Path
    ) -> None:
        mock_load.return_value = (["t1"], np.array([0]))
        config = Mock()
        config.structured_mapper.sentiment_source = "none"
        args = TrainArgs(mapper_type="structured", dataset_path=str(tmp_path / "absent.txt"))

        _load_training_data(args, config)

        mock_load.assert_called_once_with(config)

    @patch("builtins.print")
    def test_should_load_file_texts_when_mapper_is_unconstrained(self, mock_print: Mock, tmp_path: Path) -> None:
        dataset_path = tmp_path / "texts.txt"
        dataset_path.write_text("a\nb\n")
        args = TrainArgs(mapper_type="unconstrained", dataset_path=str(dataset_path))

        texts, _, _ = _load_training_data(args, Mock())

        assert texts == ["a", "b"]
