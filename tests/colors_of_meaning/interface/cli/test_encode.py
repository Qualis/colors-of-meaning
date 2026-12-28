import pickle  # nosec B403
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple
from unittest.mock import Mock, call, create_autospec, patch, mock_open
import numpy as np
import numpy.typing as npt
import pytest
import tyro

from colors_of_meaning.application.use_case.encode_document_use_case import EncodeDocumentUseCase
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.service.color_mapper import ColorMapper, QuantizedColorMapper
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import SentenceEmbeddingAdapter
from colors_of_meaning.infrastructure.ml.pytorch_color_mapper import PyTorchColorMapper
from colors_of_meaning.infrastructure.ml.structured_pytorch_color_mapper import StructuredPyTorchColorMapper
from colors_of_meaning.infrastructure.persistence.file_color_codebook_repository import FileColorCodebookRepository
from colors_of_meaning.interface.cli.encode import (
    main,
    EncodeArgs,
    _create_use_case,
    _encode_documents,
    _save_documents,
)
from colors_of_meaning.domain.model.colored_document import ColoredDocument

from colors_of_meaning.shared.synesthetic_config import SynestheticConfig

MODULE = "colors_of_meaning.interface.cli.encode"
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
FIRST_EMBEDDINGS = np.array([[1.0, 2.0]])
SECOND_EMBEDDINGS = np.array([[3.0, 4.0], [5.0, 6.0]])
TINY_PROJECTOR_DIMENSIONS = {"input_dim": 6, "hidden_dim_1": 8, "hidden_dim_2": 4}
TINY_PROJECTOR_CONFIG = "projector:\n  embedding_dim: 6\n  hidden_dim_1: 8\n  hidden_dim_2: 4\n"
SAVED_PROJECTOR_SEED = 3
STUB_CODEBOOK_NAME = "stub_codebook_512"
STUB_DOCUMENT_LINES = ["first stub document", "second stub document", "third stub document"]
STUB_SENTENCE_EMBEDDINGS: Dict[str, npt.NDArray] = {
    line: (np.random.default_rng(index).standard_normal((4, 6)) * 4).astype(np.float32)
    for index, line in enumerate(STUB_DOCUMENT_LINES)
}


def _encoding_doubles() -> Tuple[Mock, Mock]:
    adapter = create_autospec(SentenceEmbeddingAdapter, instance=True)
    adapter.encode_document_sentences.side_effect = [FIRST_EMBEDDINGS, SECOND_EMBEDDINGS]
    use_case = create_autospec(EncodeDocumentUseCase, instance=True)
    use_case.execute.side_effect = [
        ColoredDocument.from_color_sequence([0], num_bins=2, document_id="first"),
        ColoredDocument.from_color_sequence([1], num_bins=2, document_id="second"),
    ]
    return adapter, use_case


def _run_main(args: EncodeArgs) -> SimpleNamespace:
    with ExitStack() as stack:
        patched = SimpleNamespace(
            config_class=stack.enter_context(patch(f"{MODULE}.SynestheticConfig")),
            load_documents=stack.enter_context(patch(f"{MODULE}.load_text_lines", return_value=["doc1", "doc2"])),
            create_use_case=stack.enter_context(patch(f"{MODULE}._create_use_case")),
            adapter_class=stack.enter_context(patch(f"{MODULE}.SentenceEmbeddingAdapter")),
            encode_documents=stack.enter_context(patch(f"{MODULE}._encode_documents")),
            save_documents=stack.enter_context(patch(f"{MODULE}._save_documents")),
        )
        stack.enter_context(patch("builtins.print"))
        main(args)
    return patched


def _saved_projector(projector: ColorMapper, directory: Path) -> str:
    model_path = str(directory / "projector.pth")
    projector.save_weights(model_path)
    return model_path


def _stub_codebook_saved_under(directory: Path) -> ColorCodebook:
    codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=8)
    FileColorCodebookRepository(str(directory / "artifacts" / "codebooks")).save(codebook, STUB_CODEBOOK_NAME)
    return codebook


def _stub_embedder() -> Mock:
    embedder = create_autospec(SentenceEmbeddingAdapter, instance=True)
    embedder.encode_document_sentences.side_effect = STUB_SENTENCE_EMBEDDINGS.__getitem__
    return embedder


def _encode_args_for_stub_inputs(directory: Path, model_path: str, mapper_type: str) -> EncodeArgs:
    config_path = directory / "tiny.yaml"
    config_path.write_text(TINY_PROJECTOR_CONFIG, encoding="utf-8")
    dataset_path = directory / "documents.txt"
    dataset_path.write_text("\n".join(STUB_DOCUMENT_LINES) + "\n", encoding="utf-8")
    return tyro.cli(
        EncodeArgs,
        args=[
            "--config",
            str(config_path),
            "--dataset-path",
            str(dataset_path),
            "--model-path",
            model_path,
            "--mapper-type",
            mapper_type,
            "--codebook-name",
            STUB_CODEBOOK_NAME,
            "--output-path",
            str(directory / "encoded.pkl"),
        ],
    )


def _documents_encoded_by_the_cli(args: EncodeArgs) -> List[ColoredDocument]:
    with patch(f"{MODULE}.SentenceEmbeddingAdapter", return_value=_stub_embedder()), patch("builtins.print"):
        main(args)
    documents: List[ColoredDocument] = pickle.loads(Path(args.output_path).read_bytes())  # nosec B301  # nosemgrep
    return documents


def _documents_encoded_directly(
    projector: ColorMapper, model_path: str, codebook: ColorCodebook
) -> List[ColoredDocument]:
    projector.load_weights(model_path)
    use_case = EncodeDocumentUseCase(QuantizedColorMapper(projector, codebook))
    return [
        use_case.execute(STUB_SENTENCE_EMBEDDINGS[line], document_id=f"test_{index}")
        for index, line in enumerate(STUB_DOCUMENT_LINES)
    ]


def _encoded_by_cli_and_directly(
    directory: Path, saved: ColorMapper, reference: ColorMapper, mapper_type: str
) -> Tuple[List[ColoredDocument], List[ColoredDocument]]:
    model_path = _saved_projector(saved, directory)
    codebook = _stub_codebook_saved_under(directory)
    encoded_by_cli = _documents_encoded_by_the_cli(_encode_args_for_stub_inputs(directory, model_path, mapper_type))
    return encoded_by_cli, _documents_encoded_directly(reference, model_path, codebook)


def _distinct_colours(documents: List[ColoredDocument]) -> int:
    return len({colour for document in documents for colour in document.color_sequence or []})


@pytest.mark.usefixtures("isolated_torch_rng")
class TestEncodeEquivalence:
    @pytest.fixture(autouse=True)
    def _run_in(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)

    def test_should_encode_as_a_directly_built_unconstrained_projector_does_when_loading_an_unconstrained_checkpoint(
        self, tmp_path: Path
    ) -> None:
        saved = PyTorchColorMapper(**TINY_PROJECTOR_DIMENSIONS, seed=SAVED_PROJECTOR_SEED)
        reference = PyTorchColorMapper(**TINY_PROJECTOR_DIMENSIONS)

        encoded_by_cli, encoded_directly = _encoded_by_cli_and_directly(tmp_path, saved, reference, "unconstrained")

        assert encoded_by_cli == encoded_directly

    def test_should_spread_the_stub_documents_over_several_colours_when_encoding_with_the_saved_projector(
        self, tmp_path: Path
    ) -> None:
        saved = PyTorchColorMapper(**TINY_PROJECTOR_DIMENSIONS, seed=SAVED_PROJECTOR_SEED)
        reference = PyTorchColorMapper(**TINY_PROJECTOR_DIMENSIONS)

        _, encoded_directly = _encoded_by_cli_and_directly(tmp_path, saved, reference, "unconstrained")

        assert _distinct_colours(encoded_directly) >= 3

    def test_should_encode_as_a_directly_built_structured_projector_does_when_loading_a_structured_checkpoint(
        self, tmp_path: Path
    ) -> None:
        saved = StructuredPyTorchColorMapper(**TINY_PROJECTOR_DIMENSIONS, seed=SAVED_PROJECTOR_SEED)
        reference = StructuredPyTorchColorMapper(**TINY_PROJECTOR_DIMENSIONS)

        encoded_by_cli, encoded_directly = _encoded_by_cli_and_directly(tmp_path, saved, reference, "structured")

        assert encoded_by_cli == encoded_directly


class TestEncodeCLI:
    @patch(f"{MODULE}.load_color_mapper")
    @patch(f"{MODULE}.load_codebook")
    def test_should_load_the_projector_of_the_requested_type_from_the_model_path_when_creating_use_case(
        self, _mock_load_codebook: Mock, mock_load_color_mapper: Mock, experiment_config: SynestheticConfig
    ) -> None:
        mock_load_color_mapper.return_value = create_autospec(ColorMapper, instance=True)

        _create_use_case(EncodeArgs(model_path="structured.pth", mapper_type="structured"), experiment_config)

        mock_load_color_mapper.assert_called_once_with("structured", experiment_config, "structured.pth")

    @patch(f"{MODULE}.load_color_mapper")
    @patch(f"{MODULE}.load_codebook")
    def test_should_load_the_named_codebook_when_creating_use_case(
        self, mock_load_codebook: Mock, mock_load_color_mapper: Mock, experiment_config: SynestheticConfig
    ) -> None:
        mock_load_color_mapper.return_value = create_autospec(ColorMapper, instance=True)

        _create_use_case(EncodeArgs(codebook_name="codebook_64"), experiment_config)

        mock_load_codebook.assert_called_once_with("codebook_64")

    @patch(f"{MODULE}.load_color_mapper")
    @patch(f"{MODULE}.load_codebook")
    @patch(f"{MODULE}.QuantizedColorMapper")
    @patch(f"{MODULE}.EncodeDocumentUseCase")
    def test_should_encode_through_the_mapper_quantized_to_the_loaded_codebook_when_creating_use_case(
        self,
        mock_use_case_class: Mock,
        mock_quantized_mapper_class: Mock,
        mock_load_codebook: Mock,
        mock_load_color_mapper: Mock,
        experiment_config: SynestheticConfig,
    ) -> None:
        mock_load_color_mapper.return_value = create_autospec(ColorMapper, instance=True)

        _create_use_case(EncodeArgs(), experiment_config)

        mock_quantized_mapper_class.assert_called_once_with(
            mock_load_color_mapper.return_value, mock_load_codebook.return_value
        )
        mock_use_case_class.assert_called_once_with(mock_quantized_mapper_class.return_value)

    def test_should_default_to_the_unconstrained_mapper_type_when_no_mapper_type_is_given(self) -> None:
        assert EncodeArgs().mapper_type == "unconstrained"

    def test_should_exit_with_a_usage_error_when_the_mapper_type_is_unknown(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(EncodeArgs, args=["--mapper-type", "plain"])

        assert exited.value.code == 2

    def test_should_default_to_a_committed_sample_file_when_no_dataset_path_is_given(self) -> None:
        assert (REPOSITORY_ROOT / EncodeArgs().dataset_path).is_file()

    def test_should_return_one_colored_document_per_text_when_encoding(self) -> None:
        adapter, use_case = _encoding_doubles()

        result = _encode_documents(["doc1", "doc2"], adapter, use_case, "test")

        assert [document.document_id for document in result] == ["first", "second"]

    def test_should_embed_the_sentences_of_each_text_when_encoding(self) -> None:
        adapter, use_case = _encoding_doubles()

        _encode_documents(["doc1", "doc2"], adapter, use_case, "test")

        assert adapter.encode_document_sentences.call_args_list == [call("doc1"), call("doc2")]

    def test_should_name_each_document_by_split_and_position_when_encoding(self) -> None:
        adapter, use_case = _encoding_doubles()

        _encode_documents(["doc1", "doc2"], adapter, use_case, "train")

        assert use_case.execute.call_args_list == [
            call(FIRST_EMBEDDINGS, document_id="train_0"),
            call(SECOND_EMBEDDINGS, document_id="train_1"),
        ]

    def test_should_print_progress_every_100_documents(self) -> None:
        mock_adapter = Mock()
        mock_adapter.encode_document_sentences.return_value = np.array([[1.0, 2.0]])

        mock_use_case = Mock()
        mock_doc = ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64))
        mock_use_case.execute.return_value = mock_doc

        documents = ["doc" + str(i) for i in range(100)]

        result = _encode_documents(documents, mock_adapter, mock_use_case, "test")

        assert len(result) == 100

    @patch("builtins.open", new_callable=mock_open)
    @patch(f"{MODULE}.pickle")
    def test_should_pickle_the_documents_into_the_output_file_when_saving(
        self, mock_pickle: Mock, mock_file: Mock, tmp_path: Path
    ) -> None:
        docs = [ColoredDocument(histogram=np.array([0.5, 0.5], dtype=np.float64))]
        output_path = tmp_path / "output.pkl"

        _save_documents(docs, str(output_path))

        mock_file.assert_called_once_with(str(output_path), "wb")
        mock_pickle.dump.assert_called_once_with(docs, mock_file.return_value)

    def test_should_encode_the_loaded_documents_with_the_created_use_case_when_running(self) -> None:
        args = EncodeArgs(split="validation", model_path="model.pth", codebook_name="codebook_64")

        patched = _run_main(args)

        patched.create_use_case.assert_called_once_with(args, patched.config_class.from_yaml.return_value)
        patched.encode_documents.assert_called_once_with(
            patched.load_documents.return_value,
            patched.adapter_class.return_value,
            patched.create_use_case.return_value,
            "validation",
        )

    def test_should_load_the_documents_from_the_dataset_path_when_running(self) -> None:
        patched = _run_main(EncodeArgs(dataset_path="data.txt"))

        patched.load_documents.assert_called_once_with("data.txt")

    def test_should_save_what_it_encoded_to_the_output_path_when_running(self) -> None:
        patched = _run_main(EncodeArgs(output_path="out.pkl"))

        patched.save_documents.assert_called_once_with(patched.encode_documents.return_value, "out.pkl")
