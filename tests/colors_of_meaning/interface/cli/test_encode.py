from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple
from unittest.mock import Mock, call, create_autospec, patch, mock_open
import numpy as np

from colors_of_meaning.application.use_case.encode_document_use_case import EncodeDocumentUseCase
from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import SentenceEmbeddingAdapter
from colors_of_meaning.interface.cli.encode import (
    main,
    EncodeArgs,
    _load_documents,
    _setup_color_mapper,
    _create_use_case,
    _encode_documents,
    _save_documents,
)
from colors_of_meaning.domain.model.colored_document import ColoredDocument

MODULE = "colors_of_meaning.interface.cli.encode"
FIRST_EMBEDDINGS = np.array([[1.0, 2.0]])
SECOND_EMBEDDINGS = np.array([[3.0, 4.0], [5.0, 6.0]])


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
            load_documents=stack.enter_context(patch(f"{MODULE}._load_documents", return_value=["doc1", "doc2"])),
            create_use_case=stack.enter_context(patch(f"{MODULE}._create_use_case")),
            adapter_class=stack.enter_context(patch(f"{MODULE}.SentenceEmbeddingAdapter")),
            encode_documents=stack.enter_context(patch(f"{MODULE}._encode_documents")),
            save_documents=stack.enter_context(patch(f"{MODULE}._save_documents")),
        )
        stack.enter_context(patch("builtins.print"))
        main(args)
    return patched


class TestEncodeCLI:
    def test_should_load_documents(self, tmp_path: Path) -> None:
        dataset_path = tmp_path / "test.txt"
        dataset_path.write_text("doc1\ndoc2\ndoc3\n")

        documents = _load_documents(str(dataset_path))

        assert len(documents) == 3
        assert documents[0] == "doc1"

    @patch("colors_of_meaning.interface.cli.encode.PyTorchColorMapper")
    def test_should_setup_color_mapper(self, mock_mapper_class: Mock) -> None:
        mock_config = Mock()
        mock_config.projector.embedding_dim = 384
        mock_config.projector.hidden_dim_1 = 128
        mock_config.projector.hidden_dim_2 = 64
        mock_config.training.device = "cpu"

        mock_mapper = Mock()
        mock_mapper_class.return_value = mock_mapper

        result = _setup_color_mapper(mock_config, "model.pth")

        mock_mapper.load_weights.assert_called_once_with("model.pth")
        assert result == mock_mapper

    @patch(f"{MODULE}._setup_color_mapper")
    @patch(f"{MODULE}.load_codebook")
    @patch(f"{MODULE}.QuantizedColorMapper")
    @patch(f"{MODULE}.EncodeDocumentUseCase")
    def test_should_load_the_mapper_weights_and_the_named_codebook_when_creating_use_case(
        self,
        _mock_use_case_class: Mock,
        _mock_quantized_mapper_class: Mock,
        mock_load_codebook: Mock,
        mock_setup_mapper: Mock,
    ) -> None:
        mock_config = Mock()
        mock_setup_mapper.return_value = create_autospec(ColorMapper, instance=True)

        _create_use_case(mock_config, "model.pth", "codebook")

        mock_setup_mapper.assert_called_once_with(mock_config, "model.pth")
        mock_load_codebook.assert_called_once_with("codebook")

    @patch(f"{MODULE}._setup_color_mapper")
    @patch(f"{MODULE}.load_codebook")
    @patch(f"{MODULE}.QuantizedColorMapper")
    @patch(f"{MODULE}.EncodeDocumentUseCase")
    def test_should_encode_through_the_mapper_quantized_to_the_loaded_codebook_when_creating_use_case(
        self,
        mock_use_case_class: Mock,
        mock_quantized_mapper_class: Mock,
        mock_load_codebook: Mock,
        mock_setup_mapper: Mock,
    ) -> None:
        mock_setup_mapper.return_value = create_autospec(ColorMapper, instance=True)

        _create_use_case(Mock(), "model.pth", "codebook")

        mock_quantized_mapper_class.assert_called_once_with(
            mock_setup_mapper.return_value, mock_load_codebook.return_value
        )
        mock_use_case_class.assert_called_once_with(mock_quantized_mapper_class.return_value)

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
        patched = _run_main(EncodeArgs(split="validation", model_path="model.pth", codebook_name="codebook_64"))

        patched.create_use_case.assert_called_once_with(
            patched.config_class.from_yaml.return_value, "model.pth", "codebook_64"
        )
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
