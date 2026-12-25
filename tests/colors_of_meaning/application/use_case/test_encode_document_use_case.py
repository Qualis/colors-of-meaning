from typing import List, Tuple
from unittest.mock import Mock, create_autospec

import numpy as np
import numpy.typing as npt
import pytest

from colors_of_meaning.application.use_case.encode_document_use_case import EncodeDocumentUseCase
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.color_mapper import ColorMapper, QuantizedColorMapper

GREY_RAMP = [LabColor(l=0.0, a=0.0, b=0.0), LabColor(l=50.0, a=0.0, b=0.0), LabColor(l=100.0, a=0.0, b=0.0)]
GREY_RAMP_CODEBOOK = ColorCodebook(colors=GREY_RAMP, num_bins=len(GREY_RAMP))
FOUR_SENTENCES = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])


def _mapper_painting(*bins: int) -> Tuple[QuantizedColorMapper, ColorMapper]:
    color_mapper = create_autospec(ColorMapper, instance=True)
    color_mapper.embed_batch_to_lab.return_value = [GREY_RAMP[bin_index] for bin_index in bins]
    return QuantizedColorMapper(color_mapper, GREY_RAMP_CODEBOOK), color_mapper


def _encode_four_sentences() -> Tuple[ColoredDocument, ColorMapper]:
    quantized_mapper, color_mapper = _mapper_painting(1, 0, 1, 1)
    return EncodeDocumentUseCase(quantized_mapper).execute(FOUR_SENTENCES, document_id="doc1"), color_mapper


def _create_batch_embeddings() -> List[npt.NDArray]:
    return [
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        np.array([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]),
    ]


class TestEncodeDocumentUseCase:
    def test_should_name_the_document_by_its_id_when_encoding(self) -> None:
        document, _ = _encode_four_sentences()

        assert document.document_id == "doc1"

    def test_should_keep_each_sentence_colour_bin_in_order_when_encoding(self) -> None:
        document, _ = _encode_four_sentences()

        assert document.color_sequence == [1, 0, 1, 1]

    def test_should_count_each_bin_over_the_whole_codebook_when_encoding(self) -> None:
        document, _ = _encode_four_sentences()

        assert document.histogram.tolist() == [0.25, 0.75, 0.0]

    def test_should_embed_every_sentence_in_one_batched_call_when_encoding(self) -> None:
        _, color_mapper = _encode_four_sentences()

        color_mapper.embed_batch_to_lab.assert_called_once_with(FOUR_SENTENCES)

    def test_should_name_the_document_when_it_has_no_sentences(self) -> None:
        quantized_mapper, _ = _mapper_painting()

        with pytest.raises(ValueError, match="document 'empty-doc' has no sentences"):
            EncodeDocumentUseCase(quantized_mapper).execute(np.empty((0, 2)), document_id="empty-doc")

    def test_should_not_call_the_mapper_when_the_document_has_no_sentences(self) -> None:
        quantized_mapper, color_mapper = _mapper_painting()

        with pytest.raises(ValueError):
            EncodeDocumentUseCase(quantized_mapper).execute(np.empty((0, 2)), document_id="empty-doc")
        color_mapper.embed_batch_to_lab.assert_not_called()

    def test_should_encode_each_document_under_its_own_id_when_encoding_a_batch(self) -> None:
        mock_quantized_mapper = Mock()
        mock_quantized_mapper.embed_batch_to_bins.side_effect = [[0, 1], [2, 2, 1]]
        mock_quantized_mapper.codebook.num_bins = 3

        use_case = EncodeDocumentUseCase(mock_quantized_mapper)
        results = use_case.execute_batch(_create_batch_embeddings(), ["doc1", "doc2"])

        assert [(document.document_id, document.color_sequence) for document in results] == [
            ("doc1", [0, 1]),
            ("doc2", [2, 2, 1]),
        ]

    def test_should_encode_one_document_per_embedding_row_in_a_single_pass(self) -> None:
        mock_quantized_mapper = Mock()
        mock_quantized_mapper.embed_batch_to_bins.return_value = [2, 0, 1]
        mock_quantized_mapper.codebook.num_bins = 3
        embeddings = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

        results = EncodeDocumentUseCase(mock_quantized_mapper).execute_per_embedding(embeddings, "train")

        assert [document.color_sequence for document in results] == [[2], [0], [1]]

    def test_should_name_each_per_embedding_document_by_its_row_index(self) -> None:
        mock_quantized_mapper = Mock()
        mock_quantized_mapper.embed_batch_to_bins.return_value = [2, 0]
        mock_quantized_mapper.codebook.num_bins = 3

        results = EncodeDocumentUseCase(mock_quantized_mapper).execute_per_embedding(
            np.array([[1.0, 2.0], [3.0, 4.0]]), "validation"
        )

        assert [document.document_id for document in results] == ["validation_0", "validation_1"]

    def test_should_embed_all_rows_with_one_batched_call_when_encoding_per_embedding(self) -> None:
        mock_quantized_mapper = Mock()
        mock_quantized_mapper.embed_batch_to_bins.return_value = [2, 0]
        mock_quantized_mapper.codebook.num_bins = 3
        embeddings = np.array([[1.0, 2.0], [3.0, 4.0]])

        EncodeDocumentUseCase(mock_quantized_mapper).execute_per_embedding(embeddings, "train")

        mock_quantized_mapper.embed_batch_to_bins.assert_called_once_with(embeddings)

    def test_should_raise_error_when_batch_sizes_mismatch(self) -> None:
        mock_quantized_mapper = Mock()
        mock_quantized_mapper.codebook.num_bins = 3

        use_case = EncodeDocumentUseCase(mock_quantized_mapper)
        embeddings_list = [np.array([[1.0, 2.0]])]
        document_ids = ["doc1", "doc2"]

        with pytest.raises(ValueError, match="Mismatch between embeddings and document IDs"):
            use_case.execute_batch(embeddings_list, document_ids)
