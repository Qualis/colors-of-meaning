import pickle
from unittest.mock import Mock, patch
import numpy as np

from colors_of_meaning.infrastructure.embedding.sentence_embedding_adapter import SentenceEmbeddingAdapter


class TestSentenceEmbeddingAdapter:
    def test_should_initialize_with_model_name(self) -> None:
        adapter = SentenceEmbeddingAdapter(model_name="test-model")

        assert adapter.model_name == "test-model"
        assert adapter._model is None

    def test_should_return_the_model_embedding_as_float32_when_encoding_text(self) -> None:
        adapter = SentenceEmbeddingAdapter()
        mock_model = Mock()
        mock_model.encode.return_value = np.array([1.0, 2.0, 3.0])
        adapter._model = mock_model

        result = adapter.encode("test text")

        assert (result.dtype, result.tolist()) == (np.float32, [1.0, 2.0, 3.0])

    def test_should_ask_the_model_for_a_numpy_embedding_when_encoding_text(self) -> None:
        adapter = SentenceEmbeddingAdapter()
        mock_model = Mock()
        mock_model.encode.return_value = np.array([1.0, 2.0, 3.0])
        adapter._model = mock_model

        adapter.encode("test text")

        mock_model.encode.assert_called_once_with("test text", convert_to_numpy=True)

    def test_should_return_the_model_embeddings_as_float32_when_encoding_a_batch(self) -> None:
        adapter = SentenceEmbeddingAdapter()
        mock_model = Mock()
        mock_model.encode.return_value = np.array([[1.0, 2.0], [3.0, 4.0]])
        adapter._model = mock_model

        result = adapter.encode_batch(["text1", "text2"], batch_size=16, show_progress=True)

        assert (result.dtype, result.tolist()) == (np.float32, [[1.0, 2.0], [3.0, 4.0]])

    def test_should_pass_batch_size_and_progress_to_the_model_when_encoding_a_batch(self) -> None:
        adapter = SentenceEmbeddingAdapter()
        mock_model = Mock()
        mock_model.encode.return_value = np.array([[1.0, 2.0], [3.0, 4.0]])
        adapter._model = mock_model

        texts = ["text1", "text2"]
        adapter.encode_batch(texts, batch_size=16, show_progress=True)

        mock_model.encode.assert_called_once_with(texts, batch_size=16, show_progress_bar=True, convert_to_numpy=True)

    def test_should_encode_each_split_sentence_in_one_batch_when_encoding_a_document(self) -> None:
        adapter = SentenceEmbeddingAdapter()
        mock_model = Mock()
        mock_model.encode.return_value = np.array([[1.0, 2.0], [3.0, 4.0]])
        adapter._model = mock_model

        document = "This is a sentence. This is another sentence!"
        result = adapter.encode_document_sentences(document, batch_size=16)

        mock_model.encode.assert_called_once_with(
            ["This is a sentence.", "This is another sentence!"],
            batch_size=16,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        assert result.tolist() == [[1.0, 2.0], [3.0, 4.0]]

    def test_should_encode_every_documents_sentences_in_one_batch_when_encoding_a_corpus(self) -> None:
        adapter = SentenceEmbeddingAdapter()
        mock_model = Mock()
        mock_model.encode.return_value = np.array([[1.0], [2.0], [3.0]])
        adapter._model = mock_model

        adapter.encode_corpus_sentences(["First one. Second one!", "", "Third without a stop"], batch_size=8)

        mock_model.encode.assert_called_once_with(
            ["First one.", "Second one!", "Third without a stop"],
            batch_size=8,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

    def test_should_return_one_float32_row_per_sentence_when_encoding_a_corpus(self) -> None:
        adapter = SentenceEmbeddingAdapter()
        mock_model = Mock()
        mock_model.encode.return_value = np.array([[1.0], [2.0], [3.0]])
        adapter._model = mock_model

        result = adapter.encode_corpus_sentences(["First one. Second one!", "Third."])

        assert (result.dtype, result.tolist()) == (np.float32, [[1.0], [2.0], [3.0]])

    def test_should_split_at_terminal_punctuation_and_keep_the_remainder_when_splitting_into_sentences(
        self,
    ) -> None:
        document = "First sentence. Second sentence! Third sentence? Remainder"

        result = SentenceEmbeddingAdapter._split_into_sentences(document)

        assert result == ["First sentence.", "Second sentence!", "Third sentence?", "Remainder"]

    def test_should_handle_document_without_punctuation(self) -> None:
        document = "This is text without punctuation"

        result = SentenceEmbeddingAdapter._split_into_sentences(document)

        assert len(result) == 1
        assert result[0] == "This is text without punctuation"

    def test_should_filter_empty_sentences(self) -> None:
        document = "Sentence one.  Sentence two."

        result = SentenceEmbeddingAdapter._split_into_sentences(document)

        assert all(s for s in result)

    def test_should_get_embedding_dimension(self) -> None:
        adapter = SentenceEmbeddingAdapter()
        mock_model = Mock()
        mock_model.get_embedding_dimension.return_value = 384
        adapter._model = mock_model

        result = adapter.embedding_dimension

        assert result == 384

    @patch("sentence_transformers.SentenceTransformer")
    def test_should_load_model_on_first_use(self, mock_sentence_transformer: Mock) -> None:
        mock_model = Mock()
        mock_sentence_transformer.return_value = mock_model
        mock_model.encode.return_value = np.array([1.0, 2.0, 3.0])

        adapter = SentenceEmbeddingAdapter(model_name="test-model")
        adapter.encode("test")

        mock_sentence_transformer.assert_called_once_with("test-model")
        assert adapter._model is not None


class TestPickling:
    def test_should_drop_the_lazily_loaded_model_when_pickled(self) -> None:
        adapter = SentenceEmbeddingAdapter(model_name="test-model")
        adapter._model = Mock()

        assert adapter.__getstate__()["_model"] is None

    def test_should_keep_the_model_name_when_pickled(self) -> None:
        adapter = SentenceEmbeddingAdapter(model_name="test-model")
        adapter._model = Mock()

        assert pickle.loads(pickle.dumps(adapter)).model_name == "test-model"  # nosec B301  # nosemgrep
