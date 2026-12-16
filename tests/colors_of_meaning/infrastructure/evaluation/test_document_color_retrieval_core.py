from typing import Any, Dict, List, Sequence

import numpy as np
import numpy.typing as npt
import pytest

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.infrastructure.evaluation.document_color_retrieval_core import (
    DocumentColorRetrievalCore,
)
from colors_of_meaning.infrastructure.ml.wasserstein_distance_calculator import WassersteinDistanceCalculator

SPREAD_CODES = [0, 5, 17, 22, 34, 39, 51, 63]


class _CoordinateColorMapper(ColorMapper):
    def embed_to_lab(self, embedding: npt.NDArray) -> LabColor:
        return self.embed_batch_to_lab(np.asarray(embedding).reshape(1, -1))[0]

    def embed_batch_to_lab(self, embeddings: npt.NDArray) -> List[LabColor]:
        return [LabColor(l=float(row[0]), a=float(row[1]), b=float(row[2])) for row in np.asarray(embeddings)]

    def train(self, embeddings: npt.NDArray, epochs: int, learning_rate: float) -> None:
        return None

    def epoch_checkpoints(self) -> List[Any]:
        return []

    def restore_checkpoint(self, checkpoint: Any) -> None:
        return None

    def save_weights(self, path: str) -> None:
        return None

    def load_weights(self, path: str) -> None:
        return None


class _LookupEmbeddingAdapter:
    def __init__(self, vectors: Dict[str, Sequence[float]]) -> None:
        self.vectors = vectors
        self.calls: List[List[str]] = []

    def encode_batch(self, texts: List[str], batch_size: int = 32, show_progress: bool = False) -> npt.NDArray:
        self.calls.append(list(texts))
        return np.array([self.vectors[text] for text in texts], dtype=np.float64)


def _vectors() -> Dict[str, Sequence[float]]:
    return {
        "alpha": [10.0, 0.0, 0.0],
        "beta": [20.0, 5.0, -5.0],
        "gamma": [100.0 / 3.0, -40.0, 40.0],
        "delta": [70.0, 60.0, -60.0],
        "epsilon": [90.0, -100.0, 100.0],
    }


def _samples(texts: Sequence[str]) -> List[EvaluationSample]:
    return [EvaluationSample(text=text, label=index % 2, split="train") for index, text in enumerate(texts)]


def _lab_core(adapter: _LookupEmbeddingAdapter, query_chunk_size: int = 512) -> DocumentColorRetrievalCore:
    return DocumentColorRetrievalCore(adapter, _CoordinateColorMapper(), query_chunk_size=query_chunk_size)  # type: ignore[arg-type]


def _code_core(adapter: _LookupEmbeddingAdapter, codebook: ColorCodebook) -> DocumentColorRetrievalCore:
    return DocumentColorRetrievalCore(adapter, _CoordinateColorMapper(), codebook=codebook)  # type: ignore[arg-type]


def _fitted_lab_core(query_chunk_size: int = 512) -> DocumentColorRetrievalCore:
    core = _lab_core(_LookupEmbeddingAdapter(_vectors()), query_chunk_size)
    core.fit(_samples(list(_vectors())))
    return core


def _palette_vectors(codebook: ColorCodebook, codes: Sequence[int]) -> Dict[str, Sequence[float]]:
    return {f"code-{code}": codebook.get_color(code).to_tuple() for code in codes}


def _one_hot(codebook: ColorCodebook, code: int) -> ColoredDocument:
    histogram = np.zeros(codebook.num_bins, dtype=np.float64)
    histogram[code] = 1.0
    return ColoredDocument(histogram=histogram, color_sequence=[code])


def _emd_matrix(codebook: ColorCodebook, codes: Sequence[int]) -> npt.NDArray[np.float64]:
    calculator = WassersteinDistanceCalculator(codebook=codebook)
    documents = [_one_hot(codebook, code) for code in codes]
    return np.array([[calculator.compute_distance(query, reference) for reference in documents] for query in documents])


class TestDocumentColorRetrievalCoreEmbedding:
    def test_should_embed_every_reference_text_in_one_batch_when_fitted(self) -> None:
        adapter = _LookupEmbeddingAdapter(_vectors())
        core = _lab_core(adapter)

        core.fit(_samples(["alpha", "beta", "gamma"]))

        assert adapter.calls == [["alpha", "beta", "gamma"]]

    def test_should_store_three_float32_components_per_document_when_no_codebook_is_given(self) -> None:
        stored = _fitted_lab_core().stored_representation

        assert (stored.dtype, stored.shape) == (np.dtype(np.float32), (5, 3))

    def test_should_round_lab_coordinates_through_float32_when_no_codebook_is_given(self) -> None:
        coordinates = _fitted_lab_core().coordinates_of(["gamma"])

        assert coordinates[0, 0] == float(np.float32(100.0 / 3.0))

    def test_should_store_the_quantized_code_of_each_document_when_a_codebook_is_given(self) -> None:
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=4)
        core = _code_core(_LookupEmbeddingAdapter(_vectors()), codebook)
        core.fit(_samples(list(_vectors())))

        expected = codebook.quantize_batch([LabColor(*vector) for vector in _vectors().values()])
        assert np.array_equal(core.stored_representation, expected)

    def test_should_return_no_coordinates_when_there_are_no_texts(self) -> None:
        coordinates = _fitted_lab_core().coordinates_of([])

        assert coordinates.shape == (0, 3)

    def test_should_snap_an_off_palette_colour_to_its_palette_colour_when_a_codebook_is_given(self) -> None:
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=4)
        core = _code_core(_LookupEmbeddingAdapter(_vectors()), codebook)
        code = int(codebook.quantize_batch([LabColor(*_vectors()["beta"])])[0])

        coordinates = core.coordinates_of(["beta"])

        assert np.array_equal(coordinates, np.array([codebook.get_color(code).to_tuple()], dtype=np.float64))

    def test_should_use_float64_palette_colours_as_coordinates_when_a_codebook_is_given(self) -> None:
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=4)
        core = _code_core(_LookupEmbeddingAdapter(_palette_vectors(codebook, [22])), codebook)

        coordinates = core.coordinates_of(["code-22"])

        assert np.array_equal(coordinates, np.array([codebook.get_color(22).to_tuple()], dtype=np.float64))


class TestDocumentColorRetrievalCoreDistances:
    def test_should_yield_one_matrix_per_query_chunk_when_queries_exceed_the_chunk_size(self) -> None:
        core = _fitted_lab_core(query_chunk_size=2)

        shapes = [chunk.shape for chunk in core.distances_to_references(core.coordinates_of(list(_vectors())))]

        assert shapes == [(2, 5), (2, 5), (1, 5)]

    def test_should_match_an_unchunked_euclidean_reference_when_queries_are_chunked(self) -> None:
        core = _fitted_lab_core(query_chunk_size=2)
        texts = list(_vectors())
        coordinates = core.coordinates_of(texts)

        chunked = np.vstack(list(core.distances_to_references(coordinates)))

        expected = np.linalg.norm(coordinates[:, None, :] - coordinates[None, :, :], axis=2)
        assert np.array_equal(chunked, expected)

    def test_should_equal_the_earth_mover_distance_between_one_code_documents_when_a_codebook_is_given(self) -> None:
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=4)
        vectors = _palette_vectors(codebook, SPREAD_CODES)
        core = _code_core(_LookupEmbeddingAdapter(vectors), codebook)
        core.fit(_samples(list(vectors)))

        distances = np.vstack(list(core.distances_to_references(core.coordinates_of(list(vectors)))))

        assert np.max(np.abs(distances - _emd_matrix(codebook, SPREAD_CODES))) < 1e-12

    def test_should_span_every_lightness_level_when_choosing_the_earth_mover_oracle_codes(self) -> None:
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=4)

        lightness_levels = {round(codebook.get_color(code).l, 6) for code in SPREAD_CODES}

        assert len(lightness_levels) == 4

    def test_should_differ_from_the_earth_mover_distance_when_palette_colours_are_rounded_to_float32(self) -> None:
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=4)
        palette = np.array([codebook.get_color(code).to_tuple() for code in SPREAD_CODES], dtype=np.float32)
        rounded = palette.astype(np.float64)

        distances = np.linalg.norm(rounded[:, None, :] - rounded[None, :, :], axis=2)

        assert np.max(np.abs(distances - _emd_matrix(codebook, SPREAD_CODES))) > 1e-12


class TestDocumentColorRetrievalCoreState:
    def test_should_report_ninety_six_bits_per_document_when_storing_lab_colours(self) -> None:
        assert _fitted_lab_core().representation_bits_per_document() == 96.0

    def test_should_report_the_code_width_per_document_when_storing_codes(self) -> None:
        codebook = ColorCodebook.create_uniform_grid(bins_per_dimension=4)
        core = _code_core(_LookupEmbeddingAdapter(_vectors()), codebook)
        core.fit(_samples(list(_vectors())))

        assert core.representation_bits_per_document() == 6.0

    def test_should_keep_the_reference_samples_in_order_when_fitted(self) -> None:
        assert [sample.text for sample in _fitted_lab_core().reference_samples] == list(_vectors())

    def test_should_raise_when_reporting_size_before_fit(self) -> None:
        core = _lab_core(_LookupEmbeddingAdapter(_vectors()))

        with pytest.raises(RuntimeError, match="must be fitted"):
            core.representation_bits_per_document()

    def test_should_raise_when_measuring_distances_before_fit(self) -> None:
        core = _lab_core(_LookupEmbeddingAdapter(_vectors()))

        with pytest.raises(RuntimeError, match="must be fitted"):
            core.distances_to_references(np.zeros((1, 3)))

    def test_should_raise_when_fitted_without_references(self) -> None:
        core = _lab_core(_LookupEmbeddingAdapter(_vectors()))

        with pytest.raises(ValueError, match="at least one reference"):
            core.fit([])

    def test_should_raise_when_the_query_chunk_size_is_not_positive(self) -> None:
        with pytest.raises(ValueError, match="query_chunk_size must be positive"):
            _lab_core(_LookupEmbeddingAdapter(_vectors()), query_chunk_size=0)
