import tempfile
from pathlib import Path
from typing import List

import numpy as np
import pytest
from hypothesis import example, given
from PIL import Image

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.service.cell_geometry import cell_center, tile_grid
from colors_of_meaning.infrastructure.visualization.pillow_document_image_renderer import (
    BACKGROUND_RGB,
    PillowDocumentImageRenderer,
)
from colors_of_meaning.shared.lab_utils import lab_to_rgb, rgb_to_lab
from tests.colors_of_meaning.property_strategies import (
    Score,
    separated_in_gamut_scores_ending_off_the_page_white,
)

COARSE_SAFE_BINS = [1, 2, 3, 4, 5, 6, 7]
SCORE_DPI = 72
PAGE_WHITE = rgb_to_lab(255.0, 255.0, 255.0)
NEAR_WHITE = rgb_to_lab(254.0, 255.0, 255.0)
BLACK = rgb_to_lab(0.0, 0.0, 0.0)
RED = rgb_to_lab(255.0, 0.0, 0.0)
GREEN = rgb_to_lab(0.0, 255.0, 0.0)
BLUE = rgb_to_lab(0.0, 0.0, 255.0)


@pytest.fixture
def renderer() -> PillowDocumentImageRenderer:
    return PillowDocumentImageRenderer()


@pytest.fixture
def coarse_codebook() -> ColorCodebook:
    return ColorCodebook.create_uniform_grid(2)


@pytest.fixture
def full_codebook() -> ColorCodebook:
    return ColorCodebook.create_uniform_grid(16)


def _coarse_document(codebook: ColorCodebook, length: int) -> ColoredDocument:
    sequence = [COARSE_SAFE_BINS[index % len(COARSE_SAFE_BINS)] for index in range(length)]
    return ColoredDocument.from_color_sequence(sequence, num_bins=codebook.num_bins, document_id="doc")


def _decoded_score(palette: List[LabColor], sequence: List[int]) -> List[int]:
    renderer = PillowDocumentImageRenderer()
    codebook = ColorCodebook(colors=palette, num_bins=len(palette))
    document = ColoredDocument.from_color_sequence(sequence, num_bins=len(palette))
    with tempfile.TemporaryDirectory() as directory:
        output_path = str(Path(directory) / "score.png")
        renderer.render_document_image(document, codebook, "score", output_path, SCORE_DPI)
        return renderer.decode_document_image(output_path, codebook)


class TestRenderScore:
    def test_should_write_exact_a4_pixel_dimensions_at_300_dpi(
        self, renderer: PillowDocumentImageRenderer, coarse_codebook: ColorCodebook, tmp_path: Path
    ) -> None:
        output_path = str(tmp_path / "a4.png")
        renderer.render_document_image(_coarse_document(coarse_codebook, 5), coarse_codebook, "score", output_path, 300)

        with Image.open(output_path) as image:
            assert image.size == (2480, 3508)

    def test_should_embed_dpi_metadata(
        self, renderer: PillowDocumentImageRenderer, coarse_codebook: ColorCodebook, tmp_path: Path
    ) -> None:
        output_path = str(tmp_path / "a4.png")
        renderer.render_document_image(_coarse_document(coarse_codebook, 5), coarse_codebook, "score", output_path, 300)

        with Image.open(output_path) as image:
            assert round(image.info["dpi"][0]) == 300

    def test_should_round_trip_score_sequence_exactly_for_coarse_codebook(
        self, renderer: PillowDocumentImageRenderer, coarse_codebook: ColorCodebook, tmp_path: Path
    ) -> None:
        document = _coarse_document(coarse_codebook, 40)
        output_path = str(tmp_path / "score.png")
        renderer.render_document_image(document, coarse_codebook, "score", output_path, 72)

        recovered = renderer.decode_document_image(output_path, coarse_codebook)

        assert recovered == document.color_sequence

    def test_should_raise_when_sequence_exceeds_canvas_capacity(
        self, renderer: PillowDocumentImageRenderer, coarse_codebook: ColorCodebook, tmp_path: Path
    ) -> None:
        document = _coarse_document(coarse_codebook, 10000)
        output_path = str(tmp_path / "overflow.png")

        with pytest.raises(ValueError, match="A4 canvas fits"):
            renderer.render_document_image(document, coarse_codebook, "score", output_path, 72)

    def test_should_decode_empty_sequence_when_document_has_no_color_sequence(
        self, renderer: PillowDocumentImageRenderer, coarse_codebook: ColorCodebook, tmp_path: Path
    ) -> None:
        histogram_only = ColoredDocument(histogram=np.full(coarse_codebook.num_bins, 1.0 / coarse_codebook.num_bins))
        output_path = str(tmp_path / "blank.png")
        renderer.render_document_image(histogram_only, coarse_codebook, "score", output_path, 72)

        recovered = renderer.decode_document_image(output_path, coarse_codebook)

        assert recovered == []


class TestScoreRoundTripProperties:
    @given(separated_in_gamut_scores_ending_off_the_page_white)
    @example(score=([RED, PAGE_WHITE, BLUE], [2, 1, 0, 1, 1, 0]))
    @example(score=([PAGE_WHITE, BLACK], [0, 0, 1]))
    @example(score=([NEAR_WHITE], [0]))
    @example(score=([RED, GREEN, BLUE, BLACK], [3, 2, 1, 0]))
    def test_should_recover_the_colour_sequence_exactly_when_the_palette_is_separated_in_gamut_and_ends_off_white(
        self, score: Score
    ) -> None:
        palette, sequence = score

        assert _decoded_score(palette, sequence) == sequence

    @pytest.mark.parametrize(
        ("palette", "sequence", "decoded"),
        [([PAGE_WHITE, RED], [1, 0, 1, 0, 0], [1, 0, 1]), ([PAGE_WHITE], [0], [])],
        ids=["after-content", "shrunk-counterexample"],
    )
    def test_should_drop_trailing_page_white_cells_when_decoding_a_score_because_they_match_the_blank_page(
        self, palette: List[LabColor], sequence: List[int], decoded: List[int]
    ) -> None:
        assert _decoded_score(palette, sequence) == decoded


class TestRenderSignature:
    def test_should_place_dominant_color_in_top_band(
        self, renderer: PillowDocumentImageRenderer, full_codebook: ColorCodebook, tmp_path: Path
    ) -> None:
        document = ColoredDocument.from_color_sequence([5] * 8 + [2000], num_bins=full_codebook.num_bins)
        output_path = str(tmp_path / "signature.png")
        renderer.render_document_image(document, full_codebook, "signature", output_path, 72)

        with Image.open(output_path) as image:
            top_band_pixel = image.getpixel((image.width // 2, 3))
        assert top_band_pixel == lab_to_rgb(full_codebook.get_color(5))

    def test_should_render_deterministic_signature(
        self, renderer: PillowDocumentImageRenderer, full_codebook: ColorCodebook, tmp_path: Path
    ) -> None:
        document = ColoredDocument.from_color_sequence([5, 5, 2000, 7], num_bins=full_codebook.num_bins)
        first_path = str(tmp_path / "sig1.png")
        second_path = str(tmp_path / "sig2.png")
        renderer.render_document_image(document, full_codebook, "signature", first_path, 72)
        renderer.render_document_image(document, full_codebook, "signature", second_path, 72)

        assert Path(first_path).read_bytes() == Path(second_path).read_bytes()


class TestRenderMosaic:
    def test_should_saturate_dominant_bin_cell(
        self, renderer: PillowDocumentImageRenderer, full_codebook: ColorCodebook, tmp_path: Path
    ) -> None:
        document = ColoredDocument.from_color_sequence([5] * 8 + [2000], num_bins=full_codebook.num_bins)
        output_path = str(tmp_path / "mosaic.png")
        renderer.render_document_image(document, full_codebook, "mosaic", output_path, 72)

        with Image.open(output_path) as image:
            grid_size = 64
            center = cell_center(tile_grid(image.width, image.height, grid_size, grid_size)[5])
            dominant_cell_pixel = image.getpixel(center)
        assert dominant_cell_pixel == lab_to_rgb(full_codebook.get_color(5))

    def test_should_leave_zero_frequency_bin_cell_as_background(
        self, renderer: PillowDocumentImageRenderer, full_codebook: ColorCodebook, tmp_path: Path
    ) -> None:
        document = ColoredDocument.from_color_sequence([5] * 8 + [2000], num_bins=full_codebook.num_bins)
        output_path = str(tmp_path / "mosaic.png")
        renderer.render_document_image(document, full_codebook, "mosaic", output_path, 72)

        with Image.open(output_path) as image:
            grid_size = 64
            center = cell_center(tile_grid(image.width, image.height, grid_size, grid_size)[1])
            empty_cell_pixel = image.getpixel(center)
        assert empty_cell_pixel == BACKGROUND_RGB

    def test_should_render_deterministic_mosaic(
        self, renderer: PillowDocumentImageRenderer, full_codebook: ColorCodebook, tmp_path: Path
    ) -> None:
        document = ColoredDocument.from_color_sequence([5, 5, 2000, 7], num_bins=full_codebook.num_bins)
        first_path = str(tmp_path / "mosaic1.png")
        second_path = str(tmp_path / "mosaic2.png")
        renderer.render_document_image(document, full_codebook, "mosaic", first_path, 72)
        renderer.render_document_image(document, full_codebook, "mosaic", second_path, 72)

        assert Path(first_path).read_bytes() == Path(second_path).read_bytes()


class TestRenderDispatch:
    def test_should_raise_for_unknown_layout(
        self, renderer: PillowDocumentImageRenderer, coarse_codebook: ColorCodebook, tmp_path: Path
    ) -> None:
        document = _coarse_document(coarse_codebook, 3)

        with pytest.raises(ValueError, match="Unknown layout"):
            renderer.render_document_image(document, coarse_codebook, "bogus", str(tmp_path / "x.png"), 72)  # type: ignore
