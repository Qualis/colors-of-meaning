import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, List, Tuple
from unittest.mock import Mock, patch, MagicMock

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pytest
from matplotlib.image import imread

from PIL import Image

from colors_of_meaning.domain.model.lab_color import LabColor
from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.model.narrative_arc import (
    ArcPoint,
    NarrativeArc,
    NarrativeBeat,
)
from colors_of_meaning.domain.model.rate_distortion_point import (
    RateDistortionFrontier,
    RateDistortionPoint,
)
from colors_of_meaning.domain.service.figure_renderer import FigureRenderer
from colors_of_meaning.domain.model.objective_comparison import (
    ObjectiveArmResult,
    ObjectiveComparison,
)
from colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer import (
    FIGURE_DPI,
    _load_tile_image,
    NARRATIVE_ARC_FIGURE_SIZE,
    RATE_DISTORTION_FIGURE_SIZE,
    MatplotlibFigureRenderer,
)
from colors_of_meaning.shared.lab_utils import rgb_to_lab

MODULE = "colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer"
GREY_RGB = (128, 128, 128)
OPAQUE_GREY_RGBA = [128, 128, 128, 255]
TRANSPARENT_RGBA = [0, 0, 0, 0]
PURE_RED = rgb_to_lab(255.0, 0.0, 0.0)
NON_SQUARE_PALETTE_SIZE = 10
PALETTE_GRID_SIZE = 4
PADDING_CELLS = [(2, 2), (2, 3), (3, 0), (3, 1), (3, 2), (3, 3)]
WHITE_PIXEL = (1.0, 1.0, 1.0)
SPLIT_HISTOGRAM = np.array([0.5, 0.3, 0.2])
MIRRORED_HISTOGRAM = np.array([0.2, 0.3, 0.5])
TSNE_CRASH_PROBE = """
import sys

import numpy as np

from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer import MatplotlibFigureRenderer

spread = float(sys.argv[2])
documents = [ColoredDocument(histogram=np.array([spread * index, 1.0 - spread * index])) for index in range(3)]
try:
    MatplotlibFigureRenderer().render_tsne_projection(documents, [0, 1, 0], ["A", "B"], sys.argv[1])
except ValueError as error:
    print(type(error).__name__)
"""
WITHOUT_CORE_DUMPS = 'ulimit -c 0; "$0" -c "$1" "$2" "$3"; exit $?'


@contextmanager
def _closing_every_figure() -> Iterator[None]:
    try:
        yield
    finally:
        plt.close("all")


@contextmanager
def _drawn_axes() -> Iterator[List[Any]]:
    drawn: List[Any] = []
    real_subplots = plt.subplots

    def subplots_keeping_axes(*args: Any, **kwargs: Any) -> Tuple[Any, Any]:
        figure, axes = real_subplots(*args, **kwargs)
        drawn.append(axes)
        return figure, axes

    with _closing_every_figure(), patch(f"{MODULE}.plt.subplots", side_effect=subplots_keeping_axes):
        yield drawn


def _histogram_documents(rows: List[List[float]]) -> List[ColoredDocument]:
    return [ColoredDocument(histogram=np.array(row, dtype=np.float64)) for row in rows]


def _documents_spread_apart(spread: float, count: int = 3) -> List[ColoredDocument]:
    return _histogram_documents([[spread * index, 1.0 - spread * index] for index in range(count)])


def _one_hot_documents(count: int) -> List[ColoredDocument]:
    return [ColoredDocument(histogram=row) for row in np.eye(count)]


def _red_cell_bounds(image: npt.NDArray[np.float32]) -> Tuple[int, int, float]:
    red = (image[..., 0] == 1.0) & (image[..., 1] == 0.0) & (image[..., 2] == 0.0)
    rows, columns = np.nonzero(red)
    return int(rows.min()), int(columns.min()), (int(columns.max()) - int(columns.min()) + 1) / PALETTE_GRID_SIZE


def _padding_cell_pixels(image: npt.NDArray[np.float32]) -> List[Tuple[float, ...]]:
    top, left, cell = _red_cell_bounds(image)
    centres = [(int(top + (row + 0.5) * cell), int(left + (column + 0.5) * cell)) for row, column in PADDING_CELLS]
    return [tuple(float(channel) for channel in image[row, column, :3]) for row, column in centres]


def _colormap_named(name: str) -> str:
    return f"colormap {name}"


def _environment_without_warning_filters() -> dict:
    return {name: value for name, value in os.environ.items() if name != "PYTHONWARNINGS"}


def _run_tsne_crash_probe(output_path: str, spread: float) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-c", WITHOUT_CORE_DUMPS, sys.executable, TSNE_CRASH_PROBE, output_path, repr(spread)],
        env=_environment_without_warning_filters(),
        check=False,
        capture_output=True,
        text=True,
    )


class TestMatplotlibFigureRendererInterface:
    def test_should_implement_figure_renderer_interface(self) -> None:
        renderer = MatplotlibFigureRenderer()

        assert isinstance(renderer, FigureRenderer)


class TestRenderCodebookPalette:
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.lab_to_rgb")
    def test_should_show_opaque_colour_cells_and_transparent_padding_when_the_palette_is_not_square(
        self,
        mock_lab_to_rgb: Mock,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_lab_to_rgb.return_value = GREY_RGB
        mock_fig = Mock()
        mock_ax = Mock()
        mock_plt.subplots.return_value = (mock_fig, mock_ax)

        colors = [LabColor(l=50.0, a=0.0, b=0.0) for _ in range(3)]
        codebook = ColorCodebook(colors=colors, num_bins=3)

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "palette.png")
        renderer.render_codebook_palette(codebook, output_path)

        assert mock_ax.imshow.call_args.args[0].tolist() == [
            [OPAQUE_GREY_RGBA, OPAQUE_GREY_RGBA],
            [OPAQUE_GREY_RGBA, TRANSPARENT_RGBA],
        ]

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.lab_to_rgb")
    def test_should_set_title_with_codebook_size(
        self,
        mock_lab_to_rgb: Mock,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_lab_to_rgb.return_value = (128, 128, 128)
        mock_fig = Mock()
        mock_ax = Mock()
        mock_plt.subplots.return_value = (mock_fig, mock_ax)

        colors = [LabColor(l=50.0, a=0.0, b=0.0) for _ in range(4)]
        codebook = ColorCodebook(colors=colors, num_bins=4)

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "palette.png")
        renderer.render_codebook_palette(codebook, output_path)

        mock_ax.set_title.assert_called_once_with("Color Codebook (4 colors)")

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.lab_to_rgb")
    def test_should_hide_axes_for_codebook_palette(
        self,
        mock_lab_to_rgb: Mock,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_lab_to_rgb.return_value = (128, 128, 128)
        mock_fig = Mock()
        mock_ax = Mock()
        mock_plt.subplots.return_value = (mock_fig, mock_ax)

        colors = [LabColor(l=50.0, a=0.0, b=0.0) for _ in range(4)]
        codebook = ColorCodebook(colors=colors, num_bins=4)

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "palette.png")
        renderer.render_codebook_palette(codebook, output_path)

        mock_ax.axis.assert_called_once_with("off")

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.lab_to_rgb")
    def test_should_save_codebook_palette_to_file(
        self,
        mock_lab_to_rgb: Mock,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_lab_to_rgb.return_value = (128, 128, 128)
        mock_fig = Mock()
        mock_ax = Mock()
        mock_plt.subplots.return_value = (mock_fig, mock_ax)

        colors = [LabColor(l=50.0, a=0.0, b=0.0) for _ in range(4)]
        codebook = ColorCodebook(colors=colors, num_bins=4)

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "palette.png")
        renderer.render_codebook_palette(codebook, output_path)

        mock_fig.savefig.assert_called_once_with(output_path, dpi=150, bbox_inches="tight")

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.lab_to_rgb")
    def test_should_close_figure_after_saving(
        self,
        mock_lab_to_rgb: Mock,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_lab_to_rgb.return_value = (128, 128, 128)
        mock_fig = Mock()
        mock_ax = Mock()
        mock_plt.subplots.return_value = (mock_fig, mock_ax)

        colors = [LabColor(l=50.0, a=0.0, b=0.0) for _ in range(4)]
        codebook = ColorCodebook(colors=colors, num_bins=4)

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "palette.png")
        renderer.render_codebook_palette(codebook, output_path)

        mock_plt.close.assert_called_once_with(mock_fig)


class TestRenderDocumentHistograms:
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_lay_out_one_row_of_two_plots_when_two_classes_each_contribute_one_document(
        self,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_fig = Mock()
        mock_axes = np.array([[Mock(), Mock()]])
        mock_plt.subplots.return_value = (mock_fig, mock_axes)

        histogram = np.array([0.5, 0.3, 0.2])
        documents = [
            ColoredDocument(histogram=histogram, document_id="doc_0"),
            ColoredDocument(histogram=histogram, document_id="doc_1"),
        ]
        labels = [0, 1]
        label_names = ["Class A", "Class B"]

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "histograms.png")
        renderer.render_document_histograms(documents, labels, label_names, output_path, samples_per_class=1)

        mock_plt.subplots.assert_called_once_with(1, 2, figsize=(14, 4))

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_title_the_only_axis_when_a_single_document_is_selected(
        self,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_fig = Mock()
        mock_single_ax = Mock()
        mock_plt.subplots.return_value = (mock_fig, mock_single_ax)

        histogram = np.array([0.5, 0.3, 0.2])
        documents = [ColoredDocument(histogram=histogram, document_id="doc_0")]
        labels = [0]
        label_names = ["Class A"]

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "histograms.png")
        renderer.render_document_histograms(documents, labels, label_names, output_path, samples_per_class=1)

        mock_single_ax.set_title.assert_called_once_with("Class A (doc 0)")

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_hide_unused_axes_in_grid(
        self,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_fig = Mock()
        mock_unused_ax = Mock()
        mock_axes = np.array([[Mock(), Mock()], [Mock(), mock_unused_ax]])
        mock_plt.subplots.return_value = (mock_fig, mock_axes)

        histogram = np.array([0.5, 0.3, 0.2])
        documents = [
            ColoredDocument(histogram=histogram, document_id="doc_0"),
            ColoredDocument(histogram=histogram, document_id="doc_1"),
            ColoredDocument(histogram=histogram, document_id="doc_2"),
        ]
        labels = [0, 1, 2]
        label_names = ["Class A", "Class B", "Class C"]

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "histograms.png")
        renderer.render_document_histograms(documents, labels, label_names, output_path, samples_per_class=1)

        mock_unused_ax.axis.assert_called_once_with("off")

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_set_suptitle_for_histograms(
        self,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_fig = Mock()
        mock_axes = np.array([[Mock(), Mock()]])
        mock_plt.subplots.return_value = (mock_fig, mock_axes)

        histogram = np.array([0.5, 0.3, 0.2])
        documents = [
            ColoredDocument(histogram=histogram, document_id="doc_0"),
            ColoredDocument(histogram=histogram, document_id="doc_1"),
        ]
        labels = [0, 1]
        label_names = ["Class A", "Class B"]

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "histograms.png")
        renderer.render_document_histograms(documents, labels, label_names, output_path, samples_per_class=1)

        mock_fig.suptitle.assert_called_once_with("Document Color Histograms by Class")

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_save_histogram_figure_to_file(
        self,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_fig = Mock()
        mock_axes = np.array([[Mock(), Mock()]])
        mock_plt.subplots.return_value = (mock_fig, mock_axes)

        histogram = np.array([0.5, 0.3, 0.2])
        documents = [
            ColoredDocument(histogram=histogram, document_id="doc_0"),
            ColoredDocument(histogram=histogram, document_id="doc_1"),
        ]
        labels = [0, 1]
        label_names = ["Class A", "Class B"]

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "histograms.png")
        renderer.render_document_histograms(documents, labels, label_names, output_path, samples_per_class=1)

        mock_fig.savefig.assert_called_once_with(output_path, dpi=150, bbox_inches="tight")


class TestRenderTsneProjection:
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.matplotlib.colormaps")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.TSNE")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_clamp_tsne_perplexity_below_sample_count(
        self,
        mock_plt: Mock,
        mock_tsne_class: Mock,
        mock_colormaps: Mock,
        tmp_path: Path,
    ) -> None:
        mock_fig = Mock()
        mock_ax = Mock()
        mock_plt.subplots.return_value = (mock_fig, mock_ax)
        mock_cmap = MagicMock()
        mock_cmap.return_value = np.array([[1, 0, 0, 1], [0, 1, 0, 1]])
        mock_colormaps.__getitem__.return_value = mock_cmap

        mock_tsne = Mock()
        mock_tsne.fit_transform.return_value = np.array([[1.0, 2.0], [3.0, 4.0]])
        mock_tsne_class.return_value = mock_tsne

        documents = [
            ColoredDocument(histogram=SPLIT_HISTOGRAM),
            ColoredDocument(histogram=MIRRORED_HISTOGRAM),
        ]
        labels = [0, 1]
        label_names = ["Class A", "Class B"]

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "projection.png")
        renderer.render_tsne_projection(documents, labels, label_names, output_path)

        mock_tsne_class.assert_called_once_with(n_components=2, perplexity=1, random_state=42)

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.matplotlib.colormaps")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.TSNE")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_scatter_each_class_at_its_own_projected_points(
        self,
        mock_plt: Mock,
        mock_tsne_class: Mock,
        mock_colormaps: Mock,
        tmp_path: Path,
    ) -> None:
        mock_fig = Mock()
        mock_ax = Mock()
        mock_plt.subplots.return_value = (mock_fig, mock_ax)
        mock_cmap = MagicMock()
        mock_cmap.return_value = np.array([[1, 0, 0, 1], [0, 1, 0, 1]])
        mock_colormaps.__getitem__.return_value = mock_cmap

        mock_tsne = Mock()
        mock_tsne.fit_transform.return_value = np.array([[1.0, 2.0], [3.0, 4.0]])
        mock_tsne_class.return_value = mock_tsne

        documents = [
            ColoredDocument(histogram=SPLIT_HISTOGRAM),
            ColoredDocument(histogram=MIRRORED_HISTOGRAM),
        ]
        labels = [0, 1]
        label_names = ["Class A", "Class B"]

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "projection.png")
        renderer.render_tsne_projection(documents, labels, label_names, output_path)

        assert [
            (call.args[0].tolist(), call.args[1].tolist(), call.kwargs["label"])
            for call in mock_ax.scatter.call_args_list
        ] == [([1.0], [2.0], "Class A"), ([3.0], [4.0], "Class B")]

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.matplotlib.colormaps")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.TSNE")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_set_title_and_labels_for_projection(
        self,
        mock_plt: Mock,
        mock_tsne_class: Mock,
        mock_colormaps: Mock,
        tmp_path: Path,
    ) -> None:
        mock_fig = Mock()
        mock_ax = Mock()
        mock_plt.subplots.return_value = (mock_fig, mock_ax)
        mock_cmap = MagicMock()
        mock_cmap.return_value = np.array([[1, 0, 0, 1], [0, 1, 0, 1]])
        mock_colormaps.__getitem__.return_value = mock_cmap

        mock_tsne = Mock()
        mock_tsne.fit_transform.return_value = np.array([[1.0, 2.0], [3.0, 4.0]])
        mock_tsne_class.return_value = mock_tsne

        documents = [
            ColoredDocument(histogram=SPLIT_HISTOGRAM),
            ColoredDocument(histogram=MIRRORED_HISTOGRAM),
        ]
        labels = [0, 1]
        label_names = ["Class A", "Class B"]

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "projection.png")
        renderer.render_tsne_projection(documents, labels, label_names, output_path)

        mock_ax.set_title.assert_called_once_with("t-SNE Projection of Color Histograms")

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.matplotlib.colormaps")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.TSNE")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_save_projection_figure_to_file(
        self,
        mock_plt: Mock,
        mock_tsne_class: Mock,
        mock_colormaps: Mock,
        tmp_path: Path,
    ) -> None:
        mock_fig = Mock()
        mock_ax = Mock()
        mock_plt.subplots.return_value = (mock_fig, mock_ax)
        mock_cmap = MagicMock()
        mock_cmap.return_value = np.array([[1, 0, 0, 1], [0, 1, 0, 1]])
        mock_colormaps.__getitem__.return_value = mock_cmap

        mock_tsne = Mock()
        mock_tsne.fit_transform.return_value = np.array([[1.0, 2.0], [3.0, 4.0]])
        mock_tsne_class.return_value = mock_tsne

        documents = [
            ColoredDocument(histogram=SPLIT_HISTOGRAM),
            ColoredDocument(histogram=MIRRORED_HISTOGRAM),
        ]
        labels = [0, 1]
        label_names = ["Class A", "Class B"]

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "projection.png")
        renderer.render_tsne_projection(documents, labels, label_names, output_path)

        mock_fig.savefig.assert_called_once_with(output_path, dpi=150, bbox_inches="tight")


class TestRenderConfusionMatrix:
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.matplotlib.colormaps")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.confusion_matrix")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_count_every_named_class_when_computing_the_confusion_matrix(
        self,
        mock_plt: Mock,
        mock_cm_fn: Mock,
        mock_colormaps: Mock,
        tmp_path: Path,
    ) -> None:
        mock_fig = Mock()
        mock_ax = Mock()
        mock_ax.figure = mock_fig
        mock_plt.subplots.return_value = (mock_fig, mock_ax)
        mock_plt.setp = Mock()

        cm_array = np.array([[10, 2], [3, 15]])
        mock_cm_fn.return_value = cm_array

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "confusion.png")
        renderer.render_confusion_matrix([0, 0, 1, 1], [0, 1, 0, 1], ["A", "B"], output_path)

        mock_cm_fn.assert_called_once_with([0, 0, 1, 1], [0, 1, 0, 1], labels=range(2))

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.matplotlib.colormaps")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.confusion_matrix")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_display_the_computed_matrix_as_a_blues_heatmap(
        self,
        mock_plt: Mock,
        mock_cm_fn: Mock,
        mock_colormaps: Mock,
        tmp_path: Path,
    ) -> None:
        mock_fig = Mock()
        mock_ax = Mock()
        mock_ax.figure = mock_fig
        mock_plt.subplots.return_value = (mock_fig, mock_ax)
        mock_plt.setp = Mock()

        mock_colormaps.__getitem__.side_effect = _colormap_named
        cm_array = np.array([[10, 2], [3, 15]])
        mock_cm_fn.return_value = cm_array

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "confusion.png")
        renderer.render_confusion_matrix([0, 0, 1, 1], [0, 1, 0, 1], ["A", "B"], output_path)

        mock_ax.imshow.assert_called_once_with(cm_array, interpolation="nearest", cmap="colormap Blues")

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.matplotlib.colormaps")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.confusion_matrix")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_annotate_each_cell_with_its_count_in_a_contrasting_colour(
        self,
        mock_plt: Mock,
        mock_cm_fn: Mock,
        mock_colormaps: Mock,
        tmp_path: Path,
    ) -> None:
        mock_fig = Mock()
        mock_ax = Mock()
        mock_ax.figure = mock_fig
        mock_plt.subplots.return_value = (mock_fig, mock_ax)
        mock_plt.setp = Mock()

        cm_array = np.array([[10, 2], [3, 15]])
        mock_cm_fn.return_value = cm_array

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "confusion.png")
        renderer.render_confusion_matrix([0, 0, 1, 1], [0, 1, 0, 1], ["A", "B"], output_path)

        assert [(call.args, call.kwargs["color"]) for call in mock_ax.text.call_args_list] == [
            ((0, 0, "10"), "white"),
            ((1, 0, "2"), "black"),
            ((0, 1, "3"), "black"),
            ((1, 1, "15"), "white"),
        ]

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.matplotlib.colormaps")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.confusion_matrix")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_save_confusion_matrix_figure_to_file(
        self,
        mock_plt: Mock,
        mock_cm_fn: Mock,
        mock_colormaps: Mock,
        tmp_path: Path,
    ) -> None:
        mock_fig = Mock()
        mock_ax = Mock()
        mock_ax.figure = mock_fig
        mock_plt.subplots.return_value = (mock_fig, mock_ax)
        mock_plt.setp = Mock()

        cm_array = np.array([[10, 2], [3, 15]])
        mock_cm_fn.return_value = cm_array

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "confusion.png")
        renderer.render_confusion_matrix([0, 0, 1, 1], [0, 1, 0, 1], ["A", "B"], output_path)

        mock_fig.savefig.assert_called_once_with(output_path, dpi=150, bbox_inches="tight")


class TestRenderCorpusSignatures:
    def _make_inputs(self) -> tuple:
        histogram = np.array([0.4, 0.3, 0.2, 0.1])
        documents = [
            ColoredDocument(histogram=histogram, document_id="darwin_0"),
            ColoredDocument(histogram=histogram, document_id="smith_0"),
        ]
        labels = [0, 1]
        label_names = ["Darwin", "Smith"]
        colors = [LabColor(l=50.0, a=0.0, b=0.0) for _ in range(4)]
        codebook = ColorCodebook(colors=colors, num_bins=4)
        return documents, labels, label_names, codebook

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.lab_to_rgb")
    def test_should_create_one_subplot_row_per_corpus(
        self,
        mock_lab_to_rgb: Mock,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_lab_to_rgb.return_value = (128, 128, 128)
        mock_plt.subplots.return_value = (Mock(), np.array([Mock(), Mock()]))
        documents, labels, label_names, codebook = self._make_inputs()

        renderer = MatplotlibFigureRenderer()
        renderer.render_corpus_signatures(documents, labels, label_names, codebook, str(tmp_path / "sig.png"))

        mock_plt.subplots.assert_called_once_with(2, 1, figsize=(12, 3.0))

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.lab_to_rgb")
    def test_should_draw_one_bar_per_colour_share_for_each_corpus(
        self,
        mock_lab_to_rgb: Mock,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_lab_to_rgb.return_value = (128, 128, 128)
        axes = np.array([Mock(), Mock()])
        mock_plt.subplots.return_value = (Mock(), axes)
        documents, labels, label_names, codebook = self._make_inputs()

        renderer = MatplotlibFigureRenderer()
        renderer.render_corpus_signatures(documents, labels, label_names, codebook, str(tmp_path / "sig.png"))

        assert [[call.args[1] for call in axis.barh.call_args_list] for axis in axes] == [[0.4, 0.3, 0.2, 0.1]] * 2

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.lab_to_rgb")
    def test_should_set_suptitle_with_top_colors(
        self,
        mock_lab_to_rgb: Mock,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_lab_to_rgb.return_value = (128, 128, 128)
        mock_fig = Mock()
        mock_plt.subplots.return_value = (mock_fig, np.array([Mock(), Mock()]))
        documents, labels, label_names, codebook = self._make_inputs()

        renderer = MatplotlibFigureRenderer()
        renderer.render_corpus_signatures(documents, labels, label_names, codebook, str(tmp_path / "sig.png"))

        mock_fig.suptitle.assert_called_once_with("Per-corpus color signature (top 24 colors)")

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.lab_to_rgb")
    def test_should_save_corpus_signatures_to_file(
        self,
        mock_lab_to_rgb: Mock,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_lab_to_rgb.return_value = (128, 128, 128)
        mock_fig = Mock()
        mock_plt.subplots.return_value = (mock_fig, np.array([Mock(), Mock()]))
        documents, labels, label_names, codebook = self._make_inputs()

        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "sig.png")
        renderer.render_corpus_signatures(documents, labels, label_names, codebook, output_path)

        mock_fig.savefig.assert_called_once_with(output_path, dpi=150, bbox_inches="tight")

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.lab_to_rgb")
    def test_should_color_each_corpus_by_its_own_dominant_bin(
        self,
        mock_lab_to_rgb: Mock,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_lab_to_rgb.side_effect = lambda color: (int(color.l), 0, 0)
        mock_ax_a = Mock()
        mock_ax_b = Mock()
        mock_plt.subplots.return_value = (Mock(), np.array([mock_ax_a, mock_ax_b]))
        documents = [
            ColoredDocument(histogram=np.array([0.7, 0.1, 0.1, 0.1]), document_id="a_0"),
            ColoredDocument(histogram=np.array([0.1, 0.1, 0.1, 0.7]), document_id="b_0"),
        ]
        labels = [0, 1]
        label_names = ["A", "B"]
        codebook = ColorCodebook(colors=[LabColor(l=float(i * 10), a=0.0, b=0.0) for i in range(4)], num_bins=4)

        renderer = MatplotlibFigureRenderer()
        renderer.render_corpus_signatures(documents, labels, label_names, codebook, str(tmp_path / "sig.png"))

        first_bin_colors = (
            mock_ax_a.barh.call_args_list[0].kwargs["color"][0],
            mock_ax_b.barh.call_args_list[0].kwargs["color"][0],
        )
        assert first_bin_colors[0] != first_bin_colors[1]

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.lab_to_rgb")
    def test_should_draw_only_the_largest_shares_when_top_colors_is_smaller_than_the_codebook(
        self,
        mock_lab_to_rgb: Mock,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_lab_to_rgb.return_value = (128, 128, 128)
        mock_ax = Mock()
        mock_plt.subplots.return_value = (Mock(), np.array([mock_ax]))
        documents = [ColoredDocument(histogram=np.array([0.4, 0.3, 0.2, 0.1]), document_id="a_0")]
        codebook = ColorCodebook(colors=[LabColor(l=50.0, a=0.0, b=0.0) for _ in range(4)], num_bins=4)

        renderer = MatplotlibFigureRenderer()
        renderer.render_corpus_signatures(documents, [0], ["A"], codebook, str(tmp_path / "sig.png"), top_colors=2)

        assert [call.args[1] for call in mock_ax.barh.call_args_list] == [0.4, 0.3]

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.lab_to_rgb")
    def test_should_stack_bars_left_to_right_by_cumulative_width(
        self,
        mock_lab_to_rgb: Mock,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_lab_to_rgb.return_value = (128, 128, 128)
        mock_ax = Mock()
        mock_plt.subplots.return_value = (Mock(), np.array([mock_ax]))
        documents = [ColoredDocument(histogram=np.array([0.4, 0.3, 0.2, 0.1]), document_id="a_0")]
        codebook = ColorCodebook(colors=[LabColor(l=50.0, a=0.0, b=0.0) for _ in range(4)], num_bins=4)

        renderer = MatplotlibFigureRenderer()
        renderer.render_corpus_signatures(documents, [0], ["A"], codebook, str(tmp_path / "sig.png"))

        lefts = [call.kwargs["left"] for call in mock_ax.barh.call_args_list]
        assert np.allclose(lefts, [0.0, 0.4, 0.7, 0.9])

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.lab_to_rgb")
    def test_should_skip_corpus_with_no_documents(
        self,
        mock_lab_to_rgb: Mock,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_lab_to_rgb.return_value = (128, 128, 128)
        mock_ax_a = Mock()
        mock_ax_b = Mock()
        mock_plt.subplots.return_value = (Mock(), np.array([mock_ax_a, mock_ax_b]))
        documents = [ColoredDocument(histogram=np.array([0.4, 0.3, 0.2, 0.1]), document_id="a_0")]
        codebook = ColorCodebook(colors=[LabColor(l=50.0, a=0.0, b=0.0) for _ in range(4)], num_bins=4)

        renderer = MatplotlibFigureRenderer()
        renderer.render_corpus_signatures(documents, [0], ["A", "B"], codebook, str(tmp_path / "sig.png"))

        assert mock_ax_b.barh.call_count == 0


class TestSelectSamplesPerClass:
    def test_should_select_correct_number_of_samples_per_class(self) -> None:
        labels = [0, 0, 0, 1, 1, 1, 2, 2, 2]

        selected = MatplotlibFigureRenderer._select_samples_per_class(labels, 3, 2)

        assert len(selected) == 6

    def test_should_select_from_each_class(self) -> None:
        labels = [0, 0, 1, 1, 2, 2]

        selected = MatplotlibFigureRenderer._select_samples_per_class(labels, 3, 1)

        assert selected == [0, 2, 4]

    def test_should_handle_fewer_samples_than_requested(self) -> None:
        labels = [0, 1]

        selected = MatplotlibFigureRenderer._select_samples_per_class(labels, 2, 3)

        assert len(selected) == 2


class TestRenderRateDistortion:
    def _frontier(self) -> RateDistortionFrontier:
        return RateDistortionFrontier(
            [
                RateDistortionPoint("color_vq", 3.0, 5.0, 0.70),
                RateDistortionPoint("color_vq", 12.0, 1.0, 0.85),
                RateDistortionPoint("pq", 3.0, 0.02, None),
                RateDistortionPoint("pq", 12.0, 0.005, None),
                RateDistortionPoint("gzip", 48.0, 0.0, None),
            ]
        )

    def test_should_write_a_non_empty_rate_distortion_png(self, tmp_path: Path) -> None:
        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "rate_distortion.png")

        renderer.render_rate_distortion(self._frontier(), output_path)

        assert os.path.getsize(output_path) > 0

    def test_should_render_rate_distortion_at_exact_uncropped_size(self, tmp_path: Path) -> None:
        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "rate_distortion.png")

        renderer.render_rate_distortion(self._frontier(), output_path)

        expected = (int(RATE_DISTORTION_FIGURE_SIZE[0] * FIGURE_DPI), int(RATE_DISTORTION_FIGURE_SIZE[1] * FIGURE_DPI))
        with Image.open(output_path) as image:
            rendered_size = image.size
        assert rendered_size == expected


def _narrative_arc(beats: int = 3) -> NarrativeArc:
    points = [
        ArcPoint(
            beat=NarrativeBeat(index=index, title=f"Beat {index}", text="prose"),
            colour=LabColor(l=40.0 + index * 5.0, a=12.0, b=-8.0),
            histogram=ColoredDocument(histogram=np.full(4, 0.25, dtype=np.float64)),
        )
        for index in range(beats)
    ]
    return NarrativeArc(points=points, drift_series=[0.1] * (beats - 1), coherence_series=[0.2] * beats)


class TestRenderNarrativeArc:
    def test_should_write_a_non_empty_narrative_arc_png(self, tmp_path: Path) -> None:
        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "story_compass.png")

        renderer.render_narrative_arc(_narrative_arc(), output_path)

        assert os.path.getsize(output_path) > 0

    def test_should_render_narrative_arc_at_exact_uncropped_size(self, tmp_path: Path) -> None:
        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "story_compass.png")

        renderer.render_narrative_arc(_narrative_arc(), output_path)

        expected = (int(NARRATIVE_ARC_FIGURE_SIZE[0] * FIGURE_DPI), int(NARRATIVE_ARC_FIGURE_SIZE[1] * FIGURE_DPI))
        with Image.open(output_path) as image:
            rendered_size = image.size
        assert rendered_size == expected

    def test_should_render_a_single_beat_arc_without_crashing(self, tmp_path: Path) -> None:
        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "single.png")

        renderer.render_narrative_arc(_narrative_arc(beats=1), output_path)

        assert os.path.getsize(output_path) > 0

    @patch(f"{MODULE}.plt")
    @patch(f"{MODULE}.lab_to_rgb")
    def test_should_create_five_stacked_panels(self, mock_lab_to_rgb: Mock, mock_plt: Mock, tmp_path: Path) -> None:
        mock_lab_to_rgb.return_value = (128, 128, 128)
        mock_plt.subplots.return_value = (Mock(), np.array([Mock() for _ in range(5)]))

        MatplotlibFigureRenderer().render_narrative_arc(_narrative_arc(), str(tmp_path / "arc.png"))

        mock_plt.subplots.assert_called_once_with(5, 1, figsize=NARRATIVE_ARC_FIGURE_SIZE)

    @patch(f"{MODULE}.plt")
    @patch(f"{MODULE}.lab_to_rgb")
    def test_should_label_the_axis_panels_without_a_meaning_when_rendering_an_arc(
        self, mock_lab_to_rgb: Mock, mock_plt: Mock, tmp_path: Path
    ) -> None:
        mock_lab_to_rgb.return_value = (128, 128, 128)
        axes = np.array([Mock() for _ in range(5)])
        mock_plt.subplots.return_value = (Mock(), axes)

        MatplotlibFigureRenderer().render_narrative_arc(_narrative_arc(), str(tmp_path / "arc.png"))

        assert [axis.set_ylabel.call_args.args[0] for axis in axes[:3]] == ["Lightness", "Chroma", "Hue (deg)"]

    @patch(f"{MODULE}.plt")
    @patch(f"{MODULE}.lab_to_rgb")
    def test_should_draw_one_unit_swatch_per_beat_from_left_to_right(
        self, mock_lab_to_rgb: Mock, mock_plt: Mock, tmp_path: Path
    ) -> None:
        mock_lab_to_rgb.return_value = (128, 128, 128)
        axes = np.array([Mock() for _ in range(5)])
        mock_plt.subplots.return_value = (Mock(), axes)

        MatplotlibFigureRenderer().render_narrative_arc(_narrative_arc(beats=3), str(tmp_path / "arc.png"))

        assert [(call.args, call.kwargs["left"]) for call in axes[4].barh.call_args_list] == [
            ((0, 1.0), 0),
            ((0, 1.0), 1),
            ((0, 1.0), 2),
        ]

    @patch(f"{MODULE}.plt")
    @patch(f"{MODULE}.lab_to_rgb")
    def test_should_save_narrative_arc_without_cropping(
        self, mock_lab_to_rgb: Mock, mock_plt: Mock, tmp_path: Path
    ) -> None:
        mock_lab_to_rgb.return_value = (128, 128, 128)
        mock_fig = Mock()
        mock_plt.subplots.return_value = (mock_fig, np.array([Mock() for _ in range(5)]))
        output_path = str(tmp_path / "arc.png")

        MatplotlibFigureRenderer().render_narrative_arc(_narrative_arc(), output_path)

        mock_fig.savefig.assert_called_once_with(output_path, dpi=150)


def _write_sheet(directory: Path, name: str, shade: int) -> str:
    path = directory / name
    Image.new("RGB", (20, 28), (shade, shade, shade)).save(path, format="PNG")
    return str(path)


def _sheet_paths(directory: Path, count: int) -> list:
    return [_write_sheet(directory, f"sheet_{index}.png", 10 * index) for index in range(count)]


class TestRenderA4Gallery:
    def test_should_write_a_non_empty_gallery_png(self, tmp_path: Path) -> None:
        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "gallery.png")

        renderer.render_a4_gallery(_sheet_paths(tmp_path, 5), output_path, columns=3)

        assert os.path.getsize(output_path) > 0

    def test_should_raise_when_no_sheet_paths_are_provided(self, tmp_path: Path) -> None:
        renderer = MatplotlibFigureRenderer()

        with pytest.raises(ValueError, match="at least one sheet"):
            renderer.render_a4_gallery([], str(tmp_path / "gallery.png"))

    def test_should_render_identical_bytes_across_runs(self, tmp_path: Path) -> None:
        renderer = MatplotlibFigureRenderer()
        sheets = _sheet_paths(tmp_path, 4)
        first = str(tmp_path / "first.png")
        second = str(tmp_path / "second.png")

        renderer.render_a4_gallery(sheets, first, columns=2)
        renderer.render_a4_gallery(sheets, second, columns=2)

        assert (tmp_path / "first.png").read_bytes() == (tmp_path / "second.png").read_bytes()

    @patch(f"{MODULE}.plt")
    def test_should_clamp_columns_to_the_sheet_count(self, mock_plt: Mock, tmp_path: Path) -> None:
        mock_plt.subplots.return_value = (Mock(), np.array([Mock(), Mock()]))
        mock_plt.imread.return_value = np.zeros((2, 2, 3))

        MatplotlibFigureRenderer().render_a4_gallery(["a.png", "b.png"], str(tmp_path / "g.png"), columns=12)

        assert mock_plt.subplots.call_args.args == (1, 2)

    def test_should_write_a_non_empty_gallery_png_when_captions_are_provided(self, tmp_path: Path) -> None:
        renderer = MatplotlibFigureRenderer()
        output_path = str(tmp_path / "captioned.png")

        renderer.render_a4_gallery(_sheet_paths(tmp_path, 4), output_path, 2, ["a/w", "b/x", "c/y", "d/z"])

        assert os.path.getsize(output_path) > 0

    def test_should_raise_when_the_caption_count_does_not_match_the_sheet_count(self, tmp_path: Path) -> None:
        renderer = MatplotlibFigureRenderer()

        with pytest.raises(ValueError, match="one caption per sheet"):
            renderer.render_a4_gallery(_sheet_paths(tmp_path, 3), str(tmp_path / "g.png"), 2, ["only", "two"])

    @patch(f"{MODULE}.plt")
    def test_should_draw_a_caption_on_each_tile_when_captions_are_provided(
        self, mock_plt: Mock, tmp_path: Path
    ) -> None:
        axes = np.array([Mock(), Mock()])
        mock_plt.subplots.return_value = (Mock(), axes)
        mock_plt.imread.return_value = np.zeros((2, 2, 3))

        MatplotlibFigureRenderer().render_a4_gallery(["a.png", "b.png"], str(tmp_path / "g.png"), 2, ["a/w", "b/x"])

        assert [axis.text.call_args.args[2] for axis in axes] == ["a/w", "b/x"]

    @patch(f"{MODULE}.plt")
    def test_should_use_the_supplied_title_for_the_gallery(self, mock_plt: Mock, tmp_path: Path) -> None:
        figure = Mock()
        mock_plt.subplots.return_value = (figure, np.array([Mock()]))
        mock_plt.imread.return_value = np.zeros((2, 2, 3))

        MatplotlibFigureRenderer().render_a4_gallery(["a.png"], str(tmp_path / "g.png"), 1, None, "Barcodes")

        figure.suptitle.assert_called_once_with("Barcodes")

    def test_should_downsample_tiles_when_a_pixel_bound_is_given(self, tmp_path: Path) -> None:
        renderer = MatplotlibFigureRenderer()
        wide = str(tmp_path / "wide.png")
        Image.new("RGB", (800, 800), (10, 20, 30)).save(wide, format="PNG")

        renderer.render_a4_gallery([wide], str(tmp_path / "bounded.png"), 1, None, "Bounded", 100)

        assert os.path.getsize(tmp_path / "bounded.png") > 0

    def test_should_leave_tiles_at_full_size_when_no_pixel_bound_is_given(self, tmp_path: Path) -> None:
        loaded = _load_tile_image(_write_sheet(tmp_path, "full.png", 40), None)

        assert loaded.shape[:2] == (28, 20)

    def test_should_shrink_the_tile_to_the_pixel_bound(self, tmp_path: Path) -> None:
        loaded = _load_tile_image(_write_sheet(tmp_path, "bounded_tile.png", 40), 7)

        assert max(loaded.shape[:2]) <= 7


class TestRenderImageComparison:
    def test_should_write_a_non_empty_comparison_png(self, tmp_path: Path) -> None:
        renderer = MatplotlibFigureRenderer()
        panels = [(path, f"caption {index}") for index, path in enumerate(_sheet_paths(tmp_path, 2))]
        output_path = str(tmp_path / "two_ways.png")

        renderer.render_image_comparison(panels, "Two ways", output_path)

        assert os.path.getsize(output_path) > 0

    def test_should_raise_when_no_panels_are_provided(self, tmp_path: Path) -> None:
        renderer = MatplotlibFigureRenderer()

        with pytest.raises(ValueError, match="at least one panel"):
            renderer.render_image_comparison([], "Two ways", str(tmp_path / "two_ways.png"))

    @patch(f"{MODULE}.plt")
    def test_should_create_one_axis_per_panel(self, mock_plt: Mock, tmp_path: Path) -> None:
        mock_plt.subplots.return_value = (Mock(), np.array([Mock(), Mock()]))
        mock_plt.imread.return_value = np.zeros((2, 2, 3))

        panels = [("a.png", "meaning"), ("b.png", "bytes")]
        MatplotlibFigureRenderer().render_image_comparison(panels, "Two ways", str(tmp_path / "c.png"))

        assert mock_plt.subplots.call_args.args == (1, 2)

    @patch(f"{MODULE}.plt")
    def test_should_caption_each_panel(self, mock_plt: Mock, tmp_path: Path) -> None:
        axes = np.array([Mock(), Mock()])
        mock_plt.subplots.return_value = (Mock(), axes)
        mock_plt.imread.return_value = np.zeros((2, 2, 3))

        panels = [("a.png", "meaning"), ("b.png", "bytes")]
        MatplotlibFigureRenderer().render_image_comparison(panels, "Two ways", str(tmp_path / "c.png"))

        assert [axis.text.call_args.args[2] for axis in axes] == ["meaning", "bytes"]

    @patch(f"{MODULE}.plt")
    def test_should_set_the_comparison_title_on_the_figure(self, mock_plt: Mock, tmp_path: Path) -> None:
        figure = Mock()
        mock_plt.subplots.return_value = (figure, np.array([Mock()]))
        mock_plt.imread.return_value = np.zeros((2, 2, 3))

        MatplotlibFigureRenderer().render_image_comparison([("a.png", "meaning")], "Two ways", str(tmp_path / "c.png"))

        assert figure.suptitle.call_args.args == ("Two ways",)


class TestSaveFigure:
    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_create_output_directory_if_not_exists(
        self,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_fig = Mock()
        output_path = str(tmp_path / "subdir" / "figure.png")

        MatplotlibFigureRenderer._save_figure(mock_fig, output_path)

        assert os.path.isdir(str(tmp_path / "subdir"))

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_save_with_correct_dpi(
        self,
        mock_plt: Mock,
        tmp_path: Path,
    ) -> None:
        mock_fig = Mock()
        output_path = str(tmp_path / "figure.png")

        MatplotlibFigureRenderer._save_figure(mock_fig, output_path)

        mock_fig.savefig.assert_called_once_with(output_path, dpi=150, bbox_inches="tight")

    @patch("colors_of_meaning.infrastructure.visualization.matplotlib_figure_renderer.plt")
    def test_should_handle_filename_without_directory(
        self,
        mock_plt: Mock,
    ) -> None:
        mock_fig = Mock()

        MatplotlibFigureRenderer._save_figure(mock_fig, "figure.png")

        mock_fig.savefig.assert_called_once_with("figure.png", dpi=150, bbox_inches="tight")


def _objective_comparison(controls: bool = True) -> ObjectiveComparison:
    baseline = ObjectiveArmResult(arm="cosine_centred", mean_rho=-0.39, stdev_rho=0.02, seeds=8)
    challenger = ObjectiveArmResult(arm="delta_e_correlation", mean_rho=-0.55, stdev_rho=0.03, seeds=8)
    noise = ObjectiveArmResult(arm="noise", mean_rho=-0.01, stdev_rho=0.01, seeds=8)
    return ObjectiveComparison(
        results=[baseline, challenger], baseline_arm="cosine_centred", controls=[noise] if controls else []
    )


class TestRenderObjectiveComparison:
    def test_should_write_a_figure_when_arms_and_controls_are_supplied(self, tmp_path: Path) -> None:
        output_path = str(tmp_path / "objectives.png")

        MatplotlibFigureRenderer().render_objective_comparison(_objective_comparison(), output_path)

        assert os.path.getsize(output_path) > 0

    def test_should_write_a_figure_when_no_control_is_supplied(self, tmp_path: Path) -> None:
        output_path = str(tmp_path / "objectives_without_controls.png")

        MatplotlibFigureRenderer().render_objective_comparison(_objective_comparison(controls=False), output_path)

        assert os.path.getsize(output_path) > 0

    def test_should_label_the_x_axis_with_every_arm_name(self, tmp_path: Path) -> None:
        renderer = MatplotlibFigureRenderer()
        axis = Mock()
        with patch(f"{MODULE}.plt") as mock_plt:
            mock_plt.subplots.return_value = (Mock(), axis)
            renderer.render_objective_comparison(_objective_comparison(), str(tmp_path / "labels.png"))

        assert axis.set_xticklabels.call_args.args[0] == ["cosine_centred", "delta_e_correlation"]

    def test_should_draw_one_reference_line_per_control(self, tmp_path: Path) -> None:
        renderer = MatplotlibFigureRenderer()
        axis = Mock()
        with patch(f"{MODULE}.plt") as mock_plt:
            mock_plt.subplots.return_value = (Mock(), axis)
            renderer.render_objective_comparison(_objective_comparison(), str(tmp_path / "controls.png"))

        assert len([call for call in axis.axhline.call_args_list if "label" in call.kwargs]) == 1


class TestRealAggRendering:
    def test_should_draw_zero_rows_and_columns_for_a_named_class_when_it_is_absent_from_the_sample(
        self, tmp_path: Path
    ) -> None:
        with _drawn_axes() as drawn:
            MatplotlibFigureRenderer().render_confusion_matrix(
                [0, 2, 2], [0, 2, 0], ["A", "B", "C"], str(tmp_path / "confusion.png")
            )

        assert drawn[0].images[0].get_array().tolist() == [[1, 0, 0], [0, 0, 0], [1, 0, 1]]

    def test_should_write_a_readable_confusion_matrix_png_when_a_named_class_is_absent(self, tmp_path: Path) -> None:
        output_path = str(tmp_path / "confusion.png")

        with _closing_every_figure():
            MatplotlibFigureRenderer().render_confusion_matrix([0, 2, 2], [0, 2, 0], ["A", "B", "C"], output_path)

        assert imread(output_path).size > 0

    @pytest.mark.parametrize(
        ("y_true", "y_pred"),
        [([0, 2], [0, 1]), ([0, 1], [0, 2]), ([-1, 1], [0, 1])],
        ids=["true-label-too-large", "predicted-label-too-large", "negative-true-label"],
    )
    def test_should_raise_when_a_confusion_matrix_label_lies_outside_the_label_names(
        self, y_true: List[int], y_pred: List[int], tmp_path: Path
    ) -> None:
        with _closing_every_figure(), pytest.raises(ValueError, match=r"outside \[0, 2\)"):
            MatplotlibFigureRenderer().render_confusion_matrix(y_true, y_pred, ["A", "B"], str(tmp_path / "cm.png"))

    @pytest.mark.parametrize(
        ("y_true", "y_pred"),
        [([], []), ([], [0]), ([0], [])],
        ids=["both-empty", "true-labels-empty", "predictions-empty"],
    )
    def test_should_raise_when_the_confusion_matrix_has_no_predictions(
        self, y_true: List[int], y_pred: List[int], tmp_path: Path
    ) -> None:
        with _closing_every_figure(), pytest.raises(ValueError, match="at least one prediction"):
            MatplotlibFigureRenderer().render_confusion_matrix(y_true, y_pred, ["A", "B"], str(tmp_path / "cm.png"))

    @pytest.mark.parametrize("document_count", [0, 1])
    def test_should_raise_when_tsne_receives_fewer_than_two_documents(
        self, document_count: int, tmp_path: Path
    ) -> None:
        documents = _one_hot_documents(2)[:document_count]

        with _closing_every_figure(), pytest.raises(ValueError, match="at least two documents"):
            MatplotlibFigureRenderer().render_tsne_projection(
                documents, [0] * document_count, ["A"], str(tmp_path / "tsne.png")
            )

    def test_should_raise_when_a_tsne_label_lies_outside_the_label_names(self, tmp_path: Path) -> None:
        with _closing_every_figure(), pytest.raises(ValueError, match=r"outside \[0, 2\)"):
            MatplotlibFigureRenderer().render_tsne_projection(
                _one_hot_documents(2), [0, 2], ["A", "B"], str(tmp_path / "tsne.png")
            )

    @pytest.mark.parametrize("spread", [0.0, 1e-50, 1e-30])
    def test_should_raise_instead_of_projecting_when_histograms_are_identical_or_nearly_so(
        self, spread: float, tmp_path: Path
    ) -> None:
        with _closing_every_figure(), pytest.raises(ValueError, match="identical or nearly so"):
            MatplotlibFigureRenderer().render_tsne_projection(
                _documents_spread_apart(spread), [0, 1, 0], ["A", "B"], str(tmp_path / "tsne.png")
            )

    @pytest.mark.parametrize("spread", [0.0, 1e-30])
    def test_should_exit_with_the_value_error_not_a_segmentation_fault_when_histograms_are_identical_or_nearly_so(
        self, spread: float, tmp_path: Path
    ) -> None:
        completed = _run_tsne_crash_probe(str(tmp_path / "tsne.png"), spread)

        assert (completed.returncode, completed.stdout) == (0, "ValueError\n")

    def test_should_render_a_tsne_projection_when_histograms_differ_by_a_millionth(self, tmp_path: Path) -> None:
        output_path = str(tmp_path / "tsne.png")

        with _closing_every_figure():
            MatplotlibFigureRenderer().render_tsne_projection(
                _documents_spread_apart(1e-6), [0, 1, 1], ["A", "B"], output_path
            )

        assert imread(output_path).size > 0

    def test_should_write_a_tsne_png_when_there_are_more_than_ten_classes(self, tmp_path: Path) -> None:
        output_path = str(tmp_path / "tsne.png")
        class_names = [f"class {index}" for index in range(12)]

        with _closing_every_figure():
            MatplotlibFigureRenderer().render_tsne_projection(
                _one_hot_documents(12), list(range(12)), class_names, output_path
            )

        assert imread(output_path).size > 0

    def test_should_draw_each_histogram_bar_at_its_colour_bin(self, tmp_path: Path) -> None:
        document = ColoredDocument(histogram=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.75, 0.25]))

        with _drawn_axes() as drawn:
            MatplotlibFigureRenderer().render_document_histograms(
                [document], [0], ["A"], str(tmp_path / "histograms.png"), samples_per_class=1
            )

        assert [bar.get_x() + bar.get_width() / 2 for bar in drawn[0].patches] == [6.0, 7.0]

    @pytest.mark.parametrize("samples_per_class", [0, -1])
    def test_should_raise_when_fewer_than_one_sample_per_class_is_asked_for(
        self, tmp_path: Path, samples_per_class: int
    ) -> None:
        with (
            _closing_every_figure(),
            pytest.raises(ValueError, match=f"samples_per_class of at least 1, got {samples_per_class}"),
        ):
            MatplotlibFigureRenderer().render_document_histograms(
                _one_hot_documents(2), [0, 1], ["A", "B"], str(tmp_path / "histograms.png"), samples_per_class
            )

    def test_should_raise_when_no_document_carries_one_of_the_label_names(self, tmp_path: Path) -> None:
        with _closing_every_figure(), pytest.raises(ValueError, match="no document is labelled"):
            MatplotlibFigureRenderer().render_document_histograms(
                _one_hot_documents(2), [5, 6], ["A"], str(tmp_path / "histograms.png")
            )

    def test_should_show_the_white_figure_background_in_the_padding_cells_when_the_palette_is_not_square(
        self, tmp_path: Path
    ) -> None:
        output_path = str(tmp_path / "palette.png")
        codebook = ColorCodebook(colors=[PURE_RED] * NON_SQUARE_PALETTE_SIZE, num_bins=NON_SQUARE_PALETTE_SIZE)

        with _closing_every_figure():
            MatplotlibFigureRenderer().render_codebook_palette(codebook, output_path)

        assert _padding_cell_pixels(imread(output_path)) == [WHITE_PIXEL] * len(PADDING_CELLS)

    def test_should_raise_when_corpus_signatures_have_no_label_names(self, tmp_path: Path) -> None:
        codebook = ColorCodebook.create_uniform_grid(2)

        with _closing_every_figure(), pytest.raises(ValueError, match="at least one label name"):
            MatplotlibFigureRenderer().render_corpus_signatures(
                _one_hot_documents(8), [0] * 8, [], codebook, str(tmp_path / "signatures.png")
            )

    @pytest.mark.parametrize("mismatched_bins", [2, 9, 16], ids=["shorter", "one-longer", "longer"])
    def test_should_raise_when_a_histogram_length_differs_from_the_codebook_after_one_that_matches(
        self, mismatched_bins: int, tmp_path: Path
    ) -> None:
        documents = [ColoredDocument(histogram=np.eye(8)[0]), ColoredDocument(histogram=np.eye(mismatched_bins)[0])]

        with (
            _closing_every_figure(),
            pytest.raises(ValueError, match=f"a histogram of {mismatched_bins} bins where the codebook has 8"),
        ):
            MatplotlibFigureRenderer().render_corpus_signatures(
                documents, [0, 0], ["A"], ColorCodebook.create_uniform_grid(2), str(tmp_path / "signatures.png")
            )

    def test_should_write_a_signature_png_when_every_histogram_matches_the_codebook(self, tmp_path: Path) -> None:
        output_path = str(tmp_path / "signatures.png")

        with _closing_every_figure():
            MatplotlibFigureRenderer().render_corpus_signatures(
                _one_hot_documents(8), [0, 1] * 4, ["A", "B"], ColorCodebook.create_uniform_grid(2), output_path
            )

        assert imread(output_path).size > 0
