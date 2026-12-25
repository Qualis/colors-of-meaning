import pytest

from colors_of_meaning.domain.service.cell_geometry import (
    a4_canvas_pixels,
    cell_center,
    tile_canvas,
    tile_grid,
)

SINGLE_COLUMN_OF_TEN_PIXEL_CELLS = [(0, 0, 10, 10), (0, 10, 10, 20), (0, 20, 10, 30)]
SINGLE_ROW_OF_TEN_PIXEL_CELLS = [(0, 0, 10, 10), (10, 0, 20, 10), (20, 0, 30, 10)]
ONE_PIXEL_CELLS_OF_A_THREE_BY_TWO_CANVAS = [
    (0, 0, 1, 1),
    (1, 0, 2, 1),
    (2, 0, 3, 1),
    (0, 1, 1, 2),
    (1, 1, 2, 2),
    (2, 1, 3, 2),
]
A4_PIXELS_AT_ONE_DPI = (8, 12)


class TestTileGrid:
    def test_should_produce_columns_times_rows_boxes(self) -> None:
        boxes = tile_grid(64, 64, columns=8, rows=8)

        assert len(boxes) == 64

    def test_should_span_full_canvas(self) -> None:
        boxes = tile_grid(100, 50, columns=7, rows=3)

        assert boxes[0][:2] == (0, 0) and boxes[-1][2:] == (100, 50)

    def test_should_reject_non_positive_columns(self) -> None:
        with pytest.raises(ValueError, match="columns and rows must be positive"):
            tile_grid(100, 100, columns=0, rows=4)

    def test_should_reject_the_grid_when_rows_is_zero(self) -> None:
        with pytest.raises(ValueError, match="columns and rows must be positive"):
            tile_grid(100, 100, columns=4, rows=0)

    def test_should_stack_cells_in_one_column_when_columns_is_one(self) -> None:
        assert tile_grid(10, 30, columns=1, rows=3) == SINGLE_COLUMN_OF_TEN_PIXEL_CELLS


class TestTileCanvas:
    def test_should_produce_columns_times_rows_boxes(self) -> None:
        boxes = tile_canvas(100, 60, cell_size=10)

        assert len(boxes) == 60

    def test_should_start_first_box_at_origin(self) -> None:
        boxes = tile_canvas(100, 60, cell_size=10)

        assert boxes[0][:2] == (0, 0)

    def test_should_end_last_box_at_canvas_corner(self) -> None:
        boxes = tile_canvas(2480, 3508, cell_size=118)

        assert boxes[-1][2:] == (2480, 3508)

    def test_should_tile_canvas_without_gaps_or_overlap(self) -> None:
        canvas_width, canvas_height, cell_size = 2480, 3508, 118
        columns = canvas_width // cell_size

        boxes = tile_canvas(canvas_width, canvas_height, cell_size)

        assert all(boxes[i][2] == boxes[i + 1][0] for i in range(len(boxes) - 1) if (i + 1) % columns != 0)

    def test_should_order_boxes_row_major(self) -> None:
        boxes = tile_canvas(30, 20, cell_size=10)

        assert boxes[1][0] > boxes[0][0] and boxes[3][1] > boxes[0][1]

    def test_should_reject_non_positive_cell_size(self) -> None:
        with pytest.raises(ValueError, match="cell_size must be positive"):
            tile_canvas(100, 100, cell_size=0)

    def test_should_reject_cell_size_larger_than_canvas(self) -> None:
        with pytest.raises(ValueError, match="larger than the canvas"):
            tile_canvas(50, 50, cell_size=100)

    @pytest.mark.parametrize(
        "canvas_width, canvas_height",
        [(5, 100), (100, 5)],
        ids=["narrower-than-a-cell", "shorter-than-a-cell"],
    )
    def test_should_reject_cell_size_larger_than_the_canvas_when_only_one_side_is_too_small(
        self, canvas_width: int, canvas_height: int
    ) -> None:
        with pytest.raises(ValueError, match="larger than the canvas"):
            tile_canvas(canvas_width, canvas_height, cell_size=10)

    def test_should_tile_one_pixel_cells_when_cell_size_is_one(self) -> None:
        assert tile_canvas(3, 2, cell_size=1) == ONE_PIXEL_CELLS_OF_A_THREE_BY_TWO_CANVAS

    def test_should_lay_one_row_of_cells_when_the_canvas_is_one_cell_tall(self) -> None:
        assert tile_canvas(30, 10, cell_size=10) == SINGLE_ROW_OF_TEN_PIXEL_CELLS

    def test_should_lay_one_column_of_cells_when_the_canvas_is_one_cell_wide(self) -> None:
        assert tile_canvas(10, 30, cell_size=10) == SINGLE_COLUMN_OF_TEN_PIXEL_CELLS


class TestCellCenter:
    def test_should_return_geometric_center_of_box(self) -> None:
        assert cell_center((0, 0, 10, 20)) == (5, 10)


class TestA4CanvasPixels:
    def test_should_return_exact_a4_dimensions_at_300_dpi(self) -> None:
        assert a4_canvas_pixels(300) == (2480, 3508)

    def test_should_scale_dimensions_with_dpi(self) -> None:
        assert a4_canvas_pixels(72) == (595, 842)

    def test_should_round_a4_to_whole_pixels_when_dpi_is_one(self) -> None:
        assert a4_canvas_pixels(1) == A4_PIXELS_AT_ONE_DPI

    def test_should_reject_non_positive_dpi(self) -> None:
        with pytest.raises(ValueError, match="dpi must be positive"):
            a4_canvas_pixels(0)
