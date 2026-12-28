from pathlib import Path
from unittest.mock import Mock, create_autospec, patch

import numpy as np
import pytest
import tyro

from colors_of_meaning.interface.cli.compress import main, CompressArgs
from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.domain.service.compression_baseline import CompressedResult, CompressionBaseline
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig


def _patched_config() -> SynestheticConfig:
    return SynestheticConfig()


def _run_vq_analysis(args: CompressArgs, config: SynestheticConfig) -> Mock:
    with (
        patch("colors_of_meaning.interface.cli.compress.np"),
        patch("colors_of_meaning.interface.cli.compress.ColorVqCompressionBaseline") as color_vq_class,
        patch("colors_of_meaning.interface.cli.compress.load_color_mapper") as load_color_mapper,
        patch("colors_of_meaning.interface.cli.compress.load_codebook"),
        patch("colors_of_meaning.interface.cli.compress.SynestheticConfig") as config_class,
        patch("builtins.print"),
    ):
        config_class.from_yaml.return_value = config
        color_vq_class.return_value.compress.return_value = CompressedResult(
            compressed_size_bits=100, original_size_bits=1000, reconstruction_error=2.5
        )
        color_vq_class.return_value.codec.shared_palette_overhead_bits.return_value = 393216
        main(args)
    return load_color_mapper


class TestCompressCLI:
    def test_should_load_the_projector_of_the_requested_type_from_the_model_path_when_analysing(self) -> None:
        config = _patched_config()

        load_color_mapper = _run_vq_analysis(
            CompressArgs(embeddings_path="embeddings.npy", model_path="structured.pth", mapper_type="structured"),
            config,
        )

        load_color_mapper.assert_called_once_with("structured", config, "structured.pth")

    def test_should_default_to_the_unconstrained_mapper_type_when_no_mapper_type_is_given(self) -> None:
        assert CompressArgs(embeddings_path="embeddings.npy").mapper_type == "unconstrained"

    def test_should_exit_with_a_usage_error_when_the_mapper_type_is_unknown(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(CompressArgs, args=["--embeddings-path", "embeddings.npy", "--mapper-type", "plain"])

        assert exited.value.code == 2

    def test_should_exit_with_a_usage_error_when_no_embeddings_path_is_given(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(CompressArgs, args=[])

        assert exited.value.code == 2

    @patch("colors_of_meaning.interface.cli.compress.np")
    @patch("colors_of_meaning.interface.cli.compress.ColorVqCompressionBaseline")
    @patch("colors_of_meaning.interface.cli.compress.load_color_mapper")
    @patch("colors_of_meaning.interface.cli.compress.load_codebook")
    @patch("colors_of_meaning.interface.cli.compress.SynestheticConfig")
    @patch("builtins.print")
    def test_should_construct_color_vq_baseline_with_loaded_codebook(
        self,
        mock_print: Mock,
        mock_config_class: Mock,
        mock_load_codebook: Mock,
        mock_mapper_class: Mock,
        mock_color_vq_class: Mock,
        mock_np: Mock,
        tmp_path: Path,
    ) -> None:
        mock_config_class.from_yaml.return_value = _patched_config()
        codebook = Mock()
        mock_load_codebook.return_value = codebook
        mock_np.load.return_value = np.random.default_rng(0).standard_normal((5, 8)).astype(np.float32)
        mock_color_vq_class.return_value.compress.return_value = CompressedResult(
            compressed_size_bits=100,
            original_size_bits=1000,
            reconstruction_error=2.5,
        )
        mock_color_vq_class.return_value.codec.shared_palette_overhead_bits.return_value = 393216

        main(CompressArgs(embeddings_path=str(tmp_path / "embeddings.npy")))

        mock_color_vq_class.assert_called_once_with(codebook=codebook, color_mapper=mock_mapper_class.return_value)

    @patch("colors_of_meaning.interface.cli.compress.np")
    @patch("colors_of_meaning.interface.cli.compress.ColorVqCompressionBaseline")
    @patch("colors_of_meaning.interface.cli.compress.load_color_mapper")
    @patch("colors_of_meaning.interface.cli.compress.load_codebook")
    @patch("colors_of_meaning.interface.cli.compress.SynestheticConfig")
    @patch("builtins.print")
    def test_should_compress_embeddings_in_vq_analysis_mode(
        self,
        mock_print: Mock,
        mock_config_class: Mock,
        mock_load_codebook: Mock,
        mock_mapper_class: Mock,
        mock_color_vq_class: Mock,
        mock_np: Mock,
        tmp_path: Path,
    ) -> None:
        mock_config_class.from_yaml.return_value = _patched_config()
        mock_load_codebook.return_value = Mock()
        embeddings = np.random.default_rng(0).standard_normal((5, 8)).astype(np.float32)
        mock_np.load.return_value = embeddings
        mock_color_vq_class.return_value.compress.return_value = CompressedResult(
            compressed_size_bits=100,
            original_size_bits=1000,
            reconstruction_error=2.5,
        )
        mock_color_vq_class.return_value.codec.shared_palette_overhead_bits.return_value = 393216

        main(CompressArgs(embeddings_path=str(tmp_path / "embeddings.npy")))

        mock_color_vq_class.return_value.compress.assert_called_once_with(embeddings)

    @patch("colors_of_meaning.interface.cli.compress.np")
    @patch("colors_of_meaning.interface.cli.compress.CompressionComparisonUseCase")
    @patch("colors_of_meaning.interface.cli.compress.ColorVqCompressionBaseline")
    @patch("colors_of_meaning.interface.cli.compress.PQCompressionBaseline")
    @patch("colors_of_meaning.interface.cli.compress.GzipCompressionBaseline")
    @patch("colors_of_meaning.interface.cli.compress.load_color_mapper")
    @patch("colors_of_meaning.interface.cli.compress.load_codebook")
    @patch("colors_of_meaning.interface.cli.compress.SynestheticConfig")
    @patch("builtins.print")
    def test_should_include_color_vq_in_baseline_comparison_list(
        self,
        mock_print: Mock,
        mock_config_class: Mock,
        mock_load_codebook: Mock,
        mock_mapper_class: Mock,
        mock_gzip_class: Mock,
        mock_pq_class: Mock,
        mock_color_vq_class: Mock,
        mock_comparison_class: Mock,
        mock_np: Mock,
        tmp_path: Path,
    ) -> None:
        mock_config_class.from_yaml.return_value = _patched_config()
        mock_load_codebook.return_value = Mock()
        mock_np.load.return_value = np.random.default_rng(0).standard_normal((10, 8)).astype(np.float32)
        mock_comparison_class.return_value.execute.return_value = [
            {
                "method": "color_vq",
                "compressed_size_bits": 100,
                "original_size_bits": 1000,
                "compression_ratio": 10.0,
                "bits_per_token": 10.0,
                "reconstruction_error": 4.2,
            },
        ]

        main(CompressArgs(compare_baselines=True, embeddings_path=str(tmp_path / "embeddings.npy")))

        baselines = mock_comparison_class.call_args.kwargs["baselines"]
        assert baselines[2] is mock_color_vq_class.return_value

    @patch("colors_of_meaning.interface.cli.compress.np")
    @patch("colors_of_meaning.interface.cli.compress.CompressionComparisonUseCase")
    @patch("colors_of_meaning.interface.cli.compress.ColorVqCompressionBaseline")
    @patch("colors_of_meaning.interface.cli.compress.PQCompressionBaseline")
    @patch("colors_of_meaning.interface.cli.compress.GzipCompressionBaseline")
    @patch("colors_of_meaning.interface.cli.compress.load_color_mapper")
    @patch("colors_of_meaning.interface.cli.compress.load_codebook")
    @patch("colors_of_meaning.interface.cli.compress.SynestheticConfig")
    @patch("builtins.print")
    def test_should_print_the_distortion_as_not_available_when_a_baseline_reports_none(
        self,
        mock_print: Mock,
        mock_config_class: Mock,
        mock_load_codebook: Mock,
        mock_mapper_class: Mock,
        mock_gzip_class: Mock,
        mock_pq_class: Mock,
        mock_color_vq_class: Mock,
        mock_comparison_class: Mock,
        mock_np: Mock,
        tmp_path: Path,
    ) -> None:
        mock_config_class.from_yaml.return_value = _patched_config()
        mock_load_codebook.return_value = Mock()
        mock_np.load.return_value = np.random.default_rng(0).standard_normal((10, 8)).astype(np.float32)
        mock_mapper_class.return_value = create_autospec(ColorMapper, instance=True)
        mock_gzip_class.return_value = create_autospec(CompressionBaseline, instance=True)
        mock_pq_class.return_value = create_autospec(CompressionBaseline, instance=True)
        mock_color_vq_class.return_value = create_autospec(CompressionBaseline, instance=True)
        mock_comparison_class.return_value.execute.return_value = [
            {
                "method": "gzip",
                "compressed_size_bits": 500,
                "original_size_bits": 1000,
                "compression_ratio": 2.0,
                "bits_per_token": 50.0,
                "reconstruction_error": None,
            },
        ]

        main(CompressArgs(compare_baselines=True, embeddings_path=str(tmp_path / "embeddings.npy")))

        mock_print.assert_any_call("gzip                      embedding      2.00x       50.00           N/A   MSE")
