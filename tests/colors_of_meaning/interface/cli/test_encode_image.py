from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec, patch

import numpy as np
import pytest
import tyro

from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.service.color_mapper import ColorMapper
from colors_of_meaning.domain.service.document_image_renderer import DocumentImageRenderer
from colors_of_meaning.interface.cli.encode_image import (
    EncodeImageArgs,
    _build_encode_use_case,
    _resolve_text,
    main,
)
from colors_of_meaning.shared.synesthetic_config import SynestheticConfig

MODULE = "colors_of_meaning.interface.cli.encode_image"
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
SENTENCE_EMBEDDINGS = np.ones((2, 384))


def _run_encode_image_main(args: EncodeImageArgs) -> SimpleNamespace:
    with ExitStack() as stack:
        patched = SimpleNamespace(
            config_class=stack.enter_context(patch(f"{MODULE}.SynestheticConfig")),
            resolve_text=stack.enter_context(patch(f"{MODULE}._resolve_text", return_value="a document")),
            build_use_case=stack.enter_context(patch(f"{MODULE}._build_encode_use_case")),
            renderer_class=stack.enter_context(
                patch(
                    f"{MODULE}.PillowDocumentImageRenderer",
                    return_value=create_autospec(DocumentImageRenderer, instance=True),
                )
            ),
            use_case_class=stack.enter_context(patch(f"{MODULE}.EncodeDocumentToImageUseCase", autospec=True)),
            adapter_class=stack.enter_context(patch(f"{MODULE}.SentenceEmbeddingAdapter")),
        )
        stack.enter_context(patch("builtins.print"))
        patched.adapter_class.return_value.encode_document_sentences.return_value = SENTENCE_EMBEDDINGS
        patched.use_case_class.return_value.execute.return_value = ColoredDocument.from_color_sequence(
            [0, 1], num_bins=8
        )
        main(args)
    return patched


class TestEncodeImageArgs:
    def test_should_default_layout_to_score(self) -> None:
        assert EncodeImageArgs().layout == "score"

    def test_should_default_dpi_to_300(self) -> None:
        assert EncodeImageArgs().dpi == 300

    def test_should_default_to_the_unconstrained_mapper_type_when_no_mapper_type_is_given(self) -> None:
        assert EncodeImageArgs().mapper_type == "unconstrained"

    def test_should_exit_with_a_usage_error_when_the_mapper_type_is_unknown(self) -> None:
        with pytest.raises(SystemExit) as exited:
            tyro.cli(EncodeImageArgs, args=["--mapper-type", "plain"])

        assert exited.value.code == 2

    def test_should_default_to_a_committed_sample_file_when_no_dataset_path_is_given(self) -> None:
        assert (REPOSITORY_ROOT / EncodeImageArgs().dataset_path).is_file()


class TestResolveText:
    def test_should_use_explicit_text_when_provided(self) -> None:
        args = EncodeImageArgs(text="hello world")

        assert _resolve_text(args) == "hello world"

    def test_should_read_the_indexed_non_blank_line_of_the_dataset_when_text_is_absent(self, tmp_path: Path) -> None:
        dataset = tmp_path / "docs.txt"
        dataset.write_text("alpha\n\n  beta  \ngamma\n", encoding="utf-8")
        args = EncodeImageArgs(text="", dataset_path=str(dataset), index=1)

        assert _resolve_text(args) == "beta"


class TestBuildEncodeUseCase:
    @patch(f"{MODULE}.EncodeDocumentUseCase")
    @patch(f"{MODULE}.QuantizedColorMapper")
    @patch(f"{MODULE}.load_codebook")
    @patch(f"{MODULE}.load_color_mapper")
    def test_should_return_use_case_when_codebook_exists(
        self,
        _mock_load_color_mapper: Mock,
        mock_load_codebook: Mock,
        _mock_quantized_class: Mock,
        mock_encode_class: Mock,
        experiment_config: SynestheticConfig,
    ) -> None:
        mock_load_codebook.return_value = Mock()

        use_case = _build_encode_use_case(EncodeImageArgs(), experiment_config)

        assert use_case is mock_encode_class.return_value

    @patch(f"{MODULE}.EncodeDocumentUseCase")
    @patch(f"{MODULE}.load_codebook")
    @patch(f"{MODULE}.load_color_mapper")
    def test_should_load_the_projector_of_the_requested_type_from_the_model_path_when_building_the_use_case(
        self,
        mock_load_color_mapper: Mock,
        _mock_load_codebook: Mock,
        _mock_encode_class: Mock,
        experiment_config: SynestheticConfig,
    ) -> None:
        mock_load_color_mapper.return_value = create_autospec(ColorMapper, instance=True)

        _build_encode_use_case(
            EncodeImageArgs(model_path="structured.pth", mapper_type="structured"), experiment_config
        )

        mock_load_color_mapper.assert_called_once_with("structured", experiment_config, "structured.pth")

    @patch(f"{MODULE}.EncodeDocumentUseCase")
    @patch(f"{MODULE}.QuantizedColorMapper")
    @patch(f"{MODULE}.load_codebook")
    @patch(f"{MODULE}.load_color_mapper")
    def test_should_quantise_the_loaded_projector_to_the_named_codebook_when_building_the_use_case(
        self,
        mock_load_color_mapper: Mock,
        mock_load_codebook: Mock,
        mock_quantized_class: Mock,
        _mock_encode_class: Mock,
        experiment_config: SynestheticConfig,
    ) -> None:
        _build_encode_use_case(EncodeImageArgs(codebook_name="codebook_64"), experiment_config)

        mock_load_codebook.assert_called_once_with("codebook_64")
        mock_quantized_class.assert_called_once_with(
            mock_load_color_mapper.return_value, mock_load_codebook.return_value
        )


class TestEncodeImageMain:
    def test_should_render_the_embedded_text_with_the_requested_layout_when_encoding(self) -> None:
        patched = _run_encode_image_main(EncodeImageArgs(index=3, layout="signature", output_path="page.png", dpi=150))

        patched.adapter_class.return_value.encode_document_sentences.assert_called_once_with("a document")
        patched.use_case_class.return_value.execute.assert_called_once_with(
            SENTENCE_EMBEDDINGS, document_id="encoded_3", layout="signature", output_path="page.png", dpi=150
        )

    def test_should_encode_with_the_named_model_and_codebook_when_both_are_given(self) -> None:
        args = EncodeImageArgs(config="custom.yaml", model_path="model.pth", codebook_name="codebook_64")

        patched = _run_encode_image_main(args)

        patched.build_use_case.assert_called_once_with(args, patched.config_class.from_yaml.return_value)
        patched.use_case_class.assert_called_once_with(
            patched.build_use_case.return_value, patched.renderer_class.return_value
        )
