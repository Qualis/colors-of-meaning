from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec, patch

import numpy as np

from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.domain.service.document_image_renderer import DocumentImageRenderer
from colors_of_meaning.interface.cli.encode_image import (
    EncodeImageArgs,
    _build_encode_use_case,
    _load_documents,
    _resolve_text,
    main,
)

MODULE = "colors_of_meaning.interface.cli.encode_image"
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


class TestLoadDocuments:
    def test_should_read_non_blank_lines(self, tmp_path: Path) -> None:
        dataset = tmp_path / "docs.txt"
        dataset.write_text("first\n\n  second  \n")

        assert _load_documents(str(dataset)) == ["first", "second"]


class TestResolveText:
    def test_should_use_explicit_text_when_provided(self) -> None:
        args = EncodeImageArgs(text="hello world")

        assert _resolve_text(args) == "hello world"

    @patch(f"{MODULE}._load_documents")
    def test_should_load_indexed_document_when_text_absent(self, mock_load_documents: Mock) -> None:
        mock_load_documents.return_value = ["alpha", "beta", "gamma"]
        args = EncodeImageArgs(text="", index=1)

        assert _resolve_text(args) == "beta"


class TestBuildEncodeUseCase:
    @patch(f"{MODULE}.EncodeDocumentUseCase")
    @patch(f"{MODULE}.QuantizedColorMapper")
    @patch(f"{MODULE}.load_codebook")
    @patch(f"{MODULE}.PyTorchColorMapper")
    def test_should_return_use_case_when_codebook_exists(
        self,
        _mock_mapper_class: Mock,
        mock_load_codebook: Mock,
        _mock_quantized_class: Mock,
        mock_encode_class: Mock,
    ) -> None:
        mock_load_codebook.return_value = Mock()

        use_case = _build_encode_use_case(Mock(), "model.pth", "codebook_4096")

        assert use_case is mock_encode_class.return_value


class TestEncodeImageMain:
    def test_should_render_the_embedded_text_with_the_requested_layout_when_encoding(self) -> None:
        patched = _run_encode_image_main(EncodeImageArgs(index=3, layout="signature", output_path="page.png", dpi=150))

        patched.adapter_class.return_value.encode_document_sentences.assert_called_once_with("a document")
        patched.use_case_class.return_value.execute.assert_called_once_with(
            SENTENCE_EMBEDDINGS, document_id="encoded_3", layout="signature", output_path="page.png", dpi=150
        )

    def test_should_encode_with_the_named_model_and_codebook_when_both_are_given(self) -> None:
        patched = _run_encode_image_main(
            EncodeImageArgs(config="custom.yaml", model_path="model.pth", codebook_name="codebook_64")
        )

        patched.build_use_case.assert_called_once_with(
            patched.config_class.from_yaml.return_value, "model.pth", "codebook_64"
        )
        patched.use_case_class.assert_called_once_with(
            patched.build_use_case.return_value, patched.renderer_class.return_value
        )
