import logging
from typing import Set
from unittest.mock import Mock, create_autospec

import pytest

from colors_of_meaning.application.use_case.encode_text_to_image_use_case import (
    EncodeTextToImageUseCase,
)
from colors_of_meaning.domain.service.data_image_codec import DataImageCodec

AUDIT_MESSAGE = "Encoded text to a lossless A4 data image"
FORMATTER_ATTRIBUTES = {"message", "asctime"}
STANDARD_RECORD_ATTRIBUTES = set(vars(logging.makeLogRecord({}))) | FORMATTER_ATTRIBUTES


def _audit_event_fields(caplog: pytest.LogCaptureFixture) -> Set[str]:
    codec = create_autospec(DataImageCodec, instance=True)
    codec.encode.return_value = ["/out/page_p01.png", "/out/page_p02.png"]
    with caplog.at_level(logging.INFO, logger="colors_of_meaning.application.use_case.encode_text_to_image_use_case"):
        EncodeTextToImageUseCase(codec).execute("hello world", "/out/page.png", 300)
    audit_record = next(record for record in caplog.records if record.getMessage() == AUDIT_MESSAGE)
    return set(vars(audit_record)) - STANDARD_RECORD_ATTRIBUTES


class TestEncodeTextToImageUseCase:
    def test_should_delegate_encoding_to_the_codec(self) -> None:
        codec = Mock()
        codec.encode.return_value = ["/out/page.png"]
        use_case = EncodeTextToImageUseCase(codec)

        use_case.execute("hello world", "/out/page.png", 300)

        codec.encode.assert_called_once_with("hello world", "/out/page.png", 300)

    def test_should_return_the_written_page_paths(self) -> None:
        codec = Mock()
        codec.encode.return_value = ["/out/page_p01.png", "/out/page_p02.png"]
        use_case = EncodeTextToImageUseCase(codec)

        result = use_case.execute("hello", "/out/page.png", 300)

        assert result == ["/out/page_p01.png", "/out/page_p02.png"]

    def test_should_log_only_what_the_codec_port_declares_when_text_is_encoded(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        assert _audit_event_fields(caplog) == {
            "correlation_id",
            "chars",
            "compressed_bytes",
            "pages",
            "dpi",
            "output_paths",
        }
