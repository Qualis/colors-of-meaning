import pickle  # nosec B403
from typing import List

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.infrastructure.persistence.file_color_codebook_repository import (
    FileColorCodebookRepository,
)


def load_codebook(codebook_name: str) -> ColorCodebook:
    codebook = FileColorCodebookRepository().load(codebook_name)
    if codebook is None:
        raise FileNotFoundError(f"Codebook not found: {codebook_name}")
    return codebook


def load_text_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as text_file:
        return [line.strip() for line in text_file if line.strip()]


def load_encoded_documents(path: str) -> List[ColoredDocument]:
    with open(path, "rb") as encoded_file:
        documents: List[ColoredDocument] = pickle.load(encoded_file)  # nosec B301  # nosemgrep
    return documents
