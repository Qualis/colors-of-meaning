import pickle  # nosec B403
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Mapping, Sequence, Tuple, Union

from colors_of_meaning.domain.model.color_codebook import ColorCodebook
from colors_of_meaning.domain.model.colored_document import ColoredDocument
from colors_of_meaning.infrastructure.persistence.file_color_codebook_repository import (
    FileColorCodebookRepository,
    codebook_file_path,
)
from colors_of_meaning.shared.configuration import DEFAULT_CODEBOOK_BASE_PATH

CODEBOOK_SPEC_FORMS = "label=grid:<bins per axis>, label=learned:<palette size> or label=<artifact name>"
MINIMUM_GRID_BINS_PER_DIMENSION = 2
MINIMUM_LEARNED_PALETTE_SIZE = 2


@dataclass(frozen=True)
class GridCodebookSpec:
    label: str
    bins_per_dimension: int

    def __post_init__(self) -> None:
        if self.bins_per_dimension < MINIMUM_GRID_BINS_PER_DIMENSION:
            raise ValueError(
                f"Codebook {self.label}: a grid needs at least {MINIMUM_GRID_BINS_PER_DIMENSION} bins per axis, "
                f"got {self.bins_per_dimension}"
            )


@dataclass(frozen=True)
class LearnedCodebookSpec:
    label: str
    palette_size: int

    def __post_init__(self) -> None:
        if self.palette_size < MINIMUM_LEARNED_PALETTE_SIZE:
            raise ValueError(
                f"Codebook {self.label}: a learned palette needs at least {MINIMUM_LEARNED_PALETTE_SIZE} colours, "
                f"got {self.palette_size}"
            )


@dataclass(frozen=True)
class ArtifactCodebookSpec:
    label: str
    codebook_name: str


CodebookSpec = Union[GridCodebookSpec, LearnedCodebookSpec, ArtifactCodebookSpec]

_SIZED_CODEBOOK_SPECS: Mapping[str, Callable[[str, int], CodebookSpec]] = {
    "grid": GridCodebookSpec,
    "learned": LearnedCodebookSpec,
}


def load_codebook(codebook_name: str) -> ColorCodebook:
    codebook = FileColorCodebookRepository().load(codebook_name)
    if codebook is None:
        raise FileNotFoundError(f"Codebook not found: {codebook_name}")
    return codebook


def codebook_artifact_exists(codebook_name: str) -> bool:
    return codebook_file_path(Path(DEFAULT_CODEBOOK_BASE_PATH), codebook_name).is_file()


def _labelled_source(text: str) -> Tuple[str, str]:
    label, separator, source = text.partition("=")
    if not (separator and label and source):
        raise ValueError(f"Codebook spec must be {CODEBOOK_SPEC_FORMS}, got {text!r}")
    return label, source


def _spec_size(size: str, text: str) -> int:
    if not size.isdecimal():
        raise ValueError(f"Codebook size must be a whole number in {text!r}")
    return int(size)


def _sized_spec(label: str, kind: str, size: str, text: str) -> CodebookSpec:
    if kind not in _SIZED_CODEBOOK_SPECS:
        raise ValueError(f"Unknown codebook source {kind!r} in {text!r}: expected {CODEBOOK_SPEC_FORMS}")
    return _SIZED_CODEBOOK_SPECS[kind](label, _spec_size(size, text))


def parse_codebook_spec(text: str) -> CodebookSpec:
    label, source = _labelled_source(text)
    kind, separator, size = source.partition(":")
    if not separator:
        return ArtifactCodebookSpec(label=label, codebook_name=source)
    return _sized_spec(label, kind, size, text)


def _reject_repeated_labels(specs: Sequence[CodebookSpec]) -> None:
    labels = [spec.label for spec in specs]
    repeated = sorted({label for label in labels if labels.count(label) > 1})
    if repeated:
        raise ValueError(f"Codebook labels must be unique; repeated: {', '.join(repeated)}")


def _missing_artifact_names(specs: Sequence[CodebookSpec]) -> List[str]:
    return [
        spec.codebook_name
        for spec in specs
        if isinstance(spec, ArtifactCodebookSpec) and not codebook_artifact_exists(spec.codebook_name)
    ]


def _reject_missing_artifacts(specs: Sequence[CodebookSpec]) -> None:
    missing = _missing_artifact_names(specs)
    if missing:
        raise FileNotFoundError(f"Codebook not found: {', '.join(missing)}")


def parse_codebook_specs(texts: Sequence[str]) -> List[CodebookSpec]:
    specs = [parse_codebook_spec(text) for text in texts]
    _reject_repeated_labels(specs)
    _reject_missing_artifacts(specs)
    return specs


def build_codebook(spec: CodebookSpec, fit_learned_palette: Callable[[int], ColorCodebook]) -> ColorCodebook:
    if isinstance(spec, GridCodebookSpec):
        return ColorCodebook.create_uniform_grid(bins_per_dimension=spec.bins_per_dimension)
    if isinstance(spec, LearnedCodebookSpec):
        return fit_learned_palette(spec.palette_size)
    return load_codebook(spec.codebook_name)


def load_text_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as text_file:
        return [line.strip() for line in text_file if line.strip()]


def load_encoded_documents(path: str) -> List[ColoredDocument]:
    with open(path, "rb") as encoded_file:
        documents: List[ColoredDocument] = pickle.load(encoded_file)  # nosec B301  # nosemgrep
    return documents
