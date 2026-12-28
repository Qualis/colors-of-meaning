from pathlib import Path
from typing import Dict, get_args
from unittest.mock import Mock, patch

import pytest

from colors_of_meaning.infrastructure.dataset.ag_news_dataset_adapter import AGNewsDatasetAdapter
from colors_of_meaning.infrastructure.dataset.dataset_registry import (
    DATASET_ADAPTERS,
    DATASET_DISPLAY_NAMES,
    DocumentCorpusOptions,
    create_dataset_repository,
    create_document_corpus,
    dataset_name_named,
)
from colors_of_meaning.infrastructure.dataset.imdb_dataset_adapter import IMDBDatasetAdapter
from colors_of_meaning.infrastructure.dataset.newsgroups_dataset_adapter import NewsgroupsDatasetAdapter
from colors_of_meaning.shared.synesthetic_config import DatasetName

REGISTRY = "colors_of_meaning.infrastructure.dataset.dataset_registry"
UNKNOWN_DATASET_MESSAGE = "Unknown dataset: documents. Supported: ag_news, imdb, newsgroups"
CORPUS_OPTIONS = DocumentCorpusOptions(
    documents_dir="corpus",
    min_paragraph_chars=120,
    paragraphs_per_work=300,
    split_strategy="paragraph",
    validation_fraction=0.25,
    test_fraction=0.15,
)


def _recording_adapters() -> Dict[str, Mock]:
    return {name: Mock(return_value=f"{name} repository") for name in get_args(DatasetName)}


def _constructed(adapters: Dict[str, Mock]) -> list:
    return [name for name, adapter in adapters.items() if adapter.call_count]


def _write_work(root: Path, author: str, work: str) -> None:
    author_dir = root / author
    author_dir.mkdir(parents=True, exist_ok=True)
    paragraphs = [f"{author} {work} paragraph {index} has enough words" for index in range(4)]
    (author_dir / f"{work}.txt").write_text("\n\n".join(paragraphs), encoding="utf-8")


class TestDatasetAdapters:
    def test_should_map_each_dataset_name_to_its_adapter_class(self) -> None:
        assert DATASET_ADAPTERS == {
            "ag_news": AGNewsDatasetAdapter,
            "imdb": IMDBDatasetAdapter,
            "newsgroups": NewsgroupsDatasetAdapter,
        }

    def test_should_hold_classes_rather_than_built_repositories(self) -> None:
        assert all(isinstance(adapter, type) for adapter in DATASET_ADAPTERS.values())

    def test_should_cover_the_dataset_vocabulary_in_order(self) -> None:
        assert tuple(DATASET_ADAPTERS) == get_args(DatasetName)

    def test_should_name_each_dataset_as_the_interpretability_report_does(self) -> None:
        assert DATASET_DISPLAY_NAMES == {"ag_news": "AG News", "imdb": "IMDB", "newsgroups": "20 Newsgroups"}


class TestCreateDatasetRepository:
    def test_should_instantiate_only_the_adapter_asked_for(self) -> None:
        adapters = _recording_adapters()

        with patch.dict(DATASET_ADAPTERS, adapters):
            create_dataset_repository("imdb")

        assert _constructed(adapters) == ["imdb"]

    def test_should_return_the_repository_its_adapter_built(self) -> None:
        with patch.dict(DATASET_ADAPTERS, _recording_adapters()):
            repository = create_dataset_repository("newsgroups")

        assert repository == "newsgroups repository"

    def test_should_build_the_real_adapter_when_asked_for_ag_news(self) -> None:
        assert isinstance(create_dataset_repository("ag_news"), AGNewsDatasetAdapter)

    def test_should_name_the_supported_datasets_when_the_dataset_is_unknown(self) -> None:
        with pytest.raises(ValueError) as raised:
            create_dataset_repository("documents")  # type: ignore[arg-type]

        assert str(raised.value) == UNKNOWN_DATASET_MESSAGE


class TestDatasetNameNamed:
    @pytest.mark.parametrize("name", get_args(DatasetName))
    def test_should_return_the_vocabulary_name_when_the_name_is_known(self, name: str) -> None:
        assert dataset_name_named(name) == name

    def test_should_name_the_supported_datasets_when_the_name_is_unknown(self) -> None:
        with pytest.raises(ValueError) as raised:
            dataset_name_named("documents")

        assert str(raised.value) == UNKNOWN_DATASET_MESSAGE


class TestCreateDocumentCorpus:
    def test_should_pass_all_six_options_to_the_document_corpus_adapter(self) -> None:
        with patch(f"{REGISTRY}.DocumentCorpusDatasetAdapter") as adapter:
            create_document_corpus(CORPUS_OPTIONS)

        adapter.assert_called_once_with(
            documents_dir="corpus",
            min_paragraph_chars=120,
            paragraphs_per_work=300,
            split_strategy="paragraph",
            validation_fraction=0.25,
            test_fraction=0.15,
        )

    def test_should_label_the_paragraphs_by_author_when_building_a_corpus_from_a_directory(
        self, tmp_path: Path
    ) -> None:
        for author in ("alpha", "beta"):
            _write_work(tmp_path, author, "only_work")
        options = DocumentCorpusOptions(
            documents_dir=str(tmp_path),
            min_paragraph_chars=10,
            paragraphs_per_work=4,
            split_strategy="paragraph",
            validation_fraction=0.25,
            test_fraction=0.25,
        )

        assert create_document_corpus(options).get_label_names() == ["alpha", "beta"]
