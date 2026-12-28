from dataclasses import dataclass
from typing import List, Mapping, Optional, Protocol, Tuple, Type, get_args

from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository
from colors_of_meaning.infrastructure.dataset.ag_news_dataset_adapter import AGNewsDatasetAdapter
from colors_of_meaning.infrastructure.dataset.document_corpus_dataset_adapter import (
    DocumentCorpusDatasetAdapter,
)
from colors_of_meaning.infrastructure.dataset.imdb_dataset_adapter import IMDBDatasetAdapter
from colors_of_meaning.infrastructure.dataset.newsgroups_dataset_adapter import NewsgroupsDatasetAdapter
from colors_of_meaning.shared.synesthetic_config import DatasetName

DATASET_ADAPTERS: Mapping[DatasetName, Type[DatasetRepository]] = {
    "ag_news": AGNewsDatasetAdapter,
    "imdb": IMDBDatasetAdapter,
    "newsgroups": NewsgroupsDatasetAdapter,
}

DATASET_DISPLAY_NAMES: Mapping[DatasetName, str] = {
    "ag_news": "AG News",
    "imdb": "IMDB",
    "newsgroups": "20 Newsgroups",
}


class DocumentCorpus(Protocol):
    def get_samples(
        self,
        split: str,
        max_samples: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> List[EvaluationSample]:
        raise NotImplementedError

    def get_label_names(self) -> List[str]:
        raise NotImplementedError

    def get_num_classes(self) -> int:
        raise NotImplementedError

    def works_per_author(self) -> List[Tuple[str, int]]:
        raise NotImplementedError

    def test_works_per_author(self) -> List[Tuple[str, int]]:
        raise NotImplementedError


@dataclass(frozen=True)
class DocumentCorpusOptions:
    documents_dir: str
    min_paragraph_chars: int
    paragraphs_per_work: int
    split_strategy: str
    validation_fraction: float
    test_fraction: float


def dataset_name_named(name: str) -> DatasetName:
    for dataset_name in DATASET_ADAPTERS:
        if dataset_name == name:
            return dataset_name
    raise ValueError(f"Unknown dataset: {name}. Supported: {', '.join(get_args(DatasetName))}")


def create_dataset_repository(name: DatasetName) -> DatasetRepository:
    return DATASET_ADAPTERS[dataset_name_named(name)]()


def create_document_corpus(options: DocumentCorpusOptions) -> DocumentCorpusDatasetAdapter:
    return DocumentCorpusDatasetAdapter(
        documents_dir=options.documents_dir,
        min_paragraph_chars=options.min_paragraph_chars,
        paragraphs_per_work=options.paragraphs_per_work,
        split_strategy=options.split_strategy,
        validation_fraction=options.validation_fraction,
        test_fraction=options.test_fraction,
    )
