import logging
from typing import Iterator, List
from unittest.mock import Mock

import pytest
import torch

from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.repository.dataset_repository import DatasetRepository
from colors_of_meaning.infrastructure.observability.json_logging import PACKAGE_LOGGER_NAME


@pytest.fixture
def mock_dataset_repository() -> Mock:
    mock_repository = Mock(spec=DatasetRepository)
    return mock_repository


@pytest.fixture
def sample_evaluation_samples() -> List[EvaluationSample]:
    return [
        EvaluationSample(text="This is a train sample", label=0, split="train"),
        EvaluationSample(text="Another train sample", label=1, split="train"),
        EvaluationSample(text="This is a test sample", label=0, split="test"),
        EvaluationSample(text="Another test sample", label=1, split="test"),
    ]


@pytest.fixture
def sample_label_names() -> List[str]:
    return ["class_0", "class_1"]


@pytest.fixture
def isolated_torch_rng() -> Iterator[None]:
    with torch.random.fork_rng():
        yield


@pytest.fixture
def bare_package_logger() -> Iterator[logging.Logger]:
    package_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    saved_handlers = list(package_logger.handlers)
    saved_level = package_logger.level
    package_logger.handlers[:] = []
    package_logger.setLevel(logging.NOTSET)
    try:
        yield package_logger
    finally:
        package_logger.handlers[:] = saved_handlers
        package_logger.setLevel(saved_level)
