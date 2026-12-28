import logging
from typing import Any, Callable, Iterator, List

import numpy.typing as npt
import pytest
import torch

from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.infrastructure.observability.json_logging import PACKAGE_LOGGER_NAME

TrainingBatchSizes = Callable[[Any, npt.NDArray], List[int]]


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


def _first_linear_layer(mapper: Any) -> torch.nn.Linear:
    return next(module for module in mapper.network.modules() if isinstance(module, torch.nn.Linear))


def _train_one_epoch_recording_batch_sizes(mapper: Any, embeddings: npt.NDArray) -> List[int]:
    batch_sizes: List[int] = []
    hook = _first_linear_layer(mapper).register_forward_pre_hook(
        lambda _layer, inputs: batch_sizes.append(len(inputs[0]))
    )
    try:
        mapper.train(embeddings, epochs=1, learning_rate=0.01)
    finally:
        hook.remove()
    return batch_sizes


@pytest.fixture
def training_batch_sizes() -> TrainingBatchSizes:
    return _train_one_epoch_recording_batch_sizes
