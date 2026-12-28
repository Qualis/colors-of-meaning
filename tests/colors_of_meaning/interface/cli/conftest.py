import pytest

from colors_of_meaning.shared.synesthetic_config import SynestheticConfig


@pytest.fixture
def experiment_config() -> SynestheticConfig:
    return SynestheticConfig()
