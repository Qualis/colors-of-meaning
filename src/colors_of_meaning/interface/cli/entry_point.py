from typing import Callable, Type, TypeVar

import tyro

from colors_of_meaning.infrastructure.observability.json_logging import configure_logging
from colors_of_meaning.shared.correlation_id import bind_correlation_id

ParsedArgs = TypeVar("ParsedArgs")


def run_cli(main: Callable[[ParsedArgs], None], args_type: Type[ParsedArgs]) -> None:
    configure_logging()
    bind_correlation_id()
    main(tyro.cli(args_type))
