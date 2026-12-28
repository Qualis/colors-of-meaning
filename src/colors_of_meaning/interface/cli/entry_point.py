import logging
import sys
from typing import Any, Callable, Dict, Optional, Sequence, Type, TypeVar

import tyro

from colors_of_meaning.infrastructure.observability.json_logging import MAIN_LOGGER_NAME, configure_logging
from colors_of_meaning.shared.correlation_id import bind_correlation_id, current_correlation_id

ParsedArgs = TypeVar("ParsedArgs")

CLI_STARTED_EVENT = "cli_started"

logger = logging.getLogger(__name__)


def _logs_through_main_logger(main: Callable[..., None]) -> bool:
    return main.__module__ == MAIN_LOGGER_NAME


def _command_name(main: Callable[..., None]) -> str:
    module_name = main.__module__
    spec = getattr(sys.modules.get(module_name), "__spec__", None)
    qualified_name: str = module_name if spec is None else spec.name
    return qualified_name.rsplit(".", 1)[-1]


def _log_cli_started(main: Callable[..., None], parsed_args: object) -> None:
    arguments: Dict[str, Any] = dict(vars(parsed_args))
    logger.info(
        CLI_STARTED_EVENT,
        extra={
            "correlation_id": current_correlation_id(),
            "command": _command_name(main),
            "arguments": arguments,
        },
    )


def run_cli(
    main: Callable[[ParsedArgs], None],
    args_type: Type[ParsedArgs],
    args: Optional[Sequence[str]] = None,
    prog: Optional[str] = None,
) -> None:
    configure_logging(attach_main_logger=_logs_through_main_logger(main))
    bind_correlation_id()
    parsed_args = tyro.cli(args_type, args=args, prog=prog)
    _log_cli_started(main, parsed_args)
    main(parsed_args)
