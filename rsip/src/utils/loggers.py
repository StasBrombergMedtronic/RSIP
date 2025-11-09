from typing import Optional
import logging
from pathlib import Path
from time import perf_counter
from datetime import timedelta
from contextlib import contextmanager

from useful_types import StrPath
from rich.logging import RichHandler


def set_logger(filename: Optional[StrPath] = None, logging_level: int = logging.INFO) -> None:
    handlers = [RichHandler(rich_tracebacks=True)]

    if filename is not None:
        Path(filename).parent.mkdir(exist_ok=True, parents=True)
        handlers.append(logging.FileHandler(filename, mode='w'))

    logging.basicConfig(level=logging_level, format="%(message)s", handlers=handlers, force=True)


@contextmanager
def log_duration(operation: str):
    start = perf_counter()

    yield

    delta = perf_counter() - start
    logging.info('Finished %s. Elapsed time: %s', operation, timedelta(seconds=delta))
