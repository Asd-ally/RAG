"""Structured logging for RAG pipeline observability."""

import logging
import time
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger("lyric")

_PIPELINE_LOG = logging.getLogger("lyric.pipeline")


def setup(level: int = logging.INFO) -> None:
    """Configure root lyric logger with a console handler."""
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(name)s] %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    ))
    for name in ("lyric", "lyric.pipeline", "lyric.retrieve"):
        lg = logging.getLogger(name)
        lg.setLevel(level)
        lg.handlers = [handler]
        lg.propagate = False


@contextmanager
def step(name: str, **fields: Any):
    """Log pipeline step latency and key metrics."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        extras = " ".join(f"{k}={v}" for k, v in fields.items())
        _PIPELINE_LOG.info("%s %.2fs %s", name, elapsed, extras)


def pipeline_info(msg: str, **fields: Any) -> None:
    extras = " ".join(f"{k}={v}" for k, v in fields.items())
    _PIPELINE_LOG.info("%s %s", msg, extras)


def retrieve_info(msg: str, **fields: Any) -> None:
    logging.getLogger("lyric.retrieve").info("%s %s", msg,
        " ".join(f"{k}={v}" for k, v in fields.items()))
