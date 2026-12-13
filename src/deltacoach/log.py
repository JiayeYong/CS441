"""Consistent logging for all CLIs: INFO for our code, WARNING for third-party libraries."""

from __future__ import annotations

import logging

_FMT = "%(asctime)s %(levelname).1s %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=logging.WARNING, format=_FMT, datefmt="%H:%M:%S")
    logger = logging.getLogger(f"deltacoach.{name}")
    logger.setLevel(logging.INFO)
    return logger
