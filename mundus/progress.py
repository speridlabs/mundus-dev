"""What the package is doing, as log lines of the ``mundus`` logger: one per phase.

The package emits; applications choose what to show. `show` prints the lines of Mundus and of iris-360 on stderr, as
the command line and the examples do. A pipeline loaded while stderr is a terminal shows them too, unless the
application configured logging or set ``MUNDUS_QUIET=1``.

Example:
    >>> import mundus.progress
    >>> mundus.progress.show(quiet=True)  # warnings and errors only
"""

from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Final

import iris360.progress

from mundus.names import IDENTIFIER

if TYPE_CHECKING:
    from collections.abc import Iterator

LOG: Final = logging.getLogger(IDENTIFIER)
QUIET: Final = f"{IDENTIFIER.upper()}_QUIET"
"""The environment variable that keeps a terminal to warnings and errors."""


@contextmanager
def phase(message: str) -> Iterator[None]:
    """Log one line when a phase ends: the message and the seconds it took.

    Args:
        message: What the phase did, such as ``"geometry"``.

    Yields:
        Nothing; the phase runs inside the block. A phase that raises logs nothing.
    """
    started = time.perf_counter()
    yield
    LOG.info("%s (%.1f s)", message, time.perf_counter() - started)


@contextmanager
def only_errors(logger: str) -> Iterator[None]:
    """Keep a library's log to errors inside this block, for a warning that is expected and not for the user.

    Args:
        logger: The name of the library's logger.

    Yields:
        Nothing.
    """
    log = logging.getLogger(logger)
    level = log.level
    log.setLevel(logging.ERROR)
    try:
        yield
    finally:
        log.setLevel(level)


def show(*, quiet: bool = False) -> None:
    """Print the log lines of Mundus and iris-360 on stderr; for applications, not for libraries.

    Args:
        quiet: Print only warnings and errors.
    """
    for handler in [handler for handler in LOG.handlers if getattr(handler, IDENTIFIER, False)]:
        LOG.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(iris360.progress.FORMAT, datefmt="%H:%M:%S"))
    setattr(handler, IDENTIFIER, True)
    LOG.addHandler(handler)
    LOG.setLevel(logging.WARNING if quiet else logging.INFO)
    LOG.propagate = False
    iris360.progress.show(quiet=quiet)


def show_on_terminal() -> bool:
    """Show the lines when stderr is a terminal and nothing else chose what to show.

    Returns:
        Whether it began to show them.
    """
    chosen = bool(LOG.handlers or logging.getLogger().handlers) or LOG.level != logging.NOTSET
    if os.environ.get(QUIET) and iris360.progress.LOG.level == logging.NOTSET:
        iris360.progress.LOG.setLevel(logging.WARNING)  # it would show its own lines on a terminal otherwise
    if chosen or os.environ.get(QUIET) or not sys.stderr.isatty():
        return False
    show()
    return True
