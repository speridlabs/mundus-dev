import io
import logging
import sys

import iris360.progress
import pytest

from mundus import progress

LOGS = (progress.LOG, iris360.progress.LOG)


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture
def new_process(monkeypatch: pytest.MonkeyPatch):
    """Put both loggers as a new process has them, with a terminal; called inside a test, where pytest is done."""

    def start() -> Terminal:
        screen = Terminal()
        monkeypatch.setattr(sys, "stderr", screen)
        monkeypatch.setattr(logging.getLogger(), "handlers", [])
        monkeypatch.delenv("IRIS360_QUIET", raising=False)
        for log in LOGS:
            monkeypatch.setattr(log, "handlers", [])
            monkeypatch.setattr(log, "propagate", True)
            log.setLevel(logging.NOTSET)
        return screen

    levels = [log.level for log in LOGS]
    yield start
    for log, level in zip(LOGS, levels, strict=True):
        log.setLevel(level)


def test_a_terminal_shows_the_lines_of_both_steps(new_process):
    screen = new_process()
    assert progress.show_on_terminal()
    for log in LOGS:
        log.info("a phase of %s", log.name)
    assert "a phase of mundus" in screen.getvalue()
    assert "a phase of iris360" in screen.getvalue()


def test_quiet_quiets_both_steps(new_process, monkeypatch: pytest.MonkeyPatch):
    new_process()
    monkeypatch.setenv("MUNDUS_QUIET", "1")
    assert not progress.show_on_terminal()
    assert not iris360.progress.show_on_terminal()
    assert not iris360.progress.LOG.isEnabledFor(logging.INFO)
