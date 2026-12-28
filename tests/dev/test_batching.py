import pytest
import torch

from mundus.dev.render.batching import run_microbatched
from mundus.memory import GIB


@pytest.mark.parametrize(("peak_gib", "probe_gib"), [(65, 1), (61, 3)])
def test_probe_preserves_cuda_counters_and_respects_process_limit(
    monkeypatch: pytest.MonkeyPatch,
    peak_gib: int,
    probe_gib: int,
) -> None:
    allocated = 100 * GIB
    batches: list[tuple[int, int]] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 60 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 62 * GIB)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (18 * GIB, 80 * GIB))
    monkeypatch.setattr(torch.cuda.memory, "get_per_process_memory_fraction", lambda: 0.875)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: peak_gib * GIB)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda: {"allocated_bytes.all.allocated": allocated})
    for reset in ("reset_peak_memory_stats", "reset_accumulated_memory_stats"):
        monkeypatch.setattr(torch.cuda, reset, lambda: pytest.fail("Probe reset caller's CUDA counters"))

    def step(start: int, end: int) -> None:
        nonlocal allocated
        allocated += (end - start) * probe_gib * GIB
        batches.append((start, end))

    size = run_microbatched(15, None, step)

    assert size == 6
    assert batches == [(0, 1), (1, 7), (7, 13), (13, 15)]


def test_oom_halves_batch_and_retries_the_same_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    attempts: list[tuple[int, int]] = []

    def step(start: int, end: int) -> None:
        attempts.append((start, end))
        if end - start > 2:
            raise torch.OutOfMemoryError

    size = run_microbatched(5, 4, step)

    assert size == 2
    assert attempts == [(0, 4), (0, 2), (2, 4), (4, 5)]
