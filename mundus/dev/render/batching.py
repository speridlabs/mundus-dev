"""Batches as large as the card allows."""

from collections.abc import Callable

import torch

from mundus import memory

MAX_BATCH = 16
VRAM_FRACTION = 0.6
MIN_SAMPLE_BYTES = 64 << 20


def run_microbatched(
    count: int,
    batch_size: int | None,
    step: Callable[[int, int], None],
    limit: int = MAX_BATCH,
) -> int:
    """Run a step over `count` items, measuring how many fit at once and halving the batch when memory runs out."""
    start = 0
    if batch_size is None:
        batch_size = _probe_batch_size(step, limit)
        start = 1
    while start < count:
        end = min(count, start + batch_size)
        try:
            step(start, end)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            continue
        start = end
    return batch_size


def _probe_batch_size(step: Callable[[int, int], None], limit: int) -> int:
    torch.cuda.synchronize()
    live_before = torch.cuda.memory_allocated()
    total_before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
    step(0, 1)
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_stats()["allocated_bytes.all.allocated"] - total_before
    peak_growth = torch.cuda.max_memory_allocated() - live_before
    per_sample = max(MIN_SAMPLE_BYTES, min(allocated, peak_growth))
    return int(max(1, min(limit, (memory.room() * VRAM_FRACTION) // per_sample)))
