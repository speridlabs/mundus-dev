"""Blocks of a model that live in host memory and visit the card one at a time, each when its turn to compute comes."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial
from typing import Any

import torch
from torch import nn

from mundus import memory


def keep_in_host(blocks: Iterable[nn.Module]) -> None:
    """Leave the weights of some blocks in host memory; each block brings its own to the card while it computes.

    What a block computes does not change: its weights are the same ones, on the same card. Moving the model that holds
    the blocks no longer moves them; sending it to the meta device still drops them.

    With plenty of host memory the weights are copied where the card reads them fastest. With less they stay as they
    were read, mapped from their files: the system gives that memory back when something else needs it.

    Args:
        blocks: The blocks, in host memory. Their weights must not change after they are read.
    """
    blocks = list(blocks)
    weights = [weight for block in blocks for weight in block.parameters()]
    if memory.host_room() >= 2 * sum(weight.nbytes for weight in weights):
        for weight, host in zip(weights, memory.host_copies(weight.data for weight in weights), strict=True):
            weight.data = host
    for block in blocks:
        block.forward = partial(_visit, block, block.forward)
        block._apply = partial(_stay, block)  # type: ignore[method-assign]


def _visit(block: nn.Module, forward: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401  a block's own
    # The copies and the block's kernels run in order on one stream, so the memory they used is safe to give back here.
    device = kwargs["hidden_states"].device
    waiting = [(weight, weight.data) for weight in block.parameters()]
    try:
        for weight, host in waiting:
            weight.data = host.to(device, non_blocking=True)
        return forward(*args, **kwargs)
    finally:
        for weight, host in waiting:
            weight.data = host


def _stay(block: nn.Module, move: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> nn.Module:
    dropped = move(torch.empty(0)).is_meta
    return type(block)._apply(block, move, recurse) if dropped else block
