"""The base class of the stages that turn a panorama into splats."""

from __future__ import annotations

from typing import cast, override

import torch
from torch import nn


class Stage[In, Out](nn.Module):
    """A step with typed input and output that knows its device before it holds any weights.

    An empty buffer follows ``to`` and ``cuda``, so a stage can be placed first and loaded later.
    """

    def __init__(self) -> None:
        """Initialize; the stage holds no weights yet."""
        super().__init__()
        self.anchor: torch.Tensor
        self.register_buffer("anchor", torch.empty(0), persistent=False)

    @property
    def device(self) -> torch.device:
        """The device the stage is placed on."""
        return self.anchor.device

    @override
    def forward(self, x: In) -> Out:
        """Run the stage."""
        raise NotImplementedError

    @override
    def __call__(self, x: In) -> Out:
        """Run the stage, with its hooks."""
        return cast("Out", super().__call__(x))
