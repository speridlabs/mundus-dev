"""Bringing a wide panorama down to the size a world is worked at. A panorama is never enlarged."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import torch.nn.functional as F  # noqa: N812  the name PyTorch's documentation uses

if TYPE_CHECKING:
    from torch import Tensor

    from mundus.types.panorama import Panorama, Resolution

type Reduction = Literal["bilinear", "area"]
"""How pixels are combined: ``"area"`` averages them all, ``"bilinear"`` reads the nearest ones."""


def reduce(panorama: Panorama, target: Resolution, mode: Reduction = "area") -> Panorama:
    """Reduce a panorama to a size.

    Args:
        panorama: The panorama.
        target: The size to bring it to.
        mode: How its pixels are combined.

    Returns:
        The panorama at that size, or the same object when it is not larger.

    Example:
        >>> import torch
        >>> from mundus import Panorama, Resolution
        >>> reduce(Panorama(torch.zeros(1024, 2048, 3)), Resolution(4096)).width
        2048
    """
    if panorama.width <= target.width:
        return panorama
    return replace(panorama, rgb=_interpolate(panorama.rgb, target.size, mode))


def _interpolate(rgb: Tensor, size: tuple[int, int], mode: Reduction) -> Tensor:
    corners = None if mode == "area" else False
    reduced = F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=size, mode=mode, align_corners=corners)
    return reduced.squeeze(0).permute(1, 2, 0).clamp(0, 1)
