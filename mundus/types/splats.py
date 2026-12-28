"""The Gaussian splats of a world."""

from __future__ import annotations

import torch

from mundus.progress import LOG

Splats = torch.nn.ParameterDict
"""One row per Gaussian: ``means``, log ``scales``, ``quats`` (w, x, y, z), logit ``opacities``, ``sh0``, ``shN``."""


def splat_count(splats: Splats) -> int:
    """Return the number of Gaussians."""
    return int(splats["means"].shape[0])


@torch.no_grad()
def without_oversized(splats: Splats, limit: float) -> Splats:
    """Drop every splat whose largest scale exceeds a share of its distance from the origin.

    A splat is drawn by flattening it at its centre. When it is large for its distance and that centre is far outside
    the picture, the flattened shape covers the whole view and lies in front of nearer walls, as a haze.

    Args:
        splats: The splats of a world, with the origin where the panorama was seen from.
        limit: The largest scale a splat may have, over its distance from the origin.

    Returns:
        The same splats, or a copy without the oversized ones.

    Example:
        >>> from fornax.training.save import load_splats  # doctest: +SKIP
        >>> splats = without_oversized(load_splats("lake/world.ply"), 0.25)  # doctest: +SKIP
    """
    over = oversized(splats, limit)
    if not over.any():
        return splats
    LOG.info("%d splats too large for their distance dropped", int(over.sum()))
    return select(splats, ~over)


@torch.no_grad()
def oversized(splats: Splats, limit: float) -> torch.Tensor:
    """Say of each splat whether its largest scale exceeds a share of its distance from the origin."""
    over: torch.Tensor = splats["scales"].amax(-1).exp() > limit * splats["means"].norm(dim=-1)
    return over


def select(splats: Splats, rows: torch.Tensor) -> Splats:
    """Return a copy with some of the splats, given as one true or false for each."""
    return Splats({name: torch.nn.Parameter(all_.detach()[rows], requires_grad=False) for name, all_ in splats.items()})
