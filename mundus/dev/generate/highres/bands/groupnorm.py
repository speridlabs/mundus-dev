"""Group normalization with the statistics of the whole picture, applied band by band."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..errors import DifixContractError, InvalidDifixInputError
from .geometry import BandPlan

type BandSource = Callable[[int], Tensor]


@dataclass(frozen=True, slots=True)
class GroupNormStats:
    """Mean and variance of each group over the whole picture."""

    count: int
    mean: Tensor
    variance: Tensor


def compute_core_owned_stats(source: BandSource, plan: BandPlan, groups: int) -> GroupNormStats:
    """Measure the statistics from the rows each band owns, so none counts twice."""
    count = 0
    mean = moment = None
    for index, spec in enumerate(plan.bands):
        tile = source(index)
        batch, channels = tile.shape[:2]
        if channels % groups or tile.shape[-1] != plan.width:
            raise InvalidDifixInputError("Band channels or width do not match GroupNorm geometry")
        flat = spec.output.core(tile).float().reshape(batch, groups, -1)
        local_variance, local_mean = torch.var_mean(flat, dim=-1, correction=0)
        local_count = flat.shape[-1]
        local_mean = local_mean.double()
        local_moment = local_variance.double() * local_count
        del flat, tile, local_variance
        if mean is None or moment is None:
            mean, moment, count = local_mean, local_moment, local_count
            continue
        combined = count + local_count
        delta = local_mean - mean
        mean.add_(delta * (local_count / combined))
        moment.add_(local_moment + delta.square() * (count * local_count / combined))
        count = combined
    if mean is None or moment is None or not count:
        raise DifixContractError("GroupNorm has no owned elements")
    return GroupNormStats(count, mean, moment / count)


def apply_shared_group_norm(band: Tensor, layer: nn.GroupNorm, stats: GroupNormStats) -> Tensor:
    """Normalize a band with shared statistics."""
    batch, channels, height, width = band.shape
    groups = layer.num_groups
    if channels != layer.num_channels or channels % groups:
        raise InvalidDifixInputError("Band channels do not match GroupNorm")
    per_group = channels // groups
    mean = stats.mean.float().reshape(batch, groups, 1, 1, 1)
    scale = torch.rsqrt(stats.variance.float().reshape(batch, groups, 1, 1, 1) + layer.eps)

    normalized = band.to(torch.float32, copy=True)
    normalized.view(batch, groups, per_group, height, width).sub_(mean).mul_(scale)
    if layer.affine:
        normalized.mul_(layer.weight.float().view(1, -1, 1, 1)).add_(layer.bias.float().view(1, -1, 1, 1))
    return normalized.to(band.dtype)


def normalize_bands(bands: list[Tensor], plan: BandPlan, layer: nn.GroupNorm) -> Iterator[Tensor]:
    """Normalize every band as one picture, each when it is asked for.

    The statistics are measured first, over all the bands, so a band may be replaced once it was given.
    """
    if len(bands) != len(plan.bands):
        raise InvalidDifixInputError("Bands do not match the plan")
    stats = compute_core_owned_stats(bands.__getitem__, plan, layer.num_groups)
    return (apply_shared_group_norm(bands[index], layer, stats) for index in range(len(bands)))
