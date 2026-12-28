"""Giving a distance to the sky and to pixels without geometry."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from mundus.errors import NoSurfaceError
from mundus.types.geometry import Geometry


def complete_distance(x: Geometry) -> Tensor:
    """Return the distances with the sky put far behind what surrounds it, and holes filled smoothly."""
    distance = x.distance.float()
    valid = x.valid & distance.isfinite() & (distance > 0)
    if valid.all():
        return distance
    if not valid.any():
        raise NoSurfaceError

    size = min(256, x.height), min(512, x.width)
    coverage = _pool(valid.float(), size)
    log_sum = _pool(torch.where(valid, distance, 1.0).log(), size)
    logs = log_sum / coverage.clamp_min(torch.finfo(torch.float32).tiny)
    known = coverage > 0
    if x.sky_mask.any():
        zenith = torch.quantile(logs[known], 0.99) + math.log(7)
        seeds = torch.where(known, logs + math.log(1.02), zenith)
        cone = _cone(seeds.minimum(zenith))
        for _ in range(3):
            cone = _blur(cone)
        cone = _cone(cone)
        sky_support = _blur(_pool(x.sky_mask.float(), size)) > 0
        logs = torch.where(sky_support, cone, logs)
        known = known | sky_support
    if not known.all():
        logs = _fill_holes(logs, known)
    completed = _resize(logs, (x.height, x.width)).exp().clamp_max(torch.finfo(torch.float32).max)
    return torch.where(valid, distance, completed)


def _cone(seeds: Tensor) -> Tensor:
    height, width = seeds.shape
    rows = torch.arange(height, device=seeds.device, dtype=seeds.dtype)
    horizontal = ((rows + 0.5) * (math.pi / height)).sin() * (2 * height / width)
    values = _meridians(seeds)
    values[0] = values[0].amin()
    values[-1] = values[-1].amin()
    for level in range((width // 2).bit_length()):
        step = 1 << level
        nearby = values.roll(step, 1).minimum(values.roll(-step, 1))
        values = values.minimum(nearby + horizontal[:, None] * (0.05 * step))

    return _meridians(values)


def _meridians(seeds: Tensor) -> Tensor:
    values = seeds
    for level in range((seeds.shape[0] - 1).bit_length()):
        step = 1 << level
        above = F.pad(values[:-step], (0, 0, step, 0), value=math.inf)
        below = F.pad(values[step:], (0, 0, 0, step), value=math.inf)
        values = values.minimum(above.minimum(below) + step * 0.05)
    return values


def _fill_holes(logs: Tensor, fixed: Tensor) -> Tensor:
    height, width = logs.shape
    if height == width == 1:
        return logs
    size = (height + 1) // 2, (width + 1) // 2
    coverage = _pool(fixed.float(), size)
    coarse = _pool(torch.where(fixed, logs, 0.0), size) / coverage.clamp_min(1e-6)
    estimate = _resize(_fill_holes(coarse, coverage > 0), (height, width))
    values = torch.where(fixed, logs, estimate)
    for _ in range(12):
        neighbors = values.roll(1, 1) + values.roll(-1, 1)
        neighbors[1:] += values[:-1]
        neighbors[:-1] += values[1:]
        neighbors[0] += values[0]
        neighbors[-1] += values[-1]
        values = torch.where(fixed, logs, neighbors * 0.25)
    return values


def _blur(values: Tensor) -> Tensor:
    horizontal = (values + values.roll(1, 1) + values.roll(-1, 1)) / 3
    vertical = torch.cat((horizontal[:1], horizontal, horizontal[-1:]))
    return (vertical[:-2] + horizontal + vertical[2:]) / 3


def _pool(values: Tensor, size: tuple[int, int]) -> Tensor:
    if values.shape == size:
        return values
    return F.adaptive_avg_pool2d(values[None], size)[0]


def _resize(values: Tensor, size: tuple[int, int]) -> Tensor:
    if values.shape == size:
        return values
    height, width = size
    columns = torch.arange(width, device=values.device, dtype=values.dtype)
    position = (columns + 0.5) * (values.shape[1] / width) - 0.5
    left = position.floor().long()
    right = (left + 1) % values.shape[1]
    wrapped = torch.lerp(values[:, left], values[:, right], position - left)
    return F.interpolate(wrapped[None, None], (height, width), mode="bilinear", align_corners=False)[0, 0]
