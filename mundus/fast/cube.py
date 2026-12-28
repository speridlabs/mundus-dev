"""The panorama's geometry read on the six faces of a cube, where samples are evenly spread."""

import math
from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from mundus.fast.sky import complete_distance
from mundus.types.geometry import Geometry

TAN: Final = 1.02041


@dataclass(frozen=True, slots=True)
class Cube:
    """Rays, distances, colours and sky on the six faces."""

    rays: Tensor
    radius: Tensor
    rgb: Tensor
    sky: Tensor

    @property
    def face(self) -> int:
        """Side of a face, in samples."""
        return self.radius.shape[1]

    @property
    def texel(self) -> float:
        """Width of a sample at distance one."""
        return 2 * TAN / self.face


def sample_cube(geometry: Geometry, budget: int) -> Cube:
    """Read a geometry on a cube with about `budget` samples."""
    rays = cube_rays(math.ceil(math.sqrt(budget / 6)), geometry.distance.device)
    longitude = torch.atan2(rays[..., 0], rays[..., 2])
    col = (0.5 + longitude / math.tau).remainder(1) * geometry.width
    row = (-rays[..., 1]).clamp(-1, 1).acos() * (geometry.height / math.pi)
    nearest = row.long().clamp_max(geometry.height - 1), col.long().remainder(geometry.width)
    radius = complete_distance(geometry)[nearest]
    return Cube(rays, radius, _bilinear(geometry.rgb.float(), row, col), geometry.sky_mask[nearest])


def cube_rays(face: int, device: torch.device) -> Tensor:
    """Return the unit ray of each sample; the faces overlap a little."""
    centers = (torch.arange(face, device=device, dtype=torch.float32) - (face - 1) / 2) * (2 * TAN / face)
    vertical, horizontal = torch.meshgrid(centers, centers, indexing="ij")
    local = F.normalize(torch.stack([horizontal, vertical, torch.ones_like(vertical)], -1), dim=-1)
    right, down, front = local.unbind(-1)
    return torch.stack(
        [
            local,
            torch.stack([front, down, -right], -1),
            torch.stack([-right, down, -front], -1),
            torch.stack([-front, down, right], -1),
            torch.stack([right, -front, down], -1),
            torch.stack([right, front, -down], -1),
        ]
    )


def surface_indices(face: int, count: int, device: torch.device) -> Tensor:
    """Choose `count` samples, dropping them evenly along the borders of the faces, where they overlap."""
    total = 6 * face**2
    surplus = total - count
    if not surplus:
        return torch.arange(total, device=device)
    keep = torch.ones(total, device=device, dtype=torch.bool)
    depth = 0
    while surplus:
        side = face - 2 * depth - 1
        length = 24 * side
        removed = min(length, surplus)
        positions = (2 * torch.arange(removed, device=device) + 1) * length // (2 * removed)
        block = positions // (4 * side)
        offset = torch.arange(side, device=device) + depth
        end = face - depth - 1
        perimeter = torch.cat(
            [
                depth * face + offset,
                offset * face + end,
                end * face + face - 1 - offset,
                (face - 1 - offset) * face + depth,
            ]
        )
        keep[block * face**2 + perimeter[positions % (4 * side)]] = False
        surplus -= removed
        depth += 1
    return keep.nonzero().flatten()


def _bilinear(rgb: Tensor, row: Tensor, col: Tensor) -> Tensor:
    height, width = rgb.shape[:2]
    vertical = (row - 0.5).clamp(0, height - 1)
    horizontal = col - 0.5
    top = vertical.long()
    bottom = (top + 1).clamp_max(height - 1)
    left = horizontal.floor().long()
    right = (left + 1) % width
    weight = (horizontal - left).unsqueeze(-1)
    upper = torch.lerp(rgb[top, left], rgb[top, right], weight)
    lower = torch.lerp(rgb[bottom, left], rgb[bottom, right], weight)
    return torch.lerp(upper, lower, (vertical - top).unsqueeze(-1))
