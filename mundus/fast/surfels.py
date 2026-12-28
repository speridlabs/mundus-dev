"""Flat splats on the surfaces of a cube of samples."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from mundus.fast.cube import Cube

EIGH_BATCH = 8192


@dataclass(frozen=True, slots=True)
class Surfels:
    """Splats before they are packed, with the depth step beside each."""

    means: Tensor
    scales: Tensor
    quats: Tensor
    opacity: Tensor
    rgb: Tensor
    jump: Tensor


def surfels(cube: Cube) -> Surfels:
    """Return a disc for each sample, as wide as the space it covers and lying on its surface.

    Beside a depth step the disc grows along the ray and turns more transparent.
    """
    points = cube.rays * cube.radius[..., None]
    logs = cube.radius.log()
    horizontal, jump_u = _tangent(cube, points, logs, 2)
    vertical, jump_v = _tangent(cube, points, logs, 1)
    jump = torch.maximum(jump_u, jump_v)
    normal = F.normalize(torch.linalg.cross(horizontal, vertical), dim=-1)
    normal = torch.where((normal * cube.rays).sum(-1, keepdim=True) > 0, -normal, normal)
    first = F.normalize(horizontal, dim=-1)
    second = torch.linalg.cross(normal, first)
    axes = torch.stack([first, second, normal], -1).view(-1, 3, 3)

    foot = cube.radius * cube.texel
    cap = (6 - 10 * jump).clamp(2, 5).masked_fill(cube.sky, torch.inf) * foot
    width = (0.8 * horizontal.norm(dim=-1)).clamp(0.3 * foot, cap)
    height = (0.8 * (vertical * second).sum(-1).abs()).clamp(0.3 * foot, cap)
    scales = torch.stack([width, height, 1e-4 * cube.radius], -1).view(-1, 3)
    opacity = torch.where(cube.sky, 0.95, 1.0).flatten()

    indices = ((jump > 0.01) & ~cube.sky).flatten().nonzero().flatten()
    for batch in indices.split(EIGH_BATCH):
        if not batch.numel():
            break
        needle = (0.5 + 10 * jump.flatten()[batch].pow(0.6)).clamp_max(5)
        radial = cube.rays.view(-1, 3)[batch] * (needle * foot.flatten()[batch])[:, None]
        axes[batch], scales[batch] = _add_radial(axes[batch], scales[batch], radial)
        opacity[batch] = 1 / (1 + (needle / 5).pow(1.5))
    return Surfels(points.view(-1, 3), scales, quaternion(axes), opacity, cube.rgb.reshape(-1, 3), jump)


def quaternion(axes: Tensor) -> Tensor:
    """Return the unit quaternions (w, x, y, z) of rotation matrices."""
    xx, xy, xz, yx, yy, yz, zx, zy, zz = axes.flatten(1).unbind(-1)
    real = 1 + xx + yy + zz
    first = 1 + xx - yy - zz
    second = 1 - xx + yy - zz
    third = 1 - xx - yy + zz
    pivot = torch.stack([real, first, second, third], -1).argmax(-1)
    candidates = torch.stack(
        [
            torch.stack([real, zy - yz, xz - zx, yx - xy], -1),
            torch.stack([zy - yz, first, xy + yx, xz + zx], -1),
            torch.stack([xz - zx, xy + yx, second, yz + zy], -1),
            torch.stack([yx - xy, xz + zx, yz + zy, third], -1),
        ],
        1,
    )
    return F.normalize(candidates[torch.arange(len(axes), device=axes.device), pivot], dim=-1)


def _tangent(cube: Cube, points: Tensor, logs: Tensor, axis: int) -> tuple[Tensor, Tensor]:
    differences = points.diff(dim=axis)
    jumps = logs.diff(dim=axis).abs()
    interior = jumps.shape[axis] - 1
    backward = jumps.narrow(axis, 0, interior)
    forward = jumps.narrow(axis, 1, interior)
    sky = cube.sky
    before = sky.narrow(axis, 0, interior)
    after = sky.narrow(axis, 2, interior)
    one_sided = sky.narrow(axis, 1, interior) & (before ^ after)
    use_forward = torch.where(one_sided, after, forward <= backward)
    middle = torch.where(
        use_forward[..., None],
        differences.narrow(axis, 1, interior),
        differences.narrow(axis, 0, interior),
    )
    tangent = torch.cat([differences.narrow(axis, 0, 1), middle, differences.narrow(axis, -1, 1)], axis)
    jump = torch.cat([jumps.narrow(axis, 0, 1), torch.maximum(backward, forward), jumps.narrow(axis, -1, 1)], axis)
    supported = torch.cat([sky.narrow(axis, 1, 1), before | after, sky.narrow(axis, -2, 1)], axis)
    rays = cube.rays.diff(dim=axis)
    same_depth = torch.cat([rays, rays.narrow(axis, -1, 1)], axis) * cube.radius[..., None]
    return torch.where((sky & ~supported)[..., None], same_depth, tangent), jump


def _add_radial(axes: Tensor, scales: Tensor, radial: Tensor) -> tuple[Tensor, Tensor]:
    basis = torch.cat([axes * scales[:, None], radial[:, :, None]], dim=-1)
    eigenvalues, vectors = torch.linalg.eigh(basis @ basis.mT)
    vectors[:, :, 0] = torch.linalg.cross(vectors[:, :, 1], vectors[:, :, 2])
    return vectors, eigenvalues.clamp_min(1e-16).sqrt()
