"""Backing for the parts no view shows: dim copies of the scene behind its edges, so that small moves show no holes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn

from mundus.dev.common import MIN_OPACITY
from mundus.dev.train.shell_clone import clone_shell
from mundus.dev.train.shell_grid import SEEN, Grid, Level
from mundus.dev.train.shell_level import shell_level
from mundus.dev.train.shell_merge import MERGE_BLOCK, SUBDIVIDE, _coarsened, _merged
from mundus.dev.train.sweep import World, opacity_mask
from mundus.dev.train.sweep_path import cube_poses, walk_positions

if TYPE_CHECKING:
    from mundus.dev.train.corpus import View

__all__ = [
    "FACE_RES",
    "MERGE_BLOCK",
    "SUBDIVIDE",
    "Grid",
    "Level",
    "Sight",
    "_coarsened",
    "_merged",
    "_render",
    "disocclusion_shell",
]

FACE_RES = 512
CELL_PIXELS = 5
CELL_BUDGET = 32_000_000
REACHES = (0.95, 1.0)
DEPTH_STEP = 0.05
EDGE_REACH = 2.0
EDGE_SAMPLES = 8
QUANTILE_SAMPLES = 1_000_000
SHIFTS = ((0, 1), (0, -1), (1, 0), (-1, 0))
type Render = tuple[Tensor, Tensor, Tensor]


@dataclass(frozen=True, slots=True)
class Sight:
    """What the finished walk sees: its cameras, their renders, and the surfaces and depth edges in them."""

    faces: list[Tensor]
    renders: list[Render]
    K: Tensor
    surfaces: Tensor
    distances: Tensor
    edges: Tensor
    edge_colours: Tensor

    @classmethod
    def of(cls, world: World, positions: np.ndarray) -> Sight:
        """Render the scene from every position of the walk."""
        device = world.means.device
        half = FACE_RES / 2
        intrinsics = torch.tensor([[half, 0, half], [0, half, half], [0, 0, 1]], device=device, dtype=torch.float32)
        places = torch.as_tensor(positions, dtype=torch.float32, device=device)
        faces = [pose for place in places for pose in cube_poses(place)]
        renders = [_render(world, pose, intrinsics) for pose in faces]
        rays = _rays(intrinsics)
        surfaces, distances = _surfaces(faces, renders, rays)
        edges, colours = _edge_samples(faces, renders, rays)
        return cls(faces, renders, intrinsics, surfaces, distances, edges, colours)


@torch.no_grad()
def disocclusion_shell(splats: nn.ParameterDict, views: list[View]) -> tuple[nn.ParameterDict, int]:
    """Add backing splats behind the surfaces; return the splats and how many were added."""
    if not views:
        return splats, 0
    levels = _levels(World.of(splats, MIN_OPACITY), views)
    if not any(len(level.cells) for level in levels):
        return splats, 0
    keep = opacity_mask(splats, MIN_OPACITY)
    source = {key: value.detach()[keep] for key, value in splats.items()}
    parts = [clone_shell(source, level) for level in levels if len(level.cells)]
    del source, levels
    added = sum(len(part["means"]) for part in parts)
    shelled = nn.ParameterDict()
    for key, value in splats.items():
        rows = [value.detach(), *(part[key].to(value.dtype) for part in parts)]
        shelled[key] = nn.Parameter(torch.cat(rows), requires_grad=False)
    return shelled, added


def _levels(world: World, views: list[View]) -> list[Level]:
    if not len(world.means):
        return []
    sight = Sight.of(world, walk_positions(views))
    sample = sight.distances[:: max(1, len(sight.distances) // QUANTILE_SAMPLES)]
    if not len(sample):
        return []
    pixel = float(torch.quantile(sample, 0.5)) / float(sight.K[0, 0])
    levels: list[Level] = []
    for reach in REACHES:
        near = sight.surfaces[sight.distances <= torch.quantile(sample, reach)]
        extent = (near.amax(dim=0) - near.amin(dim=0)).prod()
        grid = Grid.around(near, max(CELL_PIXELS * pixel, float(extent / CELL_BUDGET) ** (1 / 3)))
        del near
        level = shell_level(world, sight, grid)
        if levels:
            outside = ~levels[-1].grid.contains(grid.centres(level.cells))
            level = replace(
                level,
                cells=level.cells[outside],
                ground=level.ground[outside],
                background=level.background[outside],
            )
        levels.append(level)
    return levels


def _render(world: World, c2w: Tensor, intrinsics: Tensor) -> Render:
    from fornax.rendering import rasterization

    colors, alphas, _ = rasterization(
        means=world.means,
        quats=world.quats,
        scales=world.scales,
        opacities=world.opacities,
        colors=world.colors,
        viewmats=torch.linalg.inv(c2w)[None],
        Ks=intrinsics[None],
        width=FACE_RES,
        height=FACE_RES,
        packed=False,
        sh_degree=world.sh_degree,
        render_mode="RGB+ED",
    )
    return colors[0, ..., :3].clamp(0, 1), colors[0, ..., 3].contiguous(), alphas[0, ..., 0]


def _rays(intrinsics: Tensor) -> Tensor:
    axis = torch.arange(FACE_RES, device=intrinsics.device)
    rows, cols = torch.meshgrid(axis, axis, indexing="ij")
    right = (cols + 0.5 - intrinsics[0, 2]) / intrinsics[0, 0]
    down = (rows + 0.5 - intrinsics[1, 2]) / intrinsics[1, 1]
    return torch.stack([right, down, torch.ones_like(right)], -1)


def _surfaces(faces: list[Tensor], renders: list[Render], rays: Tensor) -> tuple[Tensor, Tensor]:
    points, distances = [], []
    for pose, (_, depth, alpha) in zip(faces, renders, strict=True):
        hit = (alpha > SEEN) & (depth > 0) & torch.isfinite(depth)
        points.append(pose[:3, 3] + (rays[hit] * depth[hit][:, None]) @ pose[:3, :3].T)
        distances.append(depth[hit] * rays[hit].norm(dim=-1))
    return torch.cat(points), torch.cat(distances)


def _beyond(image: Tensor, shift: tuple[int, int]) -> Tensor:
    return torch.roll(image, (-shift[0], -shift[1]), (0, 1))


def _edge_samples(faces: list[Tensor], renders: list[Render], rays: Tensor) -> tuple[Tensor, Tensor]:
    steps = (torch.arange(EDGE_SAMPLES, device=rays.device) + 0.5) / EDGE_SAMPLES
    points, colours = [], []
    for pose, (rgb, depth, alpha) in zip(faces, renders, strict=True):
        valid = (alpha > SEEN) & (depth > 0) & torch.isfinite(depth)
        log_depth = torch.where(valid, depth.clamp_min(1e-6).log(), torch.zeros_like(depth))
        for shift in SHIFTS:
            edge = valid & _beyond(valid, shift) & (_beyond(log_depth, shift) - log_depth > DEPTH_STEP)
            edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = False
            row, col = torch.nonzero(edge, as_tuple=True)
            near = depth[row, col]
            far = torch.minimum(_beyond(depth, shift)[row, col], near * (1 + EDGE_REACH))
            along = near[:, None] + steps[None] * (far - near)[:, None]
            local = rays[row, col][:, None] * along[..., None]
            points.append((pose[:3, 3] + local @ pose[:3, :3].T).reshape(-1, 3))
            colours.append(_beyond(rgb, shift)[row, col].repeat_interleave(EDGE_SAMPLES, dim=0))
    return torch.cat(points), torch.cat(colours)
