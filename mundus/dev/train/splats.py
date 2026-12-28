"""The splats a fit starts from."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mundus.dev.train import constants

if TYPE_CHECKING:
    from fornax.training import DefaultStrategy


def create_splats(
    positions: torch.Tensor,
    colors: torch.Tensor,
    normals: torch.Tensor,
    *,
    sh_degree: int = constants.FORNAX_SH_DEGREE,
    init_opacity: float = 0.1,
    init_scale: float = 1.0,
    flat_ratio: float = 0.1,
) -> torch.nn.ParameterDict:
    """Make flat splats at some points, facing their normals, as large as the space between them."""
    from fornax.training.splats import rgb_to_sh

    count = len(positions)
    scales = torch.log(neighbour_spacing(positions) * init_scale).unsqueeze(-1).repeat(1, 3)
    quats = torch.rand((count, 4), device=positions.device)
    valid = normals.norm(dim=-1) > 0.5
    if bool(valid.any()):
        oriented = torch.nn.functional.normalize(normals[valid], dim=-1)
        w = (1.0 + oriented[:, 2]).clamp(min=0.0)
        quat = torch.stack([w, -oriented[:, 1], oriented[:, 0], torch.zeros_like(w)], dim=-1)
        quat[oriented[:, 2] < -0.999] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=positions.device)
        quats[valid] = torch.nn.functional.normalize(quat, dim=-1)
        scales[valid, 2] += math.log(flat_ratio)
    bands = (sh_degree + 1) ** 2
    sh = torch.zeros((count, bands, 3), device=positions.device)
    sh[:, 0, :] = rgb_to_sh(colors)
    return torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(positions.clone()),
            "scales": torch.nn.Parameter(scales),
            "quats": torch.nn.Parameter(quats),
            "opacities": torch.nn.Parameter(torch.logit(torch.full((count,), init_opacity, device=positions.device))),
            "sh0": torch.nn.Parameter(sh[:, :1, :].clone()),
            "shN": torch.nn.Parameter(sh[:, 1:, :].clone()),
        }
    )


def neighbour_spacing(positions: torch.Tensor) -> torch.Tensor:
    """Return the mean distance of each point to its nearest neighbours."""
    from fornax.training import knn

    if not positions.is_cuda:
        return _spacing(knn(positions, 4, backend="scipy"))
    try:
        neighbours = knn(positions, 4, backend="triton")
    except torch.OutOfMemoryError:
        neighbours = None
    if neighbours is None:
        torch.cuda.empty_cache()
        neighbours = knn(positions, 4, backend="scipy")
    return _spacing(neighbours)


def default_strategy(max_steps: int) -> DefaultStrategy:
    """Return how splats are added and removed during a fit of this length."""
    from fornax.training import DefaultStrategy

    inv_factor = 30000 / max_steps
    return DefaultStrategy(
        refine_every=max(1, int(100 * inv_factor)),
        refine_start_iter=max(1, int(500 * inv_factor)),
        refine_stop_iter=int(15000 * inv_factor),
        reset_every=int(3000 * inv_factor),
        verbose=False,
    )


def _spacing(neighbours: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((neighbours[:, 1:] ** 2).mean(dim=-1))
