"""The splats of variant ``fast``."""

from dataclasses import dataclass
from math import isqrt
from typing import Final, override

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mundus.errors import InvalidRequestError
from mundus.fast.cube import Cube, sample_cube, surface_indices
from mundus.fast.surfels import quaternion, surfels
from mundus.stage import Stage
from mundus.types.geometry import Geometry
from mundus.types.splats import Splats

MIN_BUDGET: Final = 24
MAX_BUDGET: Final = 2_000_000
SH_C0: Final = 0.28209479177387814
DEFAULT_BUDGET: Final = isqrt(MAX_BUDGET) ** 2


class FastSplats(Stage[Geometry, Splats]):
    """Lays out the surfaces of a geometry as an exact number of splats.

    A few are placed in the gaps beside depth steps, so that a small move shows no slit.

    Args:
        budget: The number of splats, from 24 to 2,000,000.
    """

    def __init__(self, budget: int = DEFAULT_BUDGET) -> None:
        super().__init__()
        self.budget = budget

    @property
    def budget(self) -> int:
        """The number of splats."""
        return self._budget

    @budget.setter
    def budget(self, budget: int) -> None:
        if not isinstance(budget, int) or not MIN_BUDGET <= budget <= MAX_BUDGET:
            msg = f"the number of splats is from {MIN_BUDGET} to {MAX_BUDGET}, not {budget!r}"
            raise InvalidRequestError(msg)
        self._budget = budget

    @torch.no_grad()
    @override
    def forward(self, x: Geometry) -> Splats:
        """Lay out a geometry."""
        cube = sample_cube(x, self.budget)
        disks = surfels(cube)
        helpers = _fillers(cube, disks.jump, self.budget)
        keep = surface_indices(cube.face, self.budget - len(helpers.means), cube.radius.device)
        rgb = torch.cat([disks.rgb[keep], helpers.rgb])
        opacity = torch.cat([disks.opacity[keep], helpers.means.new_full((len(helpers.means),), 0.2)])
        return nn.ParameterDict(
            {
                "means": nn.Parameter(torch.cat([disks.means[keep], helpers.means]), requires_grad=False),
                "scales": nn.Parameter(torch.cat([disks.scales[keep], helpers.scales]).log(), requires_grad=False),
                "quats": nn.Parameter(torch.cat([disks.quats[keep], helpers.quats]), requires_grad=False),
                "opacities": nn.Parameter(opacity.logit(eps=1e-6), requires_grad=False),
                "sh0": nn.Parameter(((rgb - 0.5) / SH_C0)[:, None], requires_grad=False),
                "shN": nn.Parameter(rgb.new_empty((self.budget, 0, 3)), requires_grad=False),
            }
        )


@dataclass(frozen=True, slots=True)
class _Fillers:
    means: Tensor
    scales: Tensor
    quats: Tensor
    rgb: Tensor


def _fillers(cube: Cube, jump: Tensor, budget: int) -> _Fillers:
    candidates = ((jump > 0.05) & ~cube.sky).flatten().nonzero().flatten()
    count = min(round(0.004 * budget), len(candidates) // 2)
    if not count:
        empty = cube.radius.new_empty((0, 3))
        return _Fillers(empty, empty, cube.radius.new_empty((0, 4)), empty)

    positions = (2 * torch.arange(count, device=jump.device) + 1) * len(candidates) // (2 * count)
    selected = candidates[positions]
    neighbors = _neighbors(selected, cube.face)
    radius = cube.radius.flatten()
    current = radius[selected]
    jumps = (radius[neighbors].log() - current.log()[:, None]).abs()
    other = neighbors.gather(1, jumps.argmax(dim=1, keepdim=True)).flatten()
    gap = radius[other] - current
    color = cube.rgb.reshape(-1, 3)[torch.where(gap > 0, other, selected)]
    near_sky = F.max_pool2d(cube.sky.float(), 3, 1, 1).flatten()[selected]
    cap = torch.where(near_sky.bool(), 0.3, 2.0) * current
    bounded = gap.clamp(-cap, cap)
    midpoint = current + 0.5 * bounded
    foot = midpoint * cube.texel
    radial = torch.maximum(0.4 * bounded.abs(), 0.5 * foot)
    scales = torch.stack([radial, 4 * foot, 4 * foot], -1)
    rays = cube.rays.view(-1, 3)[selected]
    reference = F.one_hot(rays.abs().argmin(-1), num_classes=3).float()
    tangent = F.normalize(torch.linalg.cross(rays, reference), dim=-1)
    axes = torch.stack([rays, tangent, torch.linalg.cross(rays, tangent)], -1)
    return _Fillers(rays * midpoint[:, None], scales, quaternion(axes), color)


def _neighbors(indices: Tensor, face: int) -> Tensor:
    row = indices // face % face
    col = indices % face
    return torch.stack(
        [
            indices - face * (row > 0),
            indices + face * (row < face - 1),
            indices - (col > 0).long(),
            indices + (col < face - 1).long(),
        ],
        -1,
    )
