import math

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from mundus.dev.train import reach, shell
from mundus.dev.train.corpus import View
from mundus.dev.train.shell import MERGE_BLOCK, Grid, Level, _coarsened, _merged
from mundus.dev.train.shell_texture import origins
from mundus.dev.train.sweep import World

ROOM = (0.2, 0.6, 0.3)
PLATE = (0.9, 0.1, 0.1)
SH_C0 = 0.28209479177387814


def _splats(means: Tensor, scale: float, colours: Tensor) -> dict[str, Tensor]:
    count = len(means)
    return {
        "means": means,
        "scales": torch.full((count, 3), math.log(scale)),
        "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(count, 1),
        "opacities": torch.logit(torch.full((count,), 0.99)),
        "sh0": ((colours - 0.5) / SH_C0)[:, None],
        "shN": torch.zeros(count, 0, 3),
    }


def _view() -> View:
    return View("front.png", np.eye(4), np.eye(3), torch.zeros(1, 1, 3), torch.ones(1, 1))


def _level(grid: Grid, cells: Tensor) -> Level:
    height = torch.zeros(grid.shape[0], grid.shape[2])
    return Level(
        grid,
        cells,
        torch.zeros(len(cells), dtype=torch.bool),
        torch.zeros(len(cells), 3),
        torch.zeros(grid.shape, dtype=torch.bool),
        height,
        height.bool(),
    )


def test_whole_blocks_of_fillable_cells_become_one_splat() -> None:
    grid = Grid(torch.zeros(3), 1.0, (4, 4, 2))
    fillable = torch.ones(grid.shape, dtype=torch.bool)
    fillable[0, 0, 0] = False
    cells = torch.nonzero(fillable)
    colours = cells.float() / 4
    centres, sizes, merged = _merged(_level(grid, cells), colours)
    whole = sizes == MERGE_BLOCK * grid.cell / 2
    assert int(whole.sum()) == 3
    assert int((~whole).sum()) == MERGE_BLOCK**3 - 1
    block = (cells // MERGE_BLOCK == torch.tensor([1, 1, 0])).all(-1)
    target = (centres[whole] - torch.tensor([2.5, 2.5, 0.5])).norm(dim=-1).argmin()
    assert torch.allclose(merged[whole][target], colours[block].mean(0), atol=1e-6)
    assert torch.allclose(centres[~whole], grid.centres(cells[(cells // MERGE_BLOCK == 0).all(-1)]))


def test_copies_that_crowd_a_part_of_a_cell_become_one_splat() -> None:
    crowd = torch.full((8, 3), 0.2) + 0.01 * torch.arange(8)[:, None]
    alone = torch.full((1, 3), -0.2)
    copies = _splats(torch.cat([crowd, alone]), 0.02, torch.tensor([ROOM] * 8 + [PLATE]))
    copies["shN"] = torch.arange(9, dtype=torch.float32)[:, None, None].expand(-1, 15, 3)
    merged = _coarsened(copies, torch.zeros(9, dtype=torch.long), torch.zeros(1, 3), 1.0)
    first, second = merged["means"][:, 0].argsort().tolist()
    assert all(torch.equal(values[first], copies[key][8]) for key, values in merged.items())
    assert torch.allclose(merged["means"][second], crowd.mean(0), atol=1e-5)
    assert torch.allclose(merged["sh0"][second], copies["sh0"][0], atol=1e-5)
    assert torch.allclose(merged["shN"][second], copies["shN"][:8].mean(0), atol=1e-5)
    assert float(merged["scales"][second].max()) > float(copies["scales"][0].max())


def test_vertical_only_sources_leave_the_background_plain() -> None:
    grid = Grid(torch.zeros(3), 1.0, (5, 5, 5))
    cells = torch.tensor([[2, 0, 2]])
    filled = torch.zeros(grid.shape, dtype=torch.bool)
    filled[2, 3, 2] = True
    origin, plain = origins(_level(grid, cells), filled, torch.zeros(*grid.shape, 3))
    assert torch.equal(origin, cells)
    assert plain.item()


def test_shell_without_measurable_depth_leaves_the_world_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    def render(_world: World, _pose: Tensor, _intrinsics: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return torch.zeros(4, 4, 3), torch.full((4, 4), torch.inf), torch.ones(4, 4)

    monkeypatch.setattr(shell, "_render", render)
    monkeypatch.setattr(shell, "FACE_RES", 4)
    splats = nn.ParameterDict(_splats(torch.tensor([[0.0, 0.0, 1.0]]), 0.05, torch.tensor([PLATE])))
    shelled, added = shell.disocclusion_shell(splats, [_view()])
    assert shelled is splats
    assert added == 0


def test_shell_extends_the_room_colour_behind_a_plate(monkeypatch: pytest.MonkeyPatch) -> None:
    def render(_world: World, pose: Tensor, _intrinsics: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        depth = torch.full((16, 16), 3.0)
        rgb = torch.tensor(ROOM).expand(16, 16, 3).clone()
        if pose[2, 2] > 0.5:
            depth[5:10, 5:10] = 1.0
            rgb[5:10, 5:10] = torch.tensor(PLATE)
        return rgb, depth, torch.ones_like(depth)

    monkeypatch.setattr(shell, "_render", render)
    monkeypatch.setattr(shell, "FACE_RES", 16)
    monkeypatch.setattr(shell, "CELL_PIXELS", 1)
    means = torch.tensor([[0.0, 0.0, 1.0], [1.5, 0.0, 3.0]])
    splats = nn.ParameterDict(_splats(means, 0.05, torch.tensor([PLATE, ROOM])))
    shelled, added = shell.disocclusion_shell(splats, [_view()])
    assert len(shelled["means"]) == len(means) + added
    assert all(torch.equal(shelled[key][: len(means)], splats[key]) for key in splats)
    assert all(not value.requires_grad and torch.isfinite(value).all() for value in shelled.values())
    points = shelled["means"][len(means) :]
    behind = (points[:, :2].abs() < 0.3).all(1) & (points[:, 2] > 1) & (points[:, 2] < 2.7)
    colours = 0.5 + SH_C0 * shelled["sh0"][len(means) :][behind, 0]
    assert behind.any()
    assert torch.allclose(colours, torch.tensor(ROOM), atol=1e-5)


def test_reach_keeps_originals_and_visible_neighbours_under_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    def rasterize(_world: World, _pose: Tensor, colours: Tensor, mode: str) -> Tensor:
        if mode == "ED":
            return torch.full((8, 8, 1), 2.0)
        return colours[1][None, None]

    monkeypatch.setattr(reach, "_rasterize", rasterize)
    monkeypatch.setattr(reach, "CANDIDATES", 35)
    monkeypatch.setattr(reach, "VIEWPOINTS", 2)
    monkeypatch.setattr(reach, "FACE_RES", 8)
    means = torch.tensor([[2, 2, 2], [1, 1, 1], [0, 0, 0], [0.012, 0, 0], [-1, 0, 0]])
    rows = _splats(means, 0.05, torch.tensor([ROOM] * len(means)))
    rows["opacities"][0] = -8
    with torch.inference_mode():
        splats = nn.ParameterDict({key: value.clone() for key, value in rows.items()})
        kept = reach.shell_within_reach(splats, 3, [_view()])
    assert all(torch.equal(kept[key], value[:4]) and not kept[key].requires_grad for key, value in rows.items())
