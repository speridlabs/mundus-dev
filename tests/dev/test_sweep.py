import math

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from mundus.dev.train import sweep
from mundus.dev.train.corpus import View


@pytest.fixture
def world() -> sweep.World:
    splats = nn.ParameterDict(
        {
            "means": torch.eye(3, dtype=torch.float64),
            "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3),
            "scales": torch.full((3, 3), math.log(0.25)),
            "opacities": torch.logit(torch.tensor([0.01, 0.5, 0.75])),
            "sh0": torch.ones(3, 1, 3),
            "shN": torch.zeros(3, 15, 3),
        }
    )
    return sweep.World.of(splats, 0.5)


def _front(step: int) -> View:
    pose = np.eye(4)
    pose[2, 3] = 0.3 * step
    return View(f"cube_iter{step:02d}_front.png", pose, np.eye(3), torch.zeros(1, 1, 3), torch.ones(1, 1))


def test_world_filters_by_alpha_and_decodes_render_parameters(world: sweep.World) -> None:
    assert torch.equal(world.means, torch.eye(3)[1:])
    assert world.means.dtype == torch.float32
    assert not world.means.requires_grad
    assert torch.allclose(world.scales, torch.full((2, 3), 0.25))
    assert torch.allclose(world.opacities, torch.tensor([0.5, 0.75]))
    assert world.sh_degree == 3
    assert world.colors.shape == (2, 16, 3)
    assert torch.equal(world.colors[:, :1], world.sh0)


def test_probe_batches_preserve_camera_order_and_reject_translucent_depths(
    world: sweep.World,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fornax import rendering

    def rasterize(*, viewmats: Tensor, **_kwargs):
        depth = -viewmats[:, 2, 3, None, None, None].expand(-1, 2, 2, 1)
        alpha = torch.ones_like(depth)
        alpha[:, 0, 0] = 0.5
        return depth, alpha, {}

    monkeypatch.setattr(rendering, "rasterization", rasterize)
    monkeypatch.setattr(sweep, "PROBE_RES", 2)
    monkeypatch.setattr(sweep, "PROBE_BATCH", 2)
    poses = torch.eye(4).repeat(5, 1, 1)
    poses[:, 2, 3] = torch.arange(1, 6)
    depths = sweep.probe_depths(world, poses)
    assert torch.equal(depths[:, 1, 1], poses[:, 2, 3])
    assert torch.all(depths[:, 0, 0] == sweep.PROBE_EMPTY)


@pytest.mark.parametrize("depth", [0.1, 0.4, sweep.PROBE_EMPTY])
def test_sweep_skips_obstructed_positions_and_rejected_headings(
    world: sweep.World,
    depth: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def probe(_world: sweep.World, poses: Tensor) -> Tensor:
        return torch.full((len(poses), 2, 2), depth)

    def refine(_image: Tensor, _index: int) -> Tensor:
        pytest.fail("A sweep with no accepted poses should not refine images")

    monkeypatch.setattr(sweep, "probe_depths", probe)
    assert sweep.sweep_views(world, [_front(1)], refine, 1.0) == []


def test_sweep_refines_filled_views_along_the_walk(world: sweep.World, monkeypatch: pytest.MonkeyPatch) -> None:
    def probe(_world: sweep.World, poses: Tensor) -> Tensor:
        return torch.full((len(poses), 2, 2), 3.0)

    def render(_world: sweep.World, _pose: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        alpha = torch.ones(5, 5)
        alpha[2, 2] = 0
        return (alpha[..., None] * 0.25).expand(-1, -1, 3), 2 * alpha, alpha

    def refine(image: Tensor, index: int) -> Tensor:
        assert image.shape == (1, 3, 5, 5)
        return image[0] + index * 0.5

    monkeypatch.setattr(sweep, "probe_depths", probe)
    monkeypatch.setattr(sweep, "render_view", render)
    monkeypatch.setattr(sweep, "VIEW_RES", 5)
    monkeypatch.setattr(sweep, "VIEW_COUNT", 2)
    first, second = sweep.sweep_views(world, [_front(2), _front(1)], refine, 1.5)
    assert (first.name, second.name) == ("sweep_000.png", "sweep_001.png")
    assert np.allclose(first.c2w[:3, 3], [0, -0.45, 0])
    assert np.allclose(second.c2w[:3, 3], [0, 0.525, 0.6])
    assert torch.all(first.depth == 2)
    assert torch.all(second.depth == 2)
    assert torch.all(first.pixels == 64)
    assert torch.all(second.pixels == 191)


def test_only_safe_fills_supply_depth_and_unfilled_holes_keep_original_rgb() -> None:
    known = torch.tensor([[2.0, 0.0, 0.0, 0.0]])
    filled = np.array([[False, True, True, False]])
    safe = np.array([[False, True, False, False]])
    view = sweep.sweep_view(
        3,
        torch.eye(4),
        torch.eye(3),
        torch.ones(3, 1, 4),
        torch.zeros(1, 4, 3),
        known,
        np.full((1, 4), 4.0),
        filled,
        safe,
    )
    assert torch.equal(view.depth, torch.tensor([[2.0, 4.0, 0.0, 0.0]]))
    assert view.pixels[0, :, 0].tolist() == [255, 255, 255, 0]
