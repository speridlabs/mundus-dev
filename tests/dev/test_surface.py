from __future__ import annotations

import math

import pytest
import torch

from mundus.dev.train import constants
from mundus.dev.train.losses import surface_loss
from mundus.dev.train.splats import create_splats

COUNT = 64


def _born(normal: tuple[float, float, float]) -> tuple[torch.nn.ParameterDict, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    positions = torch.rand((COUNT, 3), generator=generator)
    colors = torch.full((COUNT, 3), 0.5)
    normals = torch.nn.functional.normalize(torch.tensor(normal).repeat(COUNT, 1), dim=-1)
    splats = create_splats(positions, colors, normals, flat_ratio=constants.FORNAX_BIRTH_FLAT_RATIO)
    return splats, splats["means"].detach().clone(), normals


def _visible() -> torch.Tensor:
    return torch.arange(0, COUNT, 2)


@pytest.mark.parametrize("normal", [(0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (1.0, -1.0, 0.5)])
def test_a_splat_as_born_lies_on_its_surface(normal) -> None:
    splats, means, normals = _born(normal)
    _, drift, orient = surface_loss(splats, _visible(), means, normals)
    assert drift.item() == pytest.approx(0.0, abs=1e-6)
    assert orient.item() == pytest.approx(0.0, abs=1e-5)


def test_turning_a_splat_costs_one_minus_the_cosine() -> None:
    splats, means, normals = _born((0.0, 0.0, 1.0))
    half = math.radians(30.0) / 2
    turn = torch.tensor([math.cos(half), math.sin(half), 0.0, 0.0])
    with torch.no_grad():
        splats["quats"][:] = turn
    _, _, orient = surface_loss(splats, _visible(), means, normals)
    assert orient.item() == pytest.approx(1.0 - math.cos(math.radians(30.0)), abs=1e-5)


def test_only_moving_off_the_surface_costs() -> None:
    splats, means, normals = _born((0.0, 1.0, 0.0))
    with torch.no_grad():
        splats["means"] += torch.tensor([0.2, 0.0, -0.1])
    _, along_surface, _ = surface_loss(splats, _visible(), means, normals)
    with torch.no_grad():
        splats["means"] += torch.tensor([0.0, 0.05, 0.0])
    _, off_surface, _ = surface_loss(splats, _visible(), means, normals)
    assert along_surface.item() == pytest.approx(0.0, abs=1e-6)
    assert off_surface.item() == pytest.approx(0.05, abs=1e-6)


def test_thickness_is_the_thinnest_scale() -> None:
    splats, means, normals = _born((0.0, 1.0, 0.0))
    flat, _, _ = surface_loss(splats, _visible(), means, normals)
    expected = torch.exp(splats["scales"][_visible()]).min(dim=-1).values.mean()
    assert flat.item() == pytest.approx(expected.item(), rel=1e-6)


def test_a_splat_born_without_a_normal_is_not_pulled() -> None:
    splats, means, _ = _born((0.0, 1.0, 0.0))
    _, drift, orient = surface_loss(splats, _visible(), means, torch.zeros((COUNT, 3)))
    (drift + orient).backward()
    assert drift.item() == 0.0
    assert orient.item() == 1.0
    assert splats["means"].grad.abs().sum().item() == 0.0
    assert splats["quats"].grad.abs().sum().item() == 0.0


def test_only_the_visible_splats_get_a_gradient() -> None:
    splats, means, normals = _born((0.0, 1.0, 0.0))
    with torch.no_grad():
        splats["means"] += torch.tensor([0.0, 0.05, 0.0])
    flat, drift, orient = surface_loss(splats, _visible(), means, normals)
    (flat + drift + orient).backward()
    hidden = torch.ones(COUNT, dtype=torch.bool)
    hidden[_visible()] = False
    assert float(splats["means"].grad[hidden].abs().sum()) == 0.0
    assert bool((splats["means"].grad[_visible()].abs().sum(-1) > 0).all())


def test_children_inherit_the_birth_of_their_parent() -> None:
    from fornax.training.strategy.ops import duplicate, remove, split

    splats, means, normals = _born((0.0, 1.0, 0.0))
    params = {name: torch.nn.Parameter(value.detach().clone(), requires_grad=False) for name, value in splats.items()}
    state = {
        "birth_means": means.clone(),
        "birth_normals": normals.clone(),
        "identity": torch.arange(COUNT).float(),
    }
    chosen = torch.zeros(COUNT, dtype=torch.bool)
    chosen[:4] = True
    duplicate(params, {}, state, chosen)
    split(params, {}, state, torch.cat([chosen, torch.zeros(4, dtype=torch.bool)]))
    remove(params, {}, state, torch.arange(len(params["means"])) % 5 == 0)
    parent = state["identity"].long()
    assert len(state["birth_means"]) == len(params["means"])
    assert torch.equal(state["birth_means"], means[parent])
    assert torch.equal(state["birth_normals"], normals[parent])


def test_a_position_step_is_measured_in_the_splat_own_size() -> None:
    from mundus.dev.train.trainer import scale_steps_to_size

    splats, _, _ = _born((0.0, 1.0, 0.0))
    before = splats["means"].detach().clone()
    with torch.no_grad():
        splats["means"] += 0.5
    size = torch.exp(splats["scales"]).amax(dim=-1, keepdim=True).detach()
    scale_steps_to_size(splats, before)
    assert torch.allclose(splats["means"] - before, 0.5 * size.expand(-1, 3), atol=1e-7)
