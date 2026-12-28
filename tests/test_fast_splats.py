from pathlib import Path

import pytest
import torch

from mundus.errors import InvalidRequestError
from mundus.fast import DEFAULT_BUDGET, MAX_BUDGET, FastSplats
from mundus.types import Geometry, Panorama, World


@pytest.mark.parametrize("budget", [0, 23, True, 24.5, 2_000_001])
def test_invalid_budget(budget):
    with pytest.raises(InvalidRequestError):
        FastSplats(budget)


def test_default_budget():
    assert FastSplats().budget == DEFAULT_BUDGET == 1414**2


def test_budget_limit_applies_to_reconfiguration() -> None:
    stage = FastSplats(2_000_000)
    with pytest.raises(InvalidRequestError, match="2000000"):
        stage.budget = 2_000_001
    assert stage.budget == MAX_BUDGET


@pytest.mark.parametrize("budget", [24, 25, 1536, 2017])
def test_frozen_finite_sh0_layout(geometry: Geometry, budget: int):
    splats = FastSplats(budget)(geometry)
    assert isinstance(splats, torch.nn.ParameterDict)
    assert {key: tuple(value.shape) for key, value in splats.items()} == {
        "means": (budget, 3),
        "scales": (budget, 3),
        "quats": (budget, 4),
        "opacities": (budget,),
        "sh0": (budget, 1, 3),
        "shN": (budget, 0, 3),
    }
    for value in splats.values():
        assert not value.requires_grad
        assert torch.isfinite(value).all()
    torch.testing.assert_close(splats["quats"].norm(dim=1), torch.ones(budget))


def test_sky_survives_as_thin_disks(geometry: Geometry):
    splats = FastSplats(2048)(geometry)
    sky = torch.isclose(splats["opacities"].sigmoid(), torch.tensor(0.95))
    radius = splats["means"][sky].norm(dim=1)
    assert sky.any()
    assert (splats["means"][sky, 1] < 0).all()
    torch.testing.assert_close(splats["scales"][sky, 2].exp(), radius * 1e-4)


def test_metric_depth_and_file_color_axes(geometry: Geometry) -> None:
    geometry.sky_mask.zero_()
    geometry.mask.fill_(True)
    geometry.distance.fill_(3)
    geometry.rgb.zero_()
    geometry.rgb[:, 0, 0] = 1
    geometry.rgb[:, 15:17, 1] = 1
    geometry.rgb[:, 31:33, 0] = 1
    geometry.rgb[:, 47:49, 2] = 1
    geometry.rgb[0] = 1
    geometry.rgb[-1] = 0

    splats = FastSplats(6 * 5**2)(geometry)
    means = splats["means"]
    colors = splats["sh0"][:, 0] * 0.28209479177387814 + 0.5
    torch.testing.assert_close(means.norm(dim=1), torch.full((150,), 3.0))
    axes = torch.cat([torch.eye(3), -torch.eye(3)])
    centers = (axes @ means.T).argmax(dim=1)
    torch.testing.assert_close(means[centers], 3 * axes)
    expected = torch.tensor([[0, 0, 1], [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1], [0.5, 0, 0]])
    torch.testing.assert_close(colors[centers], expected)


@pytest.mark.parametrize("suffix", [".ply", ".sog"])
def test_export_faces_demo_camera_upright(geometry: Geometry, tmp_path: Path, suffix: str) -> None:
    from fornax.training.save.load import load_splats

    geometry.rgb.zero_()
    geometry.rgb[:, 32:, 0] = 1
    geometry.rgb[:16, :, 1] = 1
    geometry.rgb[:, 16:48, 2] = 1
    world = World(Panorama(geometry.rgb), geometry, FastSplats(1024)(geometry))
    target = tmp_path / f"view{suffix}"

    world.save(target)
    loaded = load_splats(str(target))

    right, up, back = (loaded["means"] * torch.tensor([1, -1, -1])).unbind(-1)
    visible = -back > torch.maximum(right.abs(), up.abs())
    assert visible.any()
    red, green, blue = loaded["sh0"][visible, 0].unbind(-1)
    assert torch.equal(red > 0, right[visible] > 0)
    assert torch.equal(green > 0, up[visible] > 0)
    assert (blue > 0).all()


def test_gap_helpers_spend_budget_deterministically(geometry: Geometry):
    geometry.sky_mask.zero_()
    geometry.mask.fill_(True)
    geometry.distance.fill_(2)
    geometry.distance[:, 32:] = 4
    geometry.rgb.zero_()
    geometry.rgb[:, 32:] = 1
    stage = FastSplats(1536)

    splats = stage(geometry)
    repeated = stage(geometry)
    for key in splats:
        assert torch.equal(splats[key], repeated[key])
    opacity = splats["opacities"].sigmoid()
    assert opacity.shape == (1536,)
    assert (opacity == 0.5).any()
    helpers = opacity < 0.3
    assert helpers.sum() == 6
    torch.testing.assert_close(opacity[helpers], torch.full((6,), 0.2))
    torch.testing.assert_close(splats["means"][helpers].norm(dim=1), torch.full((6,), 3.0))
    torch.testing.assert_close(splats["scales"][helpers, 0].exp(), torch.full((6,), 0.8))
    assert (splats["sh0"][helpers] > 0).all()
