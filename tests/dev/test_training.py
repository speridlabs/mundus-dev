from importlib import import_module

import numpy as np
import pytest
import torch
from orb import OrbOutput
from torch import nn

from mundus.dev.found.geometry import FounderGeometry
from mundus.dev.train import constants, prune
from mundus.dev.train.carve import soft_carve
from mundus.dev.train.corpus import TrainingCorpus, View
from mundus.dev.train.losses import view_loss
from mundus.dev.train.reservoir import PointReservoir
from mundus.dev.train.scale import cap_birth_scales
from mundus.dev.train.trainer import InvalidTrainingPassError, train_world


def test_birth_scale_cap_respects_detail_and_exempts_sky() -> None:
    founder = _founder()
    sizes = torch.tensor([1, 1, 1, 1, 9, 10, 12])[:, None] * torch.tensor([1.0, 0.5, 0.1])
    means = torch.tensor([[0.0, 0, 2]] * 6 + [[0.0, -2, 0]])
    splats = nn.ParameterDict({"means": means, "scales": sizes.log()})
    need = torch.full((7,), torch.inf)
    need[5] = 8.0

    cap_birth_scales(splats, need, founder)

    expected = torch.tensor([1, 1, 1, 1, 4, 8, 12])[:, None] * torch.tensor([1.0, 0.5, 0.1])
    torch.testing.assert_close(splats["scales"].exp(), expected)


def test_soft_carve_fades_only_the_nearest_unsupported_surface() -> None:
    means = torch.tensor([[0.0, 0, 1], [0.0, 0, 2]])
    splats = nn.ParameterDict({"means": means, "opacities": torch.full((2,), 0.6).logit()})

    soft_carve(splats, [_view(2.0)])

    torch.testing.assert_close(splats["opacities"].sigmoid(), torch.tensor([0.2, 0.6]))


def test_pruning_turns_off_solid_floaters_without_removing_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prune, "FAN_YAWS", ())
    monkeypatch.setattr(prune, "run_microbatched", lambda count, size, step: step(0, count))
    monkeypatch.setattr(prune, "median_depths", lambda *args: torch.full((1, 4, 4), 2.0))
    splats = nn.ParameterDict(
        {
            "means": torch.tensor([[0.0, 0, 1], [0.0, 0, 2], [0.0, 0, 1]]),
            "opacities": torch.tensor([0.6, 0.6, 0.2]).logit(),
            "quats": torch.tensor([[1.0, 0, 0, 0]] * 3),
            "scales": torch.zeros((3, 3)),
        }
    )

    prune.prune_in_front(splats, [_view(2.0)], newest_only=True)

    torch.testing.assert_close(splats["opacities"], torch.tensor([-30.0, np.log(1.5), np.log(0.25)]).float())
    torch.testing.assert_close(splats["scales"].exp(), torch.tensor([[1e-7] * 3, [1.0] * 3, [1.0] * 3]))


def test_unknown_pixels_do_not_supervise_rgb_depth_or_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    from fornax.training import RenderOutput, losses

    monkeypatch.setattr(losses, "photo_loss", nn.functional.l1_loss)
    raw = torch.full((1, 1, 2, 4), 0.5, requires_grad=True)
    alphas = torch.full((1, 1, 2, 1), 0.5, requires_grad=True)
    out = RenderOutput(raw, alphas, {}, "RGB+ED")
    target = torch.tensor([[[1.0, 0.0]]])

    view_loss(out, torch.ones_like(out.colors), target, target == 0, 1.0).backward()

    assert raw.grad is not None
    assert alphas.grad is not None
    assert (raw.grad[0, 0, 0] < 0).all()
    assert (raw.grad[0, 0, 1] == 0).all()
    assert alphas.grad.flatten().tolist() == [-1.0, 0.0]


def test_invalid_training_pass() -> None:
    with pytest.raises(InvalidTrainingPassError):
        train_world(_corpus(), base=True, final=True)


@pytest.mark.parametrize(("base", "final", "steps"), [(True, False, 1), (False, False, 3), (False, True, 18)])
def test_fresh_fit_inside_inference_mode(monkeypatch: pytest.MonkeyPatch, base: bool, final: bool, steps: int) -> None:
    monkeypatch.setattr(constants, "FORNAX_MAX_STEPS", 1)
    births, pruned = _cpu_kernels(monkeypatch)
    corpus = _corpus()

    with torch.inference_mode():
        result = train_world(corpus, base=base, final=final)
        assert torch.is_inference_mode_enabled()

    assert len(births) == steps
    assert births[0] == pytest.approx((0.1, 0.1) if base else (0.5, 0.01))
    assert pruned == ([] if base else [not final])
    assert isinstance(result, nn.ParameterDict)
    assert result["shN"].shape == (4, 0, 3)
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in result.values())
    assert (result["sh0"] > (64 / 255 - 0.5) / 0.28209479177387814).all()
    assert (result["opacities"].sigmoid().mean() > 0.5).item() == final


def _founder() -> FounderGeometry:
    rgb = torch.zeros((8, 16, 3))
    sky = torch.zeros((8, 16), dtype=torch.bool)
    sky[0] = True
    source = OrbOutput(rgb=rgb, mask=~sky, normal=rgb, distance=torch.full((8, 16), 2.0), sky_mask=sky)
    return FounderGeometry(source, 1.0, True)


def _view(depth: float) -> View:
    intrinsics = np.array([[2, 0, 2], [0, 2, 2], [0, 0, 1]], dtype=np.float32)
    pixels = torch.full((4, 4, 3), 192, dtype=torch.uint8)
    return View("cube_iter01_front.png", np.eye(4, dtype=np.float32), intrinsics, pixels, torch.full((4, 4), depth))


def _corpus() -> TrainingCorpus:
    points = torch.tensor([[-0.25, -0.25, 2], [0.25, -0.25, 2], [-0.25, 0.25, 2], [0.25, 0.25, 2]])
    reservoir = PointReservoir(4, 42, "cpu")
    reservoir.add(
        points,
        torch.full((4, 3), 64, dtype=torch.uint8),
        torch.tensor([[0.0, 0, -1]] * 4),
        torch.ones(4, dtype=torch.bool),
        torch.ones(4),
    )
    return TrainingCorpus([_view(1.0)], reservoir, _founder())


def _cpu_kernels(monkeypatch: pytest.MonkeyPatch) -> tuple[list[tuple[float, float]], list[bool]]:
    from fornax.training import RenderOutput, losses, sh_to_rgb
    from fornax.training.modules.bilateral_grid import bilateral_grid, lib_bilagrid

    births, pruned = [], []

    def render(splats, batch, *, sh_degree, cfg, device):
        assert cfg.packed
        assert sh_degree == 0
        assert device == str(batch.pixels.device)
        means = splats["means"][:, :2]
        rgb = sh_to_rgb(splats["sh0"][:, 0]).mean(0) + means.sum() * 0.0
        raw = torch.cat((rgb, splats["means"][:, 2].mean()[None])).expand(1, batch.height, batch.width, 4)
        alpha = splats["opacities"].sigmoid().mean()
        births.append((alpha.item(), (splats["scales"][0, 2] - splats["scales"][0, 0]).exp().item()))
        info = {
            "width": batch.width,
            "height": batch.height,
            "n_cameras": 1,
            "means2d": means,
            "gaussian_ids": torch.arange(len(means)),
            "radii": torch.ones(len(means), 2),
        }
        return RenderOutput(raw, alpha.expand(1, batch.height, batch.width, 1), info, "RGB+ED")

    monkeypatch.setattr(import_module("fornax.training.render"), "render", render)
    monkeypatch.setattr(losses, "photo_loss", nn.functional.l1_loss)
    monkeypatch.setattr(constants, "FORNAX_VISIBLE_ADAM", False)
    monkeypatch.setattr(bilateral_grid, "BilateralGrid", lib_bilagrid.BilateralGrid)
    monkeypatch.setattr(bilateral_grid, "bil_slice", lib_bilagrid.slice)
    monkeypatch.setattr(bilateral_grid, "total_variation_loss", lib_bilagrid.total_variation_loss)
    monkeypatch.setattr(prune, "prune_in_front", lambda splats, views, newest_only: pruned.append(newest_only))
    return births, pruned
