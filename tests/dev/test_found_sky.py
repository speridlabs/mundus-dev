import pytest
import torch
from orb import Orb
from orb import Panorama as OrbPanorama
from torch import nn

from mundus.dev.found.sky import FounderSky, training_geometry
from mundus.types.geometry import Geometry


def test_founder_reuses_loaded_depth_for_both_sky_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Orb()
    depth = _Depth()
    monkeypatch.setattr(model.depth, "model", depth)
    sky = FounderSky(model.depth)
    prediction = sky(OrbPanorama(torch.ones(64, 128, 3)))
    assert depth.sizes == [(512, 1024), (512, 1024)]
    assert not prediction.mask.any()
    assert model.sky is not sky


def test_holes_are_sky_only_in_founder_training_data() -> None:
    rgb = torch.zeros(1, 2, 3)
    valid = torch.tensor([[False, True]])
    original = Geometry(rgb, torch.tensor([[torch.inf, 2.0]]), rgb, valid, torch.zeros_like(valid))
    result = training_geometry(original)
    assert result.sky_mask.tolist() == [[True, False]]
    assert not original.sky_mask.any()
    assert result.distance is original.distance


class _Depth(nn.Module):
    num_tokens_range = (1200, 3600)

    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.sizes: list[tuple[int, int]] = []

    def forward(self, image: torch.Tensor, *, num_tokens: int, refine_steps: int):
        assert num_tokens == 3600
        assert refine_steps == 0
        self.sizes.append((image.shape[-2], image.shape[-1]))
        return {"mask": torch.ones(1, 16, 32)}
