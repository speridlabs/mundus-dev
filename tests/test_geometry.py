import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
from orb.stages.sky import Sky
from torch import nn

from mundus.dev.found.sky import FounderSky
from mundus.geometry import OrbGeometry
from mundus.weights import DEPTH


class DepthModel(nn.Module):
    """A depth model with the parts Orb's loader touches."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.encoder, self.neck = nn.Linear(size, size), nn.Linear(size, size)
        self.mixed: torch.dtype | None = None

    def enable_mixed_precision(self, dtype: torch.dtype) -> None:
        self.mixed = dtype


@pytest.fixture
def stage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> OrbGeometry:
    module = ModuleType("moge.model.v3")  # the real one asks for a card as soon as it is imported
    module.MoGeModel = DepthModel
    monkeypatch.setitem(sys.modules, "moge.model.v3", module)
    checkpoint = tmp_path / DEPTH
    checkpoint.parent.mkdir()
    torch.save({"model_config": {"size": 3}, "model": DepthModel(3).state_dict()}, checkpoint)
    return OrbGeometry(tmp_path)


def test_the_depth_model_is_read_into_host_memory_as_orb_reads_it_onto_a_card(stage: OrbGeometry):
    saved = torch.load(stage.root / DEPTH, weights_only=True)["model"]
    model = stage.orb.depth.model
    assert model.mixed == torch.bfloat16
    assert model.encoder.weight.dtype == torch.bfloat16
    assert model.dtype == model.neck.weight.dtype == torch.float32
    assert torch.equal(model.neck.weight, saved["neck.weight"])
    assert not model.training
    assert stage.orb is stage.orb


def test_both_variants_use_one_depth_model_with_their_own_settings(stage: OrbGeometry):
    depth = stage.orb.depth.model
    dev = stage.set_up(max_size=4096, fusion_size=2048, sky=FounderSky)
    assert dev is stage
    assert (stage.max_size, stage.fusion_size, type(stage.orb.sky)) == (4096, 2048, FounderSky)
    kept = stage.orb.sky
    stage.set_up(max_size=4096, fusion_size=2048, sky=FounderSky)
    assert stage.orb.sky is kept
    stage.set_up(max_size=3200, fusion_size=4096)
    assert (stage.max_size, stage.fusion_size, type(stage.orb.sky)) == (3200, 4096, Sky)
    assert stage.orb.depth.model is stage.orb.sky.depth.model is depth
