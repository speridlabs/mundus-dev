from __future__ import annotations

import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import torch
from orb import Orb, OrbOutput

from mundus import CardError, DevModel, FastModel, Panorama
from mundus.dev import walk
from mundus.memory import GIB
from mundus.types import K4, World


@pytest.fixture(autouse=True)
def on_the_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mundus.model.base.check_card", lambda *args: None)
    monkeypatch.setattr("mundus.model.base.available", lambda: 40 * GIB)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def test_fast_reads_the_geometry_and_lays_out_splats(
    monkeypatch: pytest.MonkeyPatch, repository: Path, source_2k: Panorama
):
    seen = []

    def forward(self: Orb, x, *, max_size: int, fusion_size: int) -> OrbOutput:
        seen.append((x.rgb.shape[1], max_size, fusion_size))
        size = x.rgb.shape[:2]
        mask = torch.ones(1, dtype=torch.bool).expand(size)
        far = torch.full((1,), 2.0).expand(size)
        return OrbOutput(rgb=x.rgb, distance=far, normal=x.rgb, mask=mask, sky_mask=~mask)

    monkeypatch.setattr("mundus.geometry.read_on_host", lambda checkpoint: torch.nn.Identity())
    monkeypatch.setattr(Orb, "forward", forward)
    monkeypatch.setattr("mundus.model.fast.FastSplats", lambda: lambda geometry: {"means": geometry.distance})
    model = FastModel(repository, "cpu")

    world = model(source_2k)
    model(source_2k, resolution=2048)
    wide = model(torch.zeros((2049, 4098, 3), dtype=torch.uint8), resolution=3072)

    assert seen == [(2048, 2048, 4096), (2048, 2048, 4096), (4096, 3072, 4096)]
    assert world.panorama is source_2k
    assert wide.panorama.resolution == K4


class Runtime:
    """Stands for the image models of the walk."""

    def __init__(self) -> None:
        self.events: list[str] = []

    def clear_request(self) -> None:
        self.events.append("clear")


@pytest.fixture
def dev(monkeypatch: pytest.MonkeyPatch, repository: Path) -> DevModel:
    model = DevModel(repository, "cpu")
    model._runtime = Runtime()
    return model


def test_dev_works_at_the_panoramas_own_size_or_less(
    monkeypatch: pytest.MonkeyPatch, dev: DevModel, source_2k: Panorama, geometry
):
    asked = []

    def reconstruct(runtime, panorama: Panorama, prompt: str, iterations: int) -> World:
        assert not torch.is_inference_mode_enabled()
        asked.append((panorama.width, prompt, iterations))
        return World(panorama, geometry, torch.nn.ParameterDict())

    monkeypatch.setattr(walk, "reconstruct", reconstruct)
    with torch.inference_mode():
        dev(source_2k, " a courtyard ")
        dev(source_2k, "a courtyard", resolution="4k", iterations=3)
        dev(source_2k, "a courtyard", resolution=1024)
    assert asked == [(2048, "a courtyard", 8), (2048, "a courtyard", 3), (1024, "a courtyard", 8)]
    assert dev.runtime.events == ["clear"] * 3


def test_a_failed_request_clears_up_and_gives_the_random_state_back(
    monkeypatch: pytest.MonkeyPatch, dev: DevModel, source_2k: Panorama
):
    def fail(*args):
        random.seed(71)
        np.random.seed(71)
        torch.manual_seed(71)
        raise RuntimeError("interrupted fit")

    monkeypatch.setattr(walk, "reconstruct", fail)
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    with pytest.raises(RuntimeError, match="interrupted fit"):
        dev(source_2k, "a room")
    assert random.getstate() == states[0]
    np.testing.assert_equal(np.random.get_state(), states[1])
    assert torch.equal(torch.get_rng_state(), states[2])
    assert dev.runtime.events == ["clear"]


@pytest.mark.parametrize(("width", "advice"), [(2048, "Use a larger card"), (4096, "Try resolution='2k'")])
def test_running_out_of_memory_says_what_would_fit(
    monkeypatch: pytest.MonkeyPatch, dev: DevModel, width: int, advice: str
):
    def fail(*args):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(walk, "reconstruct", fail)
    monkeypatch.setattr(dev, "_isolated", nullcontext)
    panorama = Panorama(torch.zeros(1).expand(width // 2, width, 3))
    with pytest.raises(CardError, match=rf"ran out of memory.*'dev'.*{width} x {width // 2}.*40\.0 GiB.*{advice}"):
        dev(panorama, "a room")
