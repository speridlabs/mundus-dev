from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from weakref import WeakSet

import pytest
import torch
from orb import Orb

from mundus import memory
from mundus.dev.found.sky import FounderSky
from mundus.dev.generate import difix, flux, prompt
from mundus.dev.generate.vendor.flux_fill_cfg import PromptEmbeds
from mundus.dev.runtime import DevRuntime, models
from mundus.errors import CardError
from mundus.memory import GIB
from mundus.seat import Seat

DEVICE = torch.device("cuda:1")
ROOT = Path("local")
SIZES = {"flux": 22 * GIB, "text": 10 * GIB}
"""Bytes of the two parts of the fill model; every other model takes 2 GiB."""


class Card:
    orb: Orb | None = None
    capacity = 78 * GIB
    host = 96 * GIB
    selected = False

    def __init__(self) -> None:
        self.pipes: WeakSet[Pipe] = WeakSet()
        self.loads: list[str] = []
        self.arrivals: list[str] = []
        self.encoded: list[str] = []
        self.peak = 0

    @contextmanager
    def scope(self, device: torch.device):
        assert device == DEVICE
        previous, self.selected = self.selected, True
        try:
            yield
        finally:
            self.selected = previous

    def allocated(self) -> int:
        assert self.selected
        return sum(pipe.size for pipe in self.pipes if pipe.device == DEVICE)

    def host_room(self) -> int:
        return self.host - sum(pipe.size for pipe in self.pipes if pipe.device.type == "cpu")


class Pipe:
    def __init__(self, card: Card, name: str) -> None:
        card.pipes.add(self)
        card.loads.append(name)
        self.card = card
        self.name = name
        self.device = torch.device("cpu")
        self.size = SIZES.get(name, 2 * GIB)
        self.vae = SimpleNamespace(enable_slicing=lambda: None)
        self.components = {"weights": Weight(self)}

    def to(self, device: torch.device):
        if device == DEVICE != self.device:
            taken = self.size + sum(pipe.size for pipe in self.card.pipes if pipe.device == DEVICE)
            if taken > self.card.capacity:
                raise torch.OutOfMemoryError
            self.card.arrivals.append(self.name)
            self.card.peak = max(self.card.peak, taken)
        self.device = device
        return self


class Weight(torch.nn.Module):
    """Stands for the weights of a pipe: one tensor that says where they are and how big they are."""

    def __init__(self, pipe: Pipe) -> None:
        super().__init__()
        self.owner = SimpleNamespace(pipe=pipe)

    def parameters(self, recurse: bool = True):
        yield SimpleNamespace(device=self.owner.pipe.device, nbytes=self.owner.pipe.size)


class Encoder:
    def __init__(self, card: Card) -> None:
        self.pipe = Pipe(card, "text")

    def __call__(self, words: str) -> PromptEmbeds:
        assert self.pipe.device == DEVICE
        self.pipe.card.encoded.append(words)
        return PromptEmbeds(words, torch.ones(1), torch.ones(1), torch.ones(1))


def start() -> DevRuntime:
    return DevRuntime(ROOT, DEVICE, Seat(lambda stage: stage))


@pytest.fixture
def card(monkeypatch: pytest.MonkeyPatch) -> Card:
    gpu = Card()

    class OrbStage(Pipe):
        def __init__(self, root):
            assert root == ROOT
            super().__init__(gpu, "orb")
            self.settings = {}

        @property
        def orb(self):
            if gpu.orb is None:
                gpu.orb = Orb()
                monkeypatch.setattr(gpu.orb.depth, "model", torch.nn.Identity())
                gpu.orb.eval()
            return gpu.orb

        def set_up(self, *, max_size, fusion_size, sky):
            assert (max_size, fusion_size) == (4096, 2048)
            if type(self.orb.sky) is not sky:
                self.orb.sky = sky(self.orb.depth).eval()
            return self

    class Refiner:
        def __init__(self, root, *, timestep, reference, banded=False):
            assert root == ROOT
            self.banded = banded
            self.pipe = Pipe(gpu, f"{timestep}/{reference}")

    monkeypatch.setattr(torch.cuda, "device", gpu.scope)
    monkeypatch.setattr(torch.cuda, "memory_allocated", gpu.allocated)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: gpu.allocated() + GIB)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (gpu.capacity - gpu.allocated() - GIB, 80 * GIB))
    monkeypatch.setattr(torch.cuda.memory, "get_per_process_memory_fraction", lambda: 1.0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(memory, "host_room", gpu.host_room)
    monkeypatch.setattr(models, "OrbGeometry", OrbStage)
    monkeypatch.setattr(flux, "_load_pipeline", lambda root: Pipe(gpu, "flux"))
    monkeypatch.setattr(difix, "DifixRefiner", Refiner)
    monkeypatch.setattr(prompt, "PromptEncoder", lambda root: Encoder(gpu))
    return gpu


def test_dev_installs_founder_sky_with_loaded_depth(card: Card) -> None:
    runtime = start()

    runtime.load()

    assert card.orb is not None
    sky = card.orb.sky
    assert isinstance(sky, FounderSky)
    assert not sky.training
    assert sky.depth is card.orb.depth
    assert sky.depth.model is runtime.depth().moge.model
    assert not isinstance(Orb().sky, FounderSky)


def test_a_large_card_keeps_every_model_and_moves_nothing_between_requests(card: Card):
    runtime = start()
    runtime.load()
    assert card.loads == card.arrivals == ["orb", "flux", "199/True", "199/False", "text"]
    runtime.prepare(2048, "a room")
    inpainter = runtime.flux()
    depth = runtime.depth()
    depth.last_normals = torch.ones(1)

    runtime.clear_request()
    runtime.prepare(2048, "a lake")
    assert runtime.resident
    assert runtime.flux() is inpainter
    assert depth.last_normals is None
    assert runtime.sky().model is depth.moge.model is runtime.depth().moge.model
    assert len(card.loads) == len(card.arrivals) == 5
    assert card.encoded == ["a room", "a lake"]
    assert runtime.prompt.prompt == "a lake"
    assert not card.selected


def test_a_small_card_never_holds_the_text_encoders_and_the_fill_model(card: Card):
    card.capacity = 30 * GIB
    runtime = start()
    runtime.load()
    for words in ("a room", "a lake"):
        runtime.prepare(2048, words)
        runtime.flux()
        runtime.guided()
        runtime.flux()
        runtime.clear_request()

    turns = ["text", "orb", "flux", "199/True", "flux"]
    assert card.arrivals == ["orb", *turns, *turns]
    assert card.peak == SIZES["flux"]
    assert card.loads.count("text") == 2  # dropped after its turn, so the host memory is the fill model's
    assert card.loads.count("flux") == 1


def test_the_encoded_prompt_outlives_a_fill_model_that_is_dropped(card: Card):
    card.capacity, card.host = 30 * GIB, 8 * GIB
    runtime = start()
    runtime.prepare(2048, "a room")
    encoded = runtime.prompt
    first = runtime.flux()
    runtime.guided()
    assert runtime.flux() is not first
    assert runtime.prompt is encoded
    assert card.encoded == ["a room"]


@pytest.mark.parametrize("capacity", [30, 78])
def test_a_prompt_that_repeats_is_not_encoded_again(card: Card, capacity: int):
    card.capacity = capacity * GIB
    runtime = start()
    for words in ("a room", "a room", "a lake", "a room"):
        runtime.prepare(2048, words)
        runtime.clear_request()
        runtime.leave_card()
    assert card.encoded == ["a room", "a lake", "a room"]

    runtime.unload()
    runtime.prepare(2048, "a room")
    assert len(card.encoded) == 4


@pytest.mark.parametrize(("capacity", "reads"), [(30, 2), (78, 1)])
def test_models_read_into_host_memory_are_used_from_there_after_a_move(card: Card, capacity: int, reads: int):
    card.capacity = capacity * GIB
    runtime = start()
    runtime.device = torch.device("cpu")
    runtime.read()
    runtime.place(DEVICE)
    runtime.prepare(2048, "a room")
    assert runtime.flux().pipe.device == DEVICE
    assert len(card.loads) == len(set(card.loads)) == 6
    runtime.prepare(2048, "a lake")
    assert card.loads.count("text") == reads


def test_low_memory_parks_flux_during_callback_and_reuses_it(card: Card):
    card.capacity = 44 * GIB
    runtime = start()
    runtime.prepare(2048, "a room")
    assert not runtime.resident
    assert card.loads == ["text", "orb"]
    inpainter = runtime.flux()
    runtime.guided()
    assert inpainter.pipe.device.type == "cpu"
    runtime.before_fit()
    assert not any(pipe.device == DEVICE for pipe in card.pipes)
    assert runtime.flux() is inpainter
    assert inpainter.pipe.device == DEVICE


@pytest.mark.parametrize("capacity", [16, 20])
def test_load_rejects_small_cards_before_loading_weights(card: Card, capacity: int) -> None:
    card.capacity = capacity * GIB
    runtime = start()

    with pytest.raises(CardError, match=rf"21 GiB.* {capacity}.0 GiB are free"):
        runtime.load()
    assert not card.loads


def test_prepare_checks_the_memory_again_when_models_are_loaded(card: Card) -> None:
    card.capacity = 44 * GIB
    runtime = start()
    runtime.load()
    card.capacity = 20 * GIB

    with pytest.raises(CardError):
        runtime.prepare(2048, "a room")


@pytest.mark.parametrize(
    ("files", "prefix"),
    [
        (("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes", "memory/memory.stat"), "total_"),
        (("memory.max", "memory.current", "memory.stat"), ""),
    ],
)
def test_files_that_were_read_are_not_memory_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files, prefix: str
):
    limit, usage, stat = files
    (tmp_path / "memory").mkdir()
    (tmp_path / "meminfo").write_text(f"MemAvailable: {64 * GIB // 1024} kB\n")
    (tmp_path / limit).write_text(str(24 * GIB))
    (tmp_path / usage).write_text(str(21 * GIB))
    monkeypatch.setattr(memory, "Path", lambda path: tmp_path / "meminfo" if path == "/proc/meminfo" else tmp_path)
    assert memory.host_room() == 0

    pages = {"anon": 13, "inactive_file": 2, "active_file": 6}  # weights read through a map are active pages
    (tmp_path / stat).write_text("".join(f"{prefix}{name} {size * GIB}\n" for name, size in pages.items()))
    assert memory.host_room() == (24 - 13 - 4) * GIB


def test_host_pressure_releases_even_borrowed_flux(card: Card):
    card.capacity, card.host = 44 * GIB, 8 * GIB
    runtime = start()
    runtime.prepare(2048, "a room")
    borrowed = runtime.flux()
    runtime.guided()
    assert borrowed.pipe.device.type != "cuda"
    assert runtime.flux() is not borrowed
    assert card.loads.count("flux") == 2


def test_profile_changes_and_exclusive_pass_restore_lazily(card: Card):
    runtime = start()
    runtime.load()
    inpainter = runtime.flux()
    assert not runtime.native_exclusive(2048)
    card.capacity = 48 * GIB
    assert runtime.native_exclusive(2048)
    runtime.park_for_native()
    assert all(pipe.device.type == "cpu" for pipe in card.pipes)
    runtime.prepare(2048, "a room")
    assert not runtime.resident
    card.capacity = 78 * GIB
    runtime.prepare(2048, "a room")
    assert runtime.resident
    assert runtime.flux() is inpainter
    assert {pipe.name for pipe in card.pipes if pipe.device == DEVICE} == {"orb", "flux", "199/True", "199/False"}


def test_resolution_change_evicts_only_incompatible_refiners(card: Card):
    runtime = start()
    runtime.load()
    runtime.prepare(2032, "a room")
    original = runtime.native()
    runtime.prepare(2032, "a room")
    assert runtime.native() is original
    runtime.prepare(2048, "a room")
    runtime.prepare(2032, "a room")
    assert runtime.native() is not original
    assert card.loads.count("99/False") == 2
    assert card.loads.count("199/True") == 3
    assert card.loads.count("199/False") == 3
    assert card.loads.count("flux") == 1


def test_unload_retires_weights(card: Card):
    runtime = start()
    runtime.load()
    runtime.unload()
    assert not card.pipes
    assert not runtime.resident
    runtime.load()
    assert card.loads.count("orb") == 2
