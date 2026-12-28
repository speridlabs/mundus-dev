from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch
from PIL import Image

import mundus.pipeline
from mundus import CardError, InvalidRequestError, MundusPipeline, Panorama, World
from mundus.memory import GIB
from mundus.model.base import WorldModel
from mundus.types import Splats
from mundus.types.panorama import Resolution

if TYPE_CHECKING:
    from mundus.types.geometry import Geometry

CUDA = torch.device("cuda")


class Card:
    """A card that only counts: what is on it, and what happened, in order."""

    def __init__(self, size: float) -> None:
        self.size = size * GIB
        self.events: list[str] = []
        self.checks: list[tuple] = []

    def check(self, device: torch.device, variant: str, needed: int, *, free: bool = True) -> None:
        self.checks.append((variant, free))
        if self.size < needed:
            raise CardError("the card is too small")


class Painted:
    """Stands for iris-360."""

    def __init__(self, card: Card, repository, revision, device) -> None:
        self.card, self.device, self.held = card, device, 0.0
        self.repository, self.revision = repository, revision
        self.read: set[str] = set()
        self.requests: list[tuple] = []
        self.kept: int | None = None

    def need(self, variant: str) -> float:
        return 40 * GIB if variant in self.read else float("inf")

    def enter(self, variant: str) -> None:
        self.read.add(variant)
        self.held = 17 * GIB

    def leave(self, keep: int = 0) -> None:
        self.held, self.kept = 0.0, keep
        self.card.events.append("iris-360 leaves")

    def to(self, device) -> None:
        self.device = device
        self.card.events.append(f"iris-360 to {device}")

    def __call__(self, variant: str, prompt: str, images, *, seed: int, enhance: bool | None) -> Panorama:
        self.card.events.append(f"paint {variant}")
        self.requests.append((variant, prompt, images, seed, enhance))
        rgb = torch.zeros(1, 3200, 3).expand(1600, -1, -1)
        return Panorama(rgb, prompt=f"rewritten: {prompt}" if prompt else "a seamless panorama")


class Built(WorldModel):
    """Stands for a world model."""

    PEAK = 0
    card: Card
    geometry_maps: Geometry

    def __init__(self, root: Path, device="cuda", *, geometry=None) -> None:
        super().__init__(root, device, geometry=geometry)
        self.bytes = 0.0
        self.requests: list[tuple] = []

    held = property(lambda self: self.bytes)

    def load(self) -> None:
        self.bytes = self.WEIGHTS if self.device.type == "cuda" else 0.0
        self.card.events.append(f"load {self.NAME} on {self.device}")

    def to(self, device: torch.device) -> None:
        self.device = device
        self.card.events.append(f"{self.NAME} to {device}")

    def leave(self) -> None:
        self.bytes = 0.0
        self.card.events.append(f"{self.NAME} leaves")

    def unload(self) -> None:
        self.leave()

    def _build(self, source: Panorama, target: Resolution, prompt: str, iterations: int | None) -> World:
        self.bytes = self.WEIGHTS
        self.card.events.append(f"build {self.NAME}")
        self.requests.append((source.width, target.width, prompt, iterations))
        return World(source, self.geometry_maps, Splats())


@pytest.fixture
def card(monkeypatch: pytest.MonkeyPatch, geometry: Geometry) -> Card:
    """Both variants on a counting card of 96 GiB; a test changes its size."""
    counting = Card(96)

    class Dev(Built, mundus.DevModel):
        WEIGHTS, PEAK = 42 * GIB, 65 * GIB

    class Fast(Built, mundus.FastModel):
        WEIGHTS, PEAK = 2 * GIB, 15 * GIB

    Built.card, Built.geometry_maps = counting, geometry
    monkeypatch.setattr(mundus.pipeline, "MODELS", {"dev": Dev, "fast": Fast})
    monkeypatch.setattr(
        mundus.pipeline,
        "Painter",
        lambda repository, *, revision, device: Painted(counting, repository, revision, device),
    )
    monkeypatch.setattr(mundus.pipeline, "check_card", counting.check)
    monkeypatch.setattr(mundus.pipeline, "check_cuda", lambda: None)
    monkeypatch.setattr("mundus.model.base.check_card", lambda *args: None)
    monkeypatch.setattr("mundus.turns.available", lambda: counting.size)
    monkeypatch.setattr("mundus.model.base.parse_panorama", lambda source, device: source)
    monkeypatch.setattr(WorldModel, "_isolated", lambda self: torch.no_grad())
    monkeypatch.setattr(torch.cuda, "device", lambda device: torch.no_grad())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return counting


@pytest.fixture
def dev(card: Card, repository: Path) -> MundusPipeline:
    return MundusPipeline.from_pretrained(repository, variant="dev")


@pytest.fixture
def fast(card: Card, repository: Path) -> MundusPipeline:
    return MundusPipeline.from_pretrained(repository, variant="fast")


@pytest.fixture
def room(tmp_path: Path) -> Path:
    path = tmp_path / "room.png"
    Image.new("RGB", (2048, 1024), (9, 9, 9)).save(path)
    return path


def test_a_prompt_makes_a_panorama_then_a_world(dev: MundusPipeline, card: Card):
    result = dev("a stone courtyard", seed=7)

    assert card.events == ["paint dev", "build dev"]
    assert dev.turns.painter.requests == [("dev", "a stone courtyard", (), 7, None)]
    assert card.checks == [("dev", False), ("dev", True)]
    assert dev.model.requests == [(3200, 3200, "rewritten: a stone courtyard", None)]
    assert result.panorama.prompt == "rewritten: a stone courtyard"
    assert isinstance(result.world, World)


def test_photographs_alone_make_a_world_with_both_variants(dev: MundusPipeline, fast: MundusPipeline, room: Path):
    for pipeline in (dev, fast):
        pipeline(images=(path for path in [room, str(room)]), seed=7)
        ((variant, prompt, images, *_),) = pipeline.turns.painter.requests
        assert (variant, prompt, len(images)) == (pipeline.variant.name, "", 2)
        assert "conformed from 2048 x 1024" in images[0].note
    assert dev.model.requests == [(3200, 3200, "a seamless panorama", None)]


def test_one_photograph_needs_no_list(fast: MundusPipeline):
    fast("a room", images=Image.new("RGB", (640, 480)), enhance=True)
    ((_, prompt, images, _, enhance),) = fast.turns.painter.requests
    assert (prompt, len(images), enhance) == ("a room", 1, True)


def test_a_photograph_in_the_home_folder_is_found(fast: MundusPipeline, room: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HOME", str(room.parent))
    fast(images=["~/room.png"])
    fast(panorama="~/room.png")
    assert len(fast.model.requests) == 2


def test_a_panorama_of_your_own_skips_iris_360(dev: MundusPipeline, card: Card, room: Path):
    result = dev(panorama=room, prompt=" a room ", iterations=3, resolution="2k")
    assert card.events == ["build dev"]
    assert dev.model.requests == [(2048, 2048, "a room", 3)]
    assert result.panorama.width == 2048
    assert int(result.panorama.rgb[0, 0, 0] * 255) == 9


def test_the_two_steps_run_one_by_one(dev: MundusPipeline, fast: MundusPipeline):
    panorama = fast.panorama("a quiet lake", images=None, seed=7, enhance=None)
    assert fast(panorama=panorama, prompt=panorama.prompt).panorama is panorama
    dev(panorama=panorama)
    dev(panorama=panorama, prompt="my own words")
    assert [request[2] for request in dev.model.requests] == ["rewritten: a quiet lake", "my own words"]


@pytest.mark.parametrize("prompt", ["", "  \n"])
def test_dev_asks_for_a_prompt_with_your_panorama_and_fast_does_not(
    dev: MundusPipeline, fast: MundusPipeline, room: Path, prompt: str
):
    with pytest.raises(InvalidRequestError, match=r"'dev' needs a prompt with your panorama.*'fast' needs none"):
        dev(prompt, panorama=room)
    fast(prompt, panorama=room)


@pytest.mark.parametrize(
    ("request_", "says"),
    [
        ({}, "give a prompt, photographs.*or a panorama"),
        ({"prompt": "   "}, "give a prompt"),
        ({"images": []}, "give a prompt"),
        ({"prompt": 7}, "a prompt is a text, not int"),
        ({"images": ["nothing.jpg"]}, "there is no photograph nothing.jpg"),
        ({"images": [__file__]}, "test_pipeline.py cannot be used: not a readable image"),
        ({"images": [Image.new("RGB", (640, 480)), Image.new("RGB", (9, 9))]}, "photograph 2 cannot be used"),
        ({"images": [Image.new("RGB", (64, 64))] * 5}, "at most 4 photographs, not 5"),
        ({"panorama": "nothing.png", "prompt": "a room"}, "there is no file nothing.png"),
        ({"panorama": Image.new("RGB", (64, 64)), "prompt": "a room"}, "twice as wide"),
        ({"panorama": Image.new("RGB", (1024, 512)), "prompt": "a room"}, "1024 x 512 pixels.*at least 2048 x 1024"),
        ({"prompt": "a room", "resolution": "8k"}, "resolution is 'auto', '2k', '4k' or an even width"),
        ({"prompt": "a room", "resolution": 3001}, "resolution is 'auto', '2k', '4k' or an even width"),
        ({"prompt": "a room", "iterations": 0}, "iterations is the most camera moves"),
        ({"prompt": "a room", "iterations": True}, "iterations is the most camera moves"),
    ],
)
def test_requests_that_cannot_be_served_stop_before_any_work(dev: MundusPipeline, card: Card, request_, says: str):
    with pytest.raises(InvalidRequestError, match=says):
        dev(**request_)
    assert not card.events


def test_photographs_and_a_panorama_do_not_go_together(fast: MundusPipeline, card: Card, room: Path):
    with pytest.raises(InvalidRequestError, match="photographs or a panorama, not both"):
        fast(images=[room], panorama=room)
    assert not card.events


def test_fast_does_not_walk(fast: MundusPipeline):
    with pytest.raises(InvalidRequestError, match="'fast' does not walk"):
        fast("a room", iterations=4)


def test_an_unknown_variant_names_the_published_ones(repository: Path):
    with pytest.raises(InvalidRequestError, match="the published variants are dev, fast"):
        MundusPipeline.from_pretrained(repository, variant="other")


@pytest.mark.parametrize(
    ("size", "events"),
    [
        (96, ["paint dev", "build dev", "paint dev", "build dev"]),
        (80, ["paint dev", "iris-360 leaves", "build dev", "dev leaves", "paint dev", "iris-360 leaves", "build dev"]),
    ],
)
def test_models_take_turns_only_when_they_do_not_fit_together(
    dev: MundusPipeline, card: Card, size: int, events: list[str]
):
    card.size = size * GIB
    dev("a room")
    dev("a room")
    assert card.events == events


def test_iris_360_leaves_the_host_memory_the_walk_wants(dev: MundusPipeline, card: Card):
    card.size = 80 * GIB
    dev("a room")
    assert dev.turns.painter.kept == mundus.DevModel.HOST > mundus.FastModel.HOST == 0


def test_a_card_without_room_is_refused_before_the_panorama(dev: MundusPipeline, card: Card):
    card.size = 20 * GIB
    with pytest.raises(CardError, match="too small"):
        dev("a room")
    assert not card.events


@pytest.mark.parametrize("error", [CardError("no memory left"), RuntimeError("the compiler is missing")])
def test_a_panorama_already_made_is_not_lost(dev: MundusPipeline, monkeypatch: pytest.MonkeyPatch, error: Exception):
    def fail(*args):
        raise error

    monkeypatch.setattr(dev.model, "_build", fail)
    with pytest.raises(type(error)) as stop:
        dev("a room")
    assert stop.value.panorama.prompt == "rewritten: a room"
    assert CardError("another").panorama is None


def test_variants_that_share_hold_one_depth_model_and_know_each_other(
    fast: MundusPipeline, card: Card, repository: Path
):
    dev = MundusPipeline.from_pretrained(repository, variant="dev", share=fast)
    assert dev.turns is fast.turns
    assert dev.model.geometry is fast.model.geometry
    card.size = 60 * GIB
    dev(panorama=Panorama(torch.zeros(1024, 2048, 3)), prompt="a room")
    fast("a room")
    assert card.events == ["build dev", "dev leaves", "paint fast", "build fast"]
    with pytest.raises(InvalidRequestError, match="already loaded"):
        MundusPipeline.from_pretrained(repository, variant="dev", share=fast)


def test_a_card_too_small_for_the_second_variant_is_refused_before_the_download(
    fast: MundusPipeline, card: Card, monkeypatch: pytest.MonkeyPatch
):
    card.size = 16 * GIB
    monkeypatch.setattr(mundus.pipeline, "locate", lambda *args: pytest.fail("downloaded"))
    with pytest.raises(CardError):
        MundusPipeline.from_pretrained(variant="dev", share=fast)
    assert set(fast.turns.models) == {"fast"}


def test_a_second_variant_that_fails_to_load_can_be_loaded_again(
    card: Card, repository: Path, monkeypatch: pytest.MonkeyPatch
):
    fast = MundusPipeline.from_pretrained(repository, variant="fast", device="cuda")
    kind = mundus.pipeline.MODELS["dev"]
    with monkeypatch.context() as patch:
        patch.setattr(kind, "load", lambda self: (_ for _ in ()).throw(CardError("no room")))
        with pytest.raises(CardError, match="no room"):
            MundusPipeline.from_pretrained(repository, variant="dev", share=fast)
    assert set(fast.turns.models) == {"fast"}

    dev = MundusPipeline.from_pretrained(repository, variant="dev", share=fast)

    assert fast.turns.models["dev"] is dev.model


def test_a_second_variant_on_a_named_card_waits_for_room(card: Card, repository: Path):
    card.size = 48 * GIB
    fast = MundusPipeline.from_pretrained(repository, variant="fast", device="cuda")
    card.events.clear()
    MundusPipeline.from_pretrained(repository, variant="dev", share=fast)
    assert card.events == ["fast leaves", "iris-360 leaves", "load dev on cuda"]


@pytest.mark.parametrize("option", [{"device": "cuda:1"}, {"iris_repository": "someone/else"}, {"iris_revision": "v2"}])
def test_sharing_leaves_the_settled_options_out(fast: MundusPipeline, repository: Path, option: dict):
    with pytest.raises(InvalidRequestError, match="leave the other options out"):
        MundusPipeline.from_pretrained(repository, variant="dev", share=fast, **option)


@pytest.mark.parametrize("device", ["banana", "mps", "cuda:x"])
def test_an_unknown_device_is_refused(card: Card, repository: Path, fast: MundusPipeline, device: str):
    for ask in (fast.to, lambda name: MundusPipeline.from_pretrained(repository, device=name)):
        with pytest.raises(InvalidRequestError, match="device is 'auto', 'cuda', 'cuda:N' or 'cpu'"):
            ask(device)


def test_a_pipeline_read_into_host_memory_moves_once(card: Card, repository: Path):
    fast = MundusPipeline.from_pretrained(repository, variant="fast", device="cpu")
    dev = MundusPipeline.from_pretrained(repository, variant="dev", share=fast)
    assert card.events == ["load fast on cpu", "load dev on cpu"]
    card.events.clear()

    assert dev.to("cuda") is dev

    assert card.events == ["iris-360 to cuda", "fast to cuda", "dev to cuda"]
    assert fast.model.device == dev.model.device == CUDA


@pytest.mark.parametrize("device", ["cuda", "cuda:0", torch.device("cuda", 0)])
def test_moving_an_automatic_pipeline_to_its_card_moves_nothing(fast: MundusPipeline, card: Card, device):
    fast("a room")
    card.events.clear()
    assert fast.to(device) is fast
    assert not card.events
    assert fast.turns.painter.device == "auto"


def test_without_a_card_nothing_is_downloaded(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(mundus.pipeline, "locate", lambda *args: pytest.fail("downloaded"))
    for device in ("auto", "cuda", "cpu"):
        with pytest.raises(CardError, match="NVIDIA card with CUDA, and none was found"):
            MundusPipeline.from_pretrained(variant="fast", device=device)


def test_a_small_card_is_told_what_dev_needs(monkeypatch: pytest.MonkeyPatch):
    small = SimpleNamespace(name="RTX 5080", total_memory=int(15.5 * GIB))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: small)
    monkeypatch.setattr(mundus.pipeline, "locate", lambda *args: pytest.fail("downloaded"))
    with pytest.raises(CardError, match=r"'dev' needs 21 GiB.*RTX 5080.*15\.5 GiB.*a card of 24 GB or more"):
        MundusPipeline.from_pretrained(variant="dev")


def test_a_busy_card_is_told_what_is_free(monkeypatch: pytest.MonkeyPatch):
    from mundus.memory import check_card

    card = SimpleNamespace(name="L40S", total_memory=int(47.5 * GIB))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: card)
    monkeypatch.setattr(torch.cuda, "device", lambda device: torch.no_grad())
    monkeypatch.setattr("mundus.memory.available", lambda: 28 * GIB)
    with pytest.raises(CardError, match=r"'dev' needs 29 GiB.* 28\.0 GiB are free: close what else"):
        check_card(CUDA, "dev", 29 * GIB)
    check_card(CUDA, "dev", 29 * GIB, free=False)
    check_card(CUDA, "fast", 0)


def test_a_world_is_not_built_in_host_memory(repository: Path):
    model = mundus.FastModel(repository, "cpu")
    with pytest.raises(CardError, match=r"this pipeline is on cpu: move it with pipeline\.to"):
        model(torch.zeros(1024, 2048, 3))
