from __future__ import annotations

from types import SimpleNamespace

import iris360
import pytest
import torch
from iris360.errors import IncompatibleWeightsError
from iris360.errors import InvalidRequestError as Refused
from iris360.recipe import REFERENCE_ONLY
from torch import nn

from mundus import memory, painter
from mundus.errors import CardError, InvalidRequestError, WeightsError
from mundus.memory import GIB
from mundus.painter import Painter


class Model(nn.Module):
    """The parts of an iris-360 model the painter reads."""

    def __init__(self, *, plan: SimpleNamespace | None = None, offload=None) -> None:
        super().__init__()
        self.denoiser = nn.Linear(2, 2)
        self.denoiser.device = torch.device("cpu")
        self.decoder = SimpleNamespace(tiled=False)
        self.memory, self.offload = plan, offload
        self.recipe = SimpleNamespace(width=3200, max_references=4)
        self.writes = True

    def memory_planner(self, weights, *, revision, enhancer):
        return SimpleNamespace(need=lambda residence, *, tiled, width, photographs: 50.0)

    def enable_vae_tiling(self) -> None:
        self.decoder.tiled = True

    def disable_model_cpu_offload(self) -> None:
        self.memory = self.offload = None


def plan(needed: float, total: float, transformer: float = 9) -> SimpleNamespace:
    weights = SimpleNamespace(transformer=transformer)
    return SimpleNamespace(needed=needed, total=total, planner=SimpleNamespace(weights=weights))


class Loader:
    """Stands for iris-360's loader: what was asked of it, and the models it hands out next."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.next: list[Model] = []

    def __call__(self, repository, **options) -> SimpleNamespace:
        self.calls.append({"repository": repository, **options})
        return SimpleNamespace(model=self.next.pop(0) if self.next else Model())


@pytest.fixture
def loader(monkeypatch: pytest.MonkeyPatch) -> Loader:
    stand_in = Loader()
    monkeypatch.setattr(iris360.Iris360Pipeline, "from_pretrained", stand_in)
    return stand_in


def test_a_variant_is_read_once_when_it_is_first_needed(loader: Loader):
    iris = Painter("local", revision="v1")
    assert iris.need("fast") == float("inf")
    assert not loader.calls
    iris.enter("fast")
    iris.enter("fast")
    assert loader.calls == [
        {"repository": "local", "variant": "fast", "revision": "v1", "device": "auto", "share": None}
    ]


def test_a_second_variant_shares_the_parts_of_the_first(loader: Loader):
    first = Model(plan=plan(48, 80))
    first.decoder.tiled = True
    loader.next.append(first)
    iris = Painter()
    shared = iris.enter("fast")
    second = iris.enter("dev")
    assert loader.calls[1]["share"] is shared
    assert loader.calls[1]["device"] == torch.device("cpu")
    assert second.model.decoder.tiled
    assert set(iris.pipelines) == {"fast", "dev"}


@pytest.mark.parametrize("first", [Model(plan=plan(15, 16), offload="cuda"), Model(plan=plan(40, 47))])
def test_a_card_too_small_for_two_variants_holds_one_at_a_time(loader: Loader, first: Model):
    loader.next.append(first)
    iris = Painter()
    iris.enter("fast")
    iris.enter("dev")
    assert loader.calls[1]["share"] is None
    assert loader.calls[1]["device"] == "auto"
    assert set(iris.pipelines) == {"dev"}


def test_the_memory_of_a_request_comes_from_iris_360s_own_plan(loader: Loader):
    loader.next.append(Model(plan=plan(30, 80)))
    iris = Painter()
    iris.enter("fast")
    assert iris.need("fast") == 30 * GIB
    iris.to("cpu")
    assert iris.need("fast") == 50 * GIB
    assert iris.device == "cpu"


def test_leaving_without_room_in_host_memory_drops_the_model(loader: Loader, monkeypatch: pytest.MonkeyPatch):
    iris = Painter()
    iris.enter("fast")
    monkeypatch.setattr(painter, "host_room", lambda: -1)
    iris.leave()
    assert not iris.pipelines
    iris.enter("fast")
    assert len(loader.calls) == 2


def test_leaving_gives_way_to_what_the_next_step_wants_of_host_memory(loader: Loader, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(painter, "host_room", lambda: 50 * GIB)
    iris = Painter()
    iris.enter("fast")
    iris.leave(40 * GIB)
    assert iris.pipelines
    iris.leave(51 * GIB)
    assert not iris.pipelines


def painted(text: str) -> iris360.Panorama:
    prompt = iris360.EnhancedPrompt(text, text, rewritten=bool(text), reason="")
    rgb = torch.full((4, 8, 3), 0.5)
    return iris360.Panorama(rgb, torch.zeros(1), notes=("a photograph was cropped",), prompt=prompt)


@pytest.mark.parametrize(("text", "told"), [("a long description", "a long description"), ("", REFERENCE_ONLY)])
def test_a_panorama_carries_what_iris_360_was_told(monkeypatch: pytest.MonkeyPatch, text: str, told: str):
    iris = Painter()
    asked = []

    def run(prompt, **options):
        asked.append((prompt, options))
        return painted(text)

    monkeypatch.setattr(iris, "enter", lambda variant: run)
    panorama = iris("dev", "a lake", ("a.jpg",), seed=7, enhance=None)
    assert asked == [("a lake", {"images": ("a.jpg",), "seed": 7, "enhance": None})]
    assert panorama.prompt == told
    assert panorama.notes == ("a photograph was cropped",)
    assert panorama.pixels is not None
    assert panorama.pixels.unique().tolist() == [128]


@pytest.mark.parametrize(
    ("raised", "expected", "says"),
    [
        (Refused("at most 4 photographs"), InvalidRequestError, "iris-360: at most 4 photographs"),
        (IncompatibleWeightsError("lacks vae/"), WeightsError, "lacks vae/"),
        (torch.OutOfMemoryError("CUDA out of memory"), CardError, r"while iris-360 made the panorama.*12\.0 GiB"),
    ],
)
def test_what_iris_360_refuses_is_one_of_our_errors(monkeypatch: pytest.MonkeyPatch, raised, expected, says: str):
    def fail(*args, **kwargs):
        raise raised

    iris = Painter()
    monkeypatch.setattr(iris, "enter", lambda variant: fail)
    monkeypatch.setattr(painter, "available", lambda: 12 * GIB)
    with pytest.raises(expected, match=says):
        iris("dev", "a lake", (), seed=0, enhance=None)


def test_a_card_too_small_for_iris_360_is_a_card_error(monkeypatch: pytest.MonkeyPatch):
    def refuse(*args, **kwargs):
        raise Refused("this card has 11.6 GiB")

    monkeypatch.setattr(iris360.Iris360Pipeline, "from_pretrained", refuse)
    with pytest.raises(CardError, match=r"iris-360: this card has 11\.6 GiB"):
        Painter().enter("fast")


@pytest.mark.gpu
def test_weights_leave_the_card_and_come_back():
    model = nn.Sequential(nn.Linear(64, 64), nn.BatchNorm1d(64), nn.Linear(64, 64)).cuda()
    model[2].weight = model[0].weight
    model.append(nn.Linear(4, 4))  # lives in host memory, and stays there
    expected = {name: tensor.cpu().clone() for name, tensor in model.state_dict().items()}
    parked = memory.CardTensors()
    held = sum(tensor.nbytes for _, _, tensor in memory.on_card([model]))
    assert parked.missing([model]) == held > 0

    for _ in range(2):
        parked.leave([model])
        assert not list(memory.on_card([model]))
        assert parked.missing([model]) == 0
        parked.enter([model])
        assert sum(tensor.nbytes for _, _, tensor in memory.on_card([model])) == held
        assert model[2].weight is model[0].weight
        assert model[3].weight.device.type == "cpu"
        for name, tensor in model.state_dict().items():
            assert torch.equal(tensor.cpu(), expected[name])
