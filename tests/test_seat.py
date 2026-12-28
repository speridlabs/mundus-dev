from pathlib import Path
from weakref import ref

import pytest
import torch
from torch import nn

from mundus import memory
from mundus.dev.generate import flux
from mundus.seat import Seat

CPU = torch.device("cpu")


class Vae(nn.Linear):
    def enable_slicing(self) -> None:
        pass


class Pipeline(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transformer = nn.Linear(3, 3, dtype=torch.bfloat16)
        self.text_encoder = nn.Linear(3, 3)
        self.text_encoder_2 = nn.Linear(3, 3)
        self.text_encoder_2.weight = self.text_encoder.weight
        self.vae = Vae(3, 3)
        self.transformer.register_buffer("step", torch.zeros(1), persistent=False)


@pytest.fixture
def seat(monkeypatch: pytest.MonkeyPatch) -> Seat[flux.FluxFillInpainter]:
    monkeypatch.setattr(memory, "host_room", lambda: 1024)
    monkeypatch.setattr(flux, "_load_pipeline", lambda root: Pipeline())
    return Seat(lambda model: model.pipe, immutable=("transformer", "text_encoder", "text_encoder_2", "vae"))


def create() -> flux.FluxFillInpainter:
    return flux.FluxFillInpainter(Path())


def pipeline(model: flux.FluxFillInpainter) -> Pipeline:
    assert isinstance(model.pipe, Pipeline)
    return model.pipe


def test_repeated_parking_reuses_host_parameters_only(seat: Seat[flux.FluxFillInpainter]) -> None:
    model = seat.activate(CPU, create)
    pipe = pipeline(model)
    parameters = tuple(pipe.parameters())
    expected = [param.detach().clone() for param in parameters]
    assert not seat._hosts
    seat.park()
    pointers = [param.data_ptr() for param in parameters]
    assert len(seat._hosts) == len(parameters) == 7
    assert all(not host.requires_grad for host in seat._hosts.values())

    for step in (1, 2):
        assert seat.activate(CPU, create) is model
        for param, pointer, value in zip(parameters, pointers, expected, strict=True):
            assert param.data_ptr() != pointer
            torch.testing.assert_close(param, value)
        pipe.transformer.get_buffer("step").fill_(step)
        with torch.no_grad():
            pipe.transformer.weight.zero_()
        seat.park()
        assert [param.data_ptr() for param in pipe.parameters()] == pointers
        assert pipe.text_encoder.weight is pipe.text_encoder_2.weight is parameters[2]
        assert pipe.transformer.get_buffer("step").item() == step
        torch.testing.assert_close(pipe.transformer.weight, expected[0])


def test_host_copies_are_not_counted_again(seat: Seat[flux.FluxFillInpainter], monkeypatch: pytest.MonkeyPatch) -> None:
    model = seat.activate(CPU, create)
    seat.park()
    seat.activate(CPU, create)
    monkeypatch.setattr(Seat, "gpu_bytes", 160)
    monkeypatch.setattr(memory, "host_room", lambda: 10)

    seat.park()

    assert seat.model is model
    assert not seat.active


def test_host_pressure_drops_idle_copies_without_reading_again(
    seat: Seat[flux.FluxFillInpainter], monkeypatch: pytest.MonkeyPatch
) -> None:
    model = seat.activate(CPU, create)
    seat.park()
    copy = ref(next(iter(seat._hosts.values())))
    monkeypatch.setattr(memory, "host_room", lambda: 0)

    assert seat.activate(CPU, create) is model

    assert copy() is None
    assert seat.active
    assert not seat._hosts


def test_no_room_in_host_memory_drops_the_model_and_reads_it_again(
    seat: Seat[flux.FluxFillInpainter], monkeypatch: pytest.MonkeyPatch
) -> None:
    borrowed = seat.activate(CPU, create)
    monkeypatch.setattr(Seat, "gpu_bytes", 160)
    monkeypatch.setattr(memory, "host_room", lambda: 100)

    seat.park()

    assert pipeline(borrowed).transformer.weight.is_meta
    assert not seat._hosts
    assert seat.activate(CPU, create) is not borrowed


def test_a_model_read_early_waits_in_host_memory(seat: Seat[flux.FluxFillInpainter]) -> None:
    seat.read(create)
    early = seat.model
    seat.read(create)

    assert not seat.active
    assert seat.gpu_bytes == 0
    assert seat.activate(CPU, create) is early


@pytest.mark.parametrize("restore", [False, True])
def test_discard_releases_copies_and_model(seat: Seat[flux.FluxFillInpainter], restore: bool) -> None:
    model = ref(seat.activate(CPU, create))
    seat.park()
    if restore:
        seat.activate(CPU, create)
    copy = ref(next(iter(seat._hosts.values())))

    seat.discard()

    assert model() is None
    assert copy() is None


def test_a_model_that_does_not_fit_stays_in_host_memory(
    seat: Seat[flux.FluxFillInpainter], monkeypatch: pytest.MonkeyPatch
) -> None:
    seat.read(create)
    model = seat.model
    assert model is not None
    moves = []

    def move(device: torch.device) -> None:
        moves.append(device.type)
        if device.type == "cuda":
            raise torch.OutOfMemoryError

    monkeypatch.setattr(pipeline(model), "to", move)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    seat.place(torch.device("cuda"))

    assert moves == ["cuda", "cpu"]
    assert seat.model is model
    assert not seat.active


def test_placing_a_model_that_was_not_read_does_nothing(seat: Seat[flux.FluxFillInpainter]) -> None:
    seat.place(CPU)
    assert seat.model is None
