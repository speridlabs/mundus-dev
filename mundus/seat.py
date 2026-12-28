"""A model's seat on the card: read once, brought in when it is needed, parked in host memory when it is not."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, Self

import torch

from mundus import memory

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

type _Hosts = dict[torch.nn.Parameter, torch.Tensor]


class Seat[Model]:
    """Where one model's weights are: on the card, in host memory, or not read yet.

    Args:
        module: Returns the part of the model that holds the weights.
        immutable: Names of the components whose weights never change. They keep a copy in host memory once the model
            has left the card, so leaving it again costs nothing.
    """

    def __init__(self, module: Callable[[Model], _Movable], *, immutable: tuple[str, ...] = ()) -> None:
        """Initialize; the class docstring describes the arguments."""
        self.module = module
        self._immutable = immutable
        self._hosts: _Hosts = {}
        self.model: Model | None = None
        self.active = False

    @property
    def gpu_bytes(self) -> int:
        """Bytes of the card the model takes now."""
        if self.model is None or not self.active:
            return 0
        return sum(tensor.nbytes for tensor in _tensors(self.module(self.model)) if tensor.device.type == "cuda")

    def read(self, create: Callable[[], Model]) -> None:
        """Read the model into host memory now, unless it was read before.

        Args:
            create: Reads the model.
        """
        if self.model is None:
            self.model = create()

    def activate(self, device: torch.device, create: Callable[[], Model]) -> Model:
        """Return the model on the card, reading it or bringing it back when it is not there.

        Args:
            device: The card.
            create: Reads the model when it is in neither memory.

        Returns:
            The model.
        """
        model = self.model
        if model is None or not self.active:
            self.model = None
            model = create() if model is None else model
            self._restore(self.module(model), device)
            self.model = model
            self.active = True
        if self._hosts and not memory.host_room():
            self._release_hosts()
        return model

    def park(self) -> None:
        """Move the model to host memory, or drop it when there is no room; it is then read again when needed."""
        if self.model is None or not self.active:
            return
        room = memory.host_room()
        required = 0 if self._hosts else self.gpu_bytes
        if room < required:
            self.discard(evict=True)
            return
        model = self.model
        module = self.module(model)
        self.model = None
        self.active = False
        hosts, self._hosts = self._hosts, {}
        if self._immutable and not hosts:
            hosts = self._back_parameters(module, room)
        for parameter, host in hosts.items():
            parameter.data = host
        module.to(torch.device("cpu"))
        self._hosts = hosts
        self.model = model

    def place(self, device: torch.device) -> None:
        """Move the model where it is told to live, without asking the card anything.

        A model that does not fit on the card stays in host memory, and is brought in when it is needed.

        Args:
            device: The card, or the processor.
        """
        if self.model is None:
            return
        module = self.module(self.model)
        self._release_hosts()
        try:
            module.to(device)
            self.active = device.type == "cuda"
        except torch.OutOfMemoryError:
            module.to(torch.device("cpu"))
            self.active = False
            torch.cuda.empty_cache()

    def discard(self, *, evict: bool = False) -> None:
        """Forget the model.

        Args:
            evict: Free its memory now, even if something else still refers to it.
        """
        if self.model is not None and (evict or (self._hosts and not self.active)):
            self.module(self.model).to(torch.device("meta"))
        self.model = None
        self.active = False
        self._release_hosts()

    def _restore(self, module: _Movable, device: torch.device) -> None:
        hosts, self._hosts = self._hosts, {}
        for parameter, host in hosts.items():
            parameter.data = host.to(device, non_blocking=True, copy=True)
        module.to(device)
        if hosts and device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        self._hosts = hosts

    @torch.no_grad()
    def _back_parameters(self, module: _Movable, room: int) -> _Hosts:
        parameters = dict.fromkeys(
            parameter
            for name in self._immutable
            if isinstance(component := getattr(module, name, None), torch.nn.Module)
            for parameter in component.parameters()
        )
        if not parameters:
            return {}
        device = next(iter(parameters)).device
        pinned = device.type == "cuda" and sum(1 << (param.nbytes - 1).bit_length() for param in parameters) <= room
        hosts = {
            param: torch.empty_like(param, device="cpu", pin_memory=pinned).copy_(param, non_blocking=pinned)
            for param in parameters
        }
        if pinned:
            torch.cuda.current_stream(device).synchronize()
        return hosts

    def _release_hosts(self) -> None:
        if not self._hosts:
            return
        self._hosts.clear()
        if torch.cuda.is_initialized():
            torch._C._host_emptyCache()


def _tensors(module: object) -> Iterable[torch.Tensor]:
    """Return every tensor of a module, or of the modules of a diffusers pipeline, once each."""
    parts = [module] if isinstance(module, torch.nn.Module) else getattr(module, "components", {}).values()
    modules = [part for part in parts if isinstance(part, torch.nn.Module)]
    return {id(tensor): tensor for part in modules for tensor in (*part.parameters(), *part.buffers())}.values()


class _Movable(Protocol):
    def to(self, device: torch.device, /) -> Self: ...
