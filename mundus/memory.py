"""The memory of the card and of the machine, and a model's tensors that step off the card and back.

A request runs two models one after the other: iris-360 makes the panorama, then Mundus builds the world. On most cards
they do not fit together, so the one that waits keeps its weights in host memory (`CardTensors`).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

import torch

from mundus.errors import CardError

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from torch import nn

GIB: Final = 2**30

HOST_MARGIN: Final = 4 * GIB
"""Host memory left to the rest of the machine."""

PINNED_BUFFER: Final = GIB
"""Bytes of a buffer of pinned host memory; a power of two."""

PINNED_ALIGNMENT: Final = 64
"""Bytes at which each weight starts in its buffer."""

LIMITS: Final = (
    ("memory.max", "memory.current", "memory.stat", ""),
    ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes", "memory/memory.stat", "total_"),
)
"""For both versions of control groups: the files that hold a container's memory limit, its use and what the use is made
of, and what the names in the last one start with."""

FILE_PAGES: Final = ("inactive_file", "active_file")
"""The part of the use that is only files kept in memory after they were read. The system gives it back when memory is
needed: weights that were just read are nearly all of it."""


def available() -> int:
    """Return the bytes of the current card this process may use: free ones and those it already holds."""
    free, total = torch.cuda.mem_get_info()
    limit = int(total * torch.cuda.memory.get_per_process_memory_fraction())
    return min(limit, free + torch.cuda.memory_reserved())


def room() -> int:
    """Return the bytes of the current card this process may still allocate."""
    return max(0, available() - torch.cuda.memory_allocated())


def avoid_fragments() -> None:
    """Let the card's memory grow in place from now on, in the whole process, instead of in blocks of fixed size.

    On a card with little to spare, the free memory between two fixed blocks is too small for the largest activations
    of a walk: it ran out with 11 of 23 GiB free. Results do not change.
    """
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")


def host_room() -> int:
    """Return the bytes of host memory this process may still use, `HOST_MARGIN` left out."""
    with Path("/proc/meminfo").open(encoding="ascii") as stats:
        free = next(int(line.split()[1]) * 1024 for line in stats if line.startswith("MemAvailable:"))
    group = Path("/sys/fs/cgroup")
    for limit_file, usage_file, stat_file, prefix in LIMITS:
        if not (group / limit_file).is_file():
            continue
        limit = (group / limit_file).read_text(encoding="ascii").strip()
        if limit != "max":
            used = int((group / usage_file).read_text(encoding="ascii"))
            free = min(free, int(limit) - used + _file_pages(group / stat_file, prefix))
    return max(0, free - HOST_MARGIN)


def _file_pages(stat_file: Path, prefix: str) -> int:
    """Return the bytes of a container's memory that are only files it read."""
    if not stat_file.is_file():
        return 0
    lines = (line.split() for line in stat_file.read_text(encoding="ascii").splitlines())
    amounts = {name: int(amount) for name, amount in lines}
    return sum(amounts.get(f"{prefix}{name}", 0) for name in FILE_PAGES)


def host_copies(weights: Iterable[torch.Tensor]) -> list[torch.Tensor]:
    """Copy weights into host memory, pinned when there is room: the card then reads them at full speed.

    PyTorch rounds each pinned allocation up to a power of two, which for weights one by one is over half as much again.
    Here they share buffers of `PINNED_BUFFER` bytes, so next to nothing is lost.

    Args:
        weights: The weights, on a card or not.

    Returns:
        The copies, in the same order.
    """
    weights = list(weights)
    pinned = torch.cuda.is_available() and host_room() >= sum(weight.nbytes for weight in weights) + PINNED_BUFFER
    copies: list[torch.Tensor] = []
    buffer, used = torch.empty(0, dtype=torch.uint8), 0
    for weight in weights:
        if not pinned or weight.nbytes > PINNED_BUFFER:
            copies.append(torch.empty_like(weight, device="cpu").copy_(weight))
            continue
        if used + weight.nbytes > buffer.nbytes:
            buffer, used = torch.empty(PINNED_BUFFER, dtype=torch.uint8, pin_memory=True), 0
        part = buffer[used : used + weight.nbytes].view(weight.dtype).view(weight.shape)
        copies.append(part.copy_(weight))
        used += -(-weight.nbytes // PINNED_ALIGNMENT) * PINNED_ALIGNMENT
    return copies


def check_cuda() -> None:
    """Refuse a machine without a CUDA card, where not even the code of the depth model loads.

    Raises:
        CardError: There is no card, or PyTorch cannot use it.
    """
    if not torch.cuda.is_available():
        msg = "Mundus runs on an NVIDIA card with CUDA, and none was found"
        raise CardError(msg)


def check_card(device: torch.device, variant: str, needed: int, *, free: bool = True) -> None:
    """Refuse to build a world off the card, or on one without the memory a variant needs, before any work.

    Args:
        device: Where the model is.
        variant: The variant's name, for the message.
        needed: Bytes the variant needs at once; 0 when no lower limit is known.
        free: Also ask that they are free now, or held by this process.

    Raises:
        CardError: The device is not a CUDA card or it has too little memory; the message says what the variant needs.
    """
    if device.type != "cuda":
        msg = f"worlds are built on an NVIDIA card, and this pipeline is on {device}: move it with pipeline.to('cuda')"
        raise CardError(msg)
    check_cuda()
    card = torch.cuda.get_device_properties(device)
    if card.total_memory < needed:
        msg = (
            f"variant {variant!r} needs {needed / GIB:.0f} GiB of free memory on the card, and this one ({card.name}) "
            f"has {card.total_memory / GIB:.1f} GiB in all: use a card of 24 GB or more, or variant='fast'"
        )
        raise CardError(msg)
    if not needed or not free:
        return
    with torch.cuda.device(device):
        check_room(available(), variant, needed)


def check_room(usable: int, variant: str, needed: int) -> None:
    """Refuse a variant that needs more of the card than this process may use now.

    Args:
        usable: Bytes this process may use.
        variant: The variant's name, for the message.
        needed: Bytes the variant needs at once.

    Raises:
        CardError: There is less room than that.
    """
    if usable < needed:
        msg = (
            f"variant {variant!r} needs {needed / GIB:.0f} GiB of free memory on the card and {usable / GIB:.1f} GiB "
            "are free: close what else uses the card, or use a larger one"
        )
        raise CardError(msg)


def current_card(device: torch.device) -> bool:
    """Say whether a device is the card in use now, with or without its number."""
    return device.type == "cuda" and device.index in (None, torch.cuda.current_device())


class CardTensors:
    """The weights some models keep on the card, and their copies in host memory while something else has it.

    Unlike a `mundus.seat.Seat`, it leaves each weight where the model's own placement put it: what already lives in
    host memory is not touched. The copies are made the first time the weights leave the card and kept.

    Example:
        >>> parked = CardTensors()  # doctest: +SKIP
        >>> parked.leave([model])  # doctest: +SKIP
        >>> parked.enter([model])  # doctest: +SKIP
    """

    def __init__(self) -> None:
        """Initialize; nothing has left the card yet."""
        self._copies: dict[tuple[int, str], torch.Tensor] = {}
        self._away: dict[tuple[int, str], torch.device] = {}

    def missing(self, modules: Iterable[nn.Module]) -> int:
        """Return the bytes of host memory that leaving the card would take: the weights without a copy yet."""
        return sum(tensor.nbytes for key, _, tensor in on_card(modules) if key not in self._copies)

    @torch.inference_mode()
    def leave(self, modules: Iterable[nn.Module]) -> None:
        """Move the weights of these modules off the card, into host memory.

        Args:
            modules: The modules. Their weights must not change after they are read.
        """
        found = list(on_card(modules))
        pinned = bool(found) and host_room() >= 2 * self.missing(modules)
        for key, owner, tensor in found:
            if key not in self._copies:
                self._copies[key] = torch.empty_like(tensor, device="cpu", pin_memory=pinned).copy_(tensor)
            self._away[key] = tensor.device
            _place(owner, key[1], self._copies[key])
        if found:
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def enter(self, modules: Iterable[nn.Module]) -> None:
        """Bring the weights of these modules that left back to the card.

        Args:
            modules: The modules.
        """
        for module in modules:
            for owner in module.modules():
                for name in (*owner._parameters, *owner._buffers):
                    home = self._away.pop((id(owner), name), None)
                    if home is not None:
                        _place(owner, name, self._copies[id(owner), name].to(home))

    def forget(self) -> None:
        """Drop the copies, after the modules moved by other means."""
        self._copies.clear()
        self._away.clear()


def on_card(modules: Iterable[nn.Module]) -> Iterator[tuple[tuple[int, str], nn.Module, torch.Tensor]]:
    """List the weights of some modules that are on a card, once each.

    Args:
        modules: The modules; parts they share are listed once.

    Yields:
        A key for the weight, the module that holds it and the tensor.
    """
    seen: set[int] = set()
    for module in modules:
        for owner in module.modules():
            for name, tensor in (*owner._parameters.items(), *owner._buffers.items()):
                if tensor is not None and tensor.device.type == "cuda" and id(tensor) not in seen:
                    seen.add(id(tensor))
                    yield (id(owner), name), owner, tensor


def _place(owner: nn.Module, name: str, tensor: torch.Tensor) -> None:
    parameter = owner._parameters.get(name)
    if parameter is not None:
        parameter.data = tensor
    else:
        owner._buffers[name] = tensor
