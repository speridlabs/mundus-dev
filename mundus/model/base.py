"""What every world model shares: its place on the card, and requests that run one at a time."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from contextlib import contextmanager, nullcontext
from threading import RLock
from typing import TYPE_CHECKING, ClassVar, Final

import numpy as np
import torch

from mundus.errors import CardError
from mundus.memory import GIB, available, check_card
from mundus.seat import Seat
from mundus.types.panorama import K2, check_size, parse_panorama
from mundus.types.resolution import working_resolution

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mundus.geometry import OrbGeometry
    from mundus.types.panorama import Panorama, PanoramaLike, Resolution
    from mundus.types.resolution import WorkingWidth
    from mundus.types.world import World

LOCK: Final = RLock()
"""Held during a request: building a world seeds the process's random generators and restores them after."""


class WorldModel(ABC):
    """A model that builds a world from a panorama.

    Use `FastModel` or `DevModel`, or `mundus.MundusPipeline`, which also makes the panorama. The weights are read at
    the first request, or by `load`.

    Args:
        root: The folder of the weights, as `mundus.weights.locate` returns it.
        device: The CUDA card it runs on, or ``"cpu"`` to read the weights into host memory until `to` moves them.
        geometry: The depth model of another world model, to hold it once for both.
    """

    NAME: ClassVar[str]
    """The variant's name."""

    NEEDS: ClassVar[int] = 0
    """Bytes of the card without which the model does not load; 0 when no lower limit is known."""

    PEAK: ClassVar[int]
    """Most bytes of the card a request was measured to take with a whole card to itself."""

    HOST: ClassVar[int] = 0
    """Most bytes of host memory a request was measured to hold when its models take turns on the card."""

    def __init__(
        self, root: Path, device: torch.device | str = "cuda", *, geometry: Seat[OrbGeometry] | None = None
    ) -> None:
        """Initialize; the class docstring describes the arguments."""
        self.root = root
        self.device = torch.device(device)
        self.geometry: Seat[OrbGeometry] = Seat(lambda stage: stage) if geometry is None else geometry

    def __call__(
        self,
        panorama: PanoramaLike,
        prompt: str = "",
        *,
        resolution: WorkingWidth | None = None,
        iterations: int | None = None,
    ) -> World:
        """Build a world.

        Args:
            panorama: A 2:1 panorama of at least 2048 x 1024 pixels.
            prompt: What the place is. ``dev`` needs it; ``fast`` does not read it.
            resolution: The most the panorama is worked at; a narrower one is left as it is, and None is 4096 x 2048.
                ``dev`` reduces a wider panorama to it. ``fast`` reads the geometry at it, and keeps the colours of the
                panorama up to 4096 x 2048.
            iterations: The most camera moves of the walk, for ``dev``; None for its default, 8.

        Returns:
            The world.

        Raises:
            InvalidRequestError: The panorama, the prompt or an option cannot be used.
            CardError: The model is not on a CUDA card, or the card has too little memory.
            ReconstructionError: No world could be built from this panorama.
        """
        self.check_iterations(iterations)
        self.check_prompt(prompt)
        check_card(self.device, self.NAME, self.NEEDS)
        with LOCK, self._isolated():
            source = parse_panorama(panorama, self.device)
            check_size(source.resolution)
            target = working_resolution("auto" if resolution is None else resolution, source.resolution)
            try:
                return self._build(source, target, prompt.strip(), iterations)
            except torch.OutOfMemoryError as error:
                raise CardError(self._out_of_memory(target)) from error
            finally:
                self._finish()

    @classmethod
    @abstractmethod
    def check_iterations(cls, iterations: int | None) -> None:
        """Refuse a length of walk this variant does not take, before any work.

        Args:
            iterations: The most camera moves asked for; None for the variant's own.

        Raises:
            InvalidRequestError: The variant does not walk, or the number is not positive.
        """

    @classmethod
    @abstractmethod
    def check_prompt(cls, prompt: str) -> None:
        """Refuse a missing prompt when this variant needs one, before any work.

        Args:
            prompt: What the place is.

        Raises:
            InvalidRequestError: The variant needs a prompt and there is none.
        """

    def to(self, device: torch.device) -> None:
        """Move the weights that were read; the others are read where the model lives from now on.

        Args:
            device: A CUDA card, or the processor.
        """
        self.device = device
        self.geometry.place(device)

    @property
    @abstractmethod
    def held(self) -> int:
        """Bytes of the card the weights take now."""

    @abstractmethod
    def load(self) -> None:
        """Read the weights now instead of at the first request: onto the card, or into host memory on ``"cpu"``."""

    @abstractmethod
    def leave(self) -> None:
        """Give the card back: the weights wait in host memory when it has room, and are read again if not."""

    @abstractmethod
    def unload(self) -> None:
        """Drop the weights from the card and from host memory."""

    @abstractmethod
    def _build(self, source: Panorama, target: Resolution, prompt: str, iterations: int | None) -> World:
        """Build a world of a panorama that was checked, worked at `target`."""

    def _finish(self) -> None:  # noqa: B027  a hook: only a model that keeps something overrides it
        """Drop what a request leaves behind."""

    def _out_of_memory(self, target: Resolution) -> str:
        torch.cuda.empty_cache()
        smaller = "Try resolution='2k', or a larger card" if target.width > K2.width else "Use a larger card"
        return (
            f"the card ran out of memory while variant {self.NAME!r} built a world at {target}; this process may use "
            f"{available() / GIB:.1f} GiB of it. {smaller}"
        )

    @contextmanager
    def _isolated(self) -> Iterator[None]:
        """Run on the model's card, without gradients, and give the caller's random state back."""
        cuda = self.device.type == "cuda"
        card = torch.cuda.device(self.device) if cuda else nullcontext()
        cards = range(torch.cuda.device_count()) if cuda else ()
        python_state, numpy_state = random.getstate(), np.random.get_state()  # the state is only given back
        with card, torch.inference_mode(mode=False), torch.no_grad(), torch.random.fork_rng(devices=cards):
            try:
                yield
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
