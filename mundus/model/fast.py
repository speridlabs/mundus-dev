"""``fast``: the surfaces seen from the centre of the panorama, as splats. No training and nothing generated."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import torch

from mundus.errors import InvalidRequestError
from mundus.fast import FastSplats
from mundus.geometry import WIDEST, OrbGeometry
from mundus.memory import GIB
from mundus.model.base import WorldModel
from mundus.progress import phase
from mundus.resize import reduce
from mundus.types.panorama import K4
from mundus.types.world import World

if TYPE_CHECKING:
    from mundus.types.panorama import Panorama, Resolution


class FastModel(WorldModel):
    """One look at the panorama: its geometry is read and laid out as two million splats.

    What the centre does not see stays empty: behind an object there is a hole.
    """

    NAME: ClassVar[str] = "fast"
    PEAK: ClassVar[int] = int(14.8 * GIB)

    @property
    @override
    def held(self) -> int:
        """Bytes of the card the weights take now."""
        return self.geometry.gpu_bytes

    @classmethod
    @override
    def check_iterations(cls, iterations: int | None) -> None:
        """Refuse camera moves: this variant does not walk.

        Args:
            iterations: The most camera moves asked for.

        Raises:
            InvalidRequestError: Camera moves were asked for.
        """
        if iterations is not None:
            msg = "iterations is the length of the walk of variant 'dev'; variant 'fast' does not walk"
            raise InvalidRequestError(msg)

    @classmethod
    @override
    def check_prompt(cls, prompt: str) -> None:
        """Accept any prompt: this variant does not read it.

        Args:
            prompt: What the place is.
        """

    @override
    def load(self) -> None:
        """Read the depth model now: onto the card, or into host memory on ``"cpu"``."""
        if self.device.type == "cuda":
            self.geometry.activate(self.device, self._read)
        else:
            self.geometry.read(self._read)

    @override
    def leave(self) -> None:
        """Give the card back: the depth model waits in host memory when it has room, and is read again if not."""
        self.geometry.park()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    @override
    def unload(self) -> None:
        """Drop the depth model from the card and from host memory."""
        self.geometry.discard()

    @override
    def _build(self, source: Panorama, target: Resolution, prompt: str, iterations: int | None) -> World:
        stage = self.geometry.activate(self.device, self._read)
        stage.set_up(max_size=target.width, fusion_size=WIDEST)
        panorama = reduce(source, K4, "bilinear")
        with phase(f"geometry read at {target}"):
            seen = stage(panorama)
        with phase("splats laid out"):
            splats = FastSplats()(seen)
        return World(panorama, seen, splats)

    def _read(self) -> OrbGeometry:
        stage = OrbGeometry(self.root).to(self.device)
        with phase("depth model read"):
            return stage.set_up(max_size=WIDEST, fusion_size=WIDEST)
