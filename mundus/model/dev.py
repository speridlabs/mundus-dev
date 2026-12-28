"""``dev``: a walk through the scene that completes what the first point of view cannot see."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Final, override

from mundus.dev.runtime.profile import MINIMUM_BYTES
from mundus.errors import InvalidRequestError, NoSurfaceError, ReconstructionError
from mundus.memory import GIB
from mundus.model.base import WorldModel
from mundus.progress import phase
from mundus.resize import reduce

if TYPE_CHECKING:
    from pathlib import Path

    import torch

    from mundus.dev.runtime import DevRuntime
    from mundus.geometry import OrbGeometry
    from mundus.seat import Seat
    from mundus.types.panorama import Panorama, Resolution
    from mundus.types.world import World

ITERATIONS: Final = 8
"""The most camera moves of a walk when the request does not say; a walk often ends earlier."""


class DevModel(WorldModel):
    """Fits splats to the panorama, then moves the camera, fills what each move uncovers and fits them again.

    A request takes minutes. It needs 21 GiB of free memory. Below about 56 GiB the image models take turns on the card,
    and below 29 GiB part of the largest one waits in host memory too: both are slower, and change nothing in the world.
    """

    NAME: ClassVar[str] = "dev"
    NEEDS: ClassVar[int] = MINIMUM_BYTES
    PEAK: ClassVar[int] = int(65.4 * GIB)
    HOST: ClassVar[int] = 46 * GIB

    def __init__(
        self, root: Path, device: torch.device | str = "cuda", *, geometry: Seat[OrbGeometry] | None = None
    ) -> None:
        """Initialize; `WorldModel` describes the arguments."""
        super().__init__(root, device, geometry=geometry)
        self._runtime: DevRuntime | None = None

    @property
    def runtime(self) -> DevRuntime:
        """The image models of the walk and where their weights are."""
        if self._runtime is None:
            from mundus.dev.runtime import DevRuntime  # noqa: PLC0415  loads the image models' libraries

            self._runtime = DevRuntime(self.root, self.device, self.geometry)
        self._runtime.device = self.device
        return self._runtime

    @property
    @override
    def held(self) -> int:
        """Bytes of the card the weights take now."""
        return self._runtime.held if self._runtime is not None else self.geometry.gpu_bytes

    @classmethod
    @override
    def check_iterations(cls, iterations: int | None) -> None:
        """Refuse a length of walk that is not a positive number.

        Args:
            iterations: The most camera moves asked for; None for `ITERATIONS`.

        Raises:
            InvalidRequestError: It is not a positive whole number.
        """
        if iterations is not None and (type(iterations) is not int or iterations < 1):
            msg = f"iterations is the most camera moves of the walk, a positive number, not {iterations!r}"
            raise InvalidRequestError(msg)

    @classmethod
    @override
    def check_prompt(cls, prompt: str) -> None:
        """Refuse a missing prompt: the walk completes the scene from it.

        Args:
            prompt: What the place is.

        Raises:
            InvalidRequestError: The prompt is blank.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            msg = (
                "variant 'dev' needs a prompt with your panorama: say in a few words what the place is, because what "
                "the panorama does not show is completed from it. Variant 'fast' needs none"
            )
            raise InvalidRequestError(msg)

    @override
    def load(self) -> None:
        """Read the weights now: onto the card, as many as it holds at once, or into host memory on ``"cpu"``."""
        runtime = self.runtime
        with self._isolated(), phase("image models read"):
            if self.device.type == "cuda":
                runtime.load()
            else:
                runtime.read()

    @override
    def to(self, device: torch.device) -> None:
        """Move the weights that were read; the others are read where the model lives from now on.

        Args:
            device: A CUDA card, or the processor.
        """
        self.device = device
        self.runtime.place(device)

    @override
    def leave(self) -> None:
        """Give the card back: the weights wait in host memory when it has room, and are read again if not."""
        if self._runtime is not None and self.device.type == "cuda":
            self._runtime.leave_card()

    @override
    def unload(self) -> None:
        """Drop the weights from the card and from host memory."""
        if self._runtime is not None:
            self._runtime.unload()

    @override
    def _build(self, source: Panorama, target: Resolution, prompt: str, iterations: int | None) -> World:
        from mundus.dev.walk import reconstruct  # noqa: PLC0415  loads the image models' libraries

        with phase(f"world built at {target}"):
            try:
                return reconstruct(self.runtime, reduce(source, target), prompt, iterations or ITERATIONS)
            except NoSurfaceError:
                raise
            except ReconstructionError as error:
                msg = (
                    f"the walk through this panorama could not be completed ({error}). Try fewer iterations, another "
                    "panorama of the place, or variant 'fast', which does not walk"
                )
                raise ReconstructionError(msg) from error

    @override
    def _finish(self) -> None:
        if self._runtime is not None:
            self._runtime.clear_request()
