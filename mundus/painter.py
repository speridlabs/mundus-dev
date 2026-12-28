"""Step 1: iris-360 makes the panorama. One or both of its variants, with one text encoder and one autoencoder."""

from __future__ import annotations

import gc
from contextlib import contextmanager
from typing import TYPE_CHECKING, Final

import torch

from mundus.errors import CardError, InvalidRequestError, WeightsError
from mundus.memory import GIB, CardTensors, available, host_room, on_card
from mundus.names import IRIS_REPOSITORY
from mundus.progress import LOG, phase
from mundus.types.panorama import Panorama

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from iris360 import Iris360Pipeline
    from iris360.model import PanoramaModel
    from iris360.reference import ReferenceLike

AUTO: Final = "auto"
"""The device that lets iris-360 choose the fastest placement the card holds."""


class Painter:
    """iris-360, read when the first prompt or photograph arrives.

    Args:
        repository: The iris-360 repository's id, or a local copy of it.
        revision: Commit, branch or tag of that repository; None uses the one iris-360 pins.
        device: ``"auto"``, ``"cuda"``, ``"cuda:N"`` or ``"cpu"``, with the meaning they have in iris-360.
    """

    def __init__(
        self,
        repository: str | Path = IRIS_REPOSITORY,
        *,
        revision: str | None = None,
        device: str | torch.device = AUTO,
    ) -> None:
        """Initialize; the class docstring describes the arguments."""
        self.repository, self.revision, self.device = repository, revision, device
        self.pipelines: dict[str, Iris360Pipeline] = {}
        self._parked = CardTensors()
        self._priced: dict[str, float] = {}

    def __call__(
        self, variant: str, prompt: str, images: Sequence[ReferenceLike], *, seed: int, enhance: bool | None
    ) -> Panorama:
        """Make a panorama.

        Args:
            variant: The variant of iris-360.
            prompt: What the place is; blank with photographs alone.
            images: Up to four photographs of the place.
            seed: Seed of the panorama.
            enhance: Whether iris-360 rewrites the prompt first; None rewrites a prompt alone.

        Returns:
            The panorama, in 8 bits as a file would hold it, with the prompt iris-360 received.

        Raises:
            InvalidRequestError: iris-360 refuses the request; the message says what it takes.
            WeightsError: Its weights are missing or could not be downloaded.
            CardError: The card has too little memory for it.
        """
        from iris360.recipe import REFERENCE_ONLY  # noqa: PLC0415  loads with iris-360's models

        pipeline = self.enter(variant)
        with _translated(), phase(f"panorama made by iris-360 {variant}"):
            made = pipeline(prompt, images=images, seed=seed, enhance=enhance)
        told = made.prompt.text.strip() if made.prompt is not None else prompt.strip()
        return Panorama.from_image(made.image(), prompt=told or REFERENCE_ONLY, notes=made.notes)

    @property
    def held(self) -> int:
        """Bytes of the card the weights take now."""
        return sum(tensor.nbytes for _, _, tensor in on_card(self._models()))

    def need(self, variant: str) -> float:
        """Return the bytes of the card a request takes at its peak, with everything iris-360 keeps there.

        Args:
            variant: The variant of iris-360.

        Returns:
            The bytes; infinite while the variant is not read, because iris-360 then plans for a whole card.
        """
        if variant not in self.pipelines:
            return float("inf")
        model = self.pipelines[variant].model
        alone = model.memory.needed if model.memory is not None else self._need_on_card(variant)
        others = [other.model.denoiser for name, other in self.pipelines.items() if name != variant]
        return alone * GIB + sum(tensor.nbytes for _, _, tensor in on_card(others))

    def enter(self, variant: str) -> Iris360Pipeline:
        """Return a variant ready to run, reading it or bringing it back to the card.

        Args:
            variant: The variant of iris-360.

        Returns:
            Its pipeline.
        """
        if variant not in self.pipelines:
            self._parked.enter(self._models())
            self.pipelines[variant] = self._read(variant)
            if self.pipelines[variant].model.memory is None:
                self._need_on_card(variant)
        self._parked.enter([self.pipelines[variant].model])
        return self.pipelines[variant]

    def leave(self, keep: int = 0) -> None:
        """Give the card back: the weights wait in host memory when it has room, and are read again if not.

        Args:
            keep: Bytes of host memory the next step wants for itself. iris-360 runs once a request and is read again in
                seconds; the models of a walk come and go many times, and without that room they come from the disk.
        """
        models = self._models()
        if host_room() - keep >= self._parked.missing(models):
            self._parked.leave(models)
        else:
            LOG.info("iris-360 leaves the card and host memory has no room for it: it is read again when needed")
            self.unload()

    def to(self, device: str | torch.device) -> None:
        """Move every variant that was read, and read the next ones there.

        Args:
            device: ``"cuda"``, ``"cuda:N"`` or ``"cpu"``.
        """
        with _translated():
            for model in self._models():
                model.disable_model_cpu_offload()  # nothing stays behind in host memory
                model.to(device)
        self._parked.forget()
        self.device = device
        for variant in self.pipelines:
            self._need_on_card(variant)

    def unload(self) -> None:
        """Drop every variant from the card and from host memory."""
        self.pipelines.clear()
        self._parked.forget()
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def _need_on_card(self, variant: str) -> float:
        """Price a model that was placed by hand, with everything on the card, in GiB; asked once, when it is placed."""
        if variant not in self._priced:
            model = self.pipelines[variant].model
            planner = model.memory_planner(self.repository, revision=self.revision, enhancer=model.writes)
            width, most = model.recipe.width, model.recipe.max_references
            self._priced[variant] = planner.need("gpu", tiled=model.decoder.tiled, width=width, photographs=most)
        return self._priced[variant]

    def _models(self) -> list[PanoramaModel]:
        return [pipeline.model for pipeline in self.pipelines.values()]

    def _read(self, variant: str) -> Iris360Pipeline:
        from iris360 import Iris360Pipeline  # noqa: PLC0415  loads iris-360's models

        share = next(iter(self.pipelines.values()), None)
        if share is not None and not _shares(share.model):
            LOG.info("this card holds one variant of iris-360 at a time: %s is read in place of the other", variant)
            self.unload()
            share = None
        device = self.device if share is None else share.model.denoiser.device
        with _translated(loading=True):
            pipeline = Iris360Pipeline.from_pretrained(
                self.repository, variant=variant, revision=self.revision, device=device, share=share
            )
        if share is not None and share.model.decoder.tiled:
            pipeline.model.enable_vae_tiling()  # the plan of the first counted on it
        return pipeline


def _shares(model: PanoramaModel) -> bool:
    """Whether a second variant fits beside this one, using its text encoder and autoencoder."""
    if model.offload is not None:
        return False
    plan = model.memory
    return plan is None or plan.needed + plan.planner.weights.transformer <= plan.total


@contextmanager
def _translated(*, loading: bool = False) -> Iterator[None]:
    """Raise what iris-360 refuses as this package's errors, so that callers catch one family."""
    from iris360 import errors  # noqa: PLC0415

    try:
        yield
    except errors.IncompatibleWeightsError as error:
        raise WeightsError(str(error)) from error
    except errors.InvalidRequestError as error:
        msg = f"iris-360: {error}"
        raise (CardError if loading else InvalidRequestError)(msg) from error
    except torch.OutOfMemoryError as error:
        torch.cuda.empty_cache()
        msg = (
            f"the card ran out of memory while iris-360 made the panorama; this process may use "
            f"{available() / GIB:.1f} GiB of it. Close what else uses the card, or use a larger one"
        )
        raise CardError(msg) from error
