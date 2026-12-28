"""The pipeline: a prompt, photographs or a panorama in, a 3D world out."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self

import torch

from mundus.errors import InvalidRequestError
from mundus.memory import check_card, check_cuda
from mundus.model import MODELS
from mundus.model.base import LOCK
from mundus.names import DEFAULT_VARIANT, IRIS_REPOSITORY, REPOSITORY, find_variant
from mundus.painter import AUTO, Painter
from mundus.progress import show_on_terminal
from mundus.request import Request
from mundus.result import MundusResult
from mundus.turns import Turns
from mundus.types.panorama import parse_panorama
from mundus.weights import locate

if TYPE_CHECKING:
    from pathlib import Path

    from mundus.model.base import WorldModel
    from mundus.names import Variant
    from mundus.request import Images
    from mundus.types.panorama import Panorama, PanoramaLike
    from mundus.types.resolution import WorkingWidth
    from mundus.types.world import World


class MundusPipeline:
    """Mundus Dev, ready to turn prompts, photographs and panoramas into 3D worlds.

    Load one with `from_pretrained`. It runs two steps: iris-360 makes a 360-degree panorama (`panorama` runs this one
    alone), and a world model builds the world from it. A panorama of your own goes straight to the second.

    Args:
        turns: The models and the card they take turns on.
        variant: The variant this pipeline runs.

    Example:
        >>> from mundus import MundusPipeline
        >>> pipeline = MundusPipeline.from_pretrained("speridlabs/mundus-dev", variant="dev")  # doctest: +SKIP
        >>> pipeline("a quiet alpine lake at dawn, a wooden pier", seed=7).save("lake/")  # doctest: +SKIP
    """

    def __init__(self, turns: Turns, variant: Variant) -> None:
        """Initialize; the class docstring describes the arguments."""
        self.turns = turns
        self.variant = variant

    @classmethod
    def from_pretrained(  # noqa: PLR0913  keyword-only options of the public API
        cls,
        repository: str | Path = REPOSITORY,
        *,
        variant: str = DEFAULT_VARIANT,
        revision: str | None = None,
        device: str | torch.device = AUTO,
        share: MundusPipeline | None = None,
        iris_repository: str | Path = IRIS_REPOSITORY,
        iris_revision: str | None = None,
    ) -> Self:
        """Load a published variant.

        The files the variant reads are downloaded on first use. With ``device="auto"`` each model is read when the
        first request needs it, so someone who brings panoramas never downloads iris-360.

        Args:
            repository: The model repository's id, or a local copy of it (``hf download speridlabs/mundus-dev
                --local-dir <folder>``).
            variant: ``"dev"`` (walks through the scene and completes it; the default) or ``"fast"`` (one look).
            revision: Commit, branch or tag of the model repository; None uses the pinned revision.
            device: ``"auto"`` reads each model when it is needed, placed so that the request fits the card.
                ``"cuda"`` or ``"cuda:N"`` reads everything onto that card now. ``"cpu"`` reads everything into host
                memory, to move it once with `to`; no world is built there.
            share: A pipeline of another variant, loaded from the same repository. The two then hold one depth model,
                and one text encoder and autoencoder of iris-360, on that pipeline's device, and move together.
            iris_repository: The iris-360 repository's id, or a local copy of it.
            iris_revision: Commit, branch or tag of that repository; None uses the one iris-360 pins.

        Returns:
            The pipeline.

        Raises:
            InvalidRequestError: The variant is not published, the device is not one of those, or `share` is of the same
                variant or on another device.
            CardError: There is no CUDA card, or it is too small for the variant.
            WeightsError: The weights are missing or could not be downloaded; the message says what to do.
        """
        chosen = find_variant(variant)
        show_on_terminal()
        check_cuda()
        if share is None:
            home = torch.device("cuda") if device == AUTO else parse_device(device)
            turns = Turns(Painter(iris_repository, revision=iris_revision, device=device))
        else:
            home, turns = share.model.device, share.turns
            _check_new(turns, chosen)
            _check_left_out(turns.painter, device, iris_repository, iris_revision)
        placed = turns.painter.device != AUTO
        if home.type != "cpu":
            check_card(home, variant, MODELS[variant].NEEDS, free=placed)
        return cls._joined(turns, chosen, locate(repository, variant, revision), home, load=placed)

    @classmethod
    def _joined(cls, turns: Turns, chosen: Variant, root: Path, home: torch.device, *, load: bool) -> Self:
        """Add a variant to the models that take turns, and leave them as they were when it cannot be read."""
        with LOCK:
            _check_new(turns, chosen)  # another thread may have added it during the download
            geometry = next((model.geometry for model in turns.models.values()), None)
            turns.models[chosen.name] = MODELS[chosen.name](root, home, geometry=geometry)
            pipeline = cls(turns, chosen)
            if load:
                try:
                    pipeline.load()
                except BaseException:
                    turns.models.pop(chosen.name).unload()
                    raise
        return pipeline

    def __call__(  # noqa: PLR0913  keyword-only options of the public API
        self,
        prompt: str = "",
        *,
        images: Images = None,
        panorama: PanoramaLike | None = None,
        seed: int = 0,
        enhance: bool | None = None,
        resolution: WorkingWidth | None = None,
        iterations: int | None = None,
    ) -> MundusResult:
        """Make a world from a prompt, from photographs of a place, or from a panorama.

        Args:
            prompt: What the place is: its things, their materials, its light. With a panorama of your own, ``dev``
                needs it to complete what the panorama does not show, and ``fast`` does not read it.
            images: Up to four photographs of one place, alone or with a prompt.
            panorama: A 2:1 panorama of at least 2048 x 1024 pixels: a path, an image, an array, or what `panorama`
                returned. It takes the place of the first step, and is never enlarged.
            seed: Seed of the panorama. A world from the same panorama does not depend on it.
            enhance: Whether iris-360 rewrites the prompt first: None (the default) rewrites a prompt alone and leaves
                a prompt with photographs as typed; True and False choose.
            resolution: The most the panorama is worked at, for instance ``"2k"`` or ``3072``; None works at its own
                size, up to 4096 x 2048. ``dev`` reduces a wider panorama; ``fast`` reads the geometry at this width
                and keeps the colours of the panorama.
            iterations: The most camera moves of the walk (``dev`` only); None is 8. Fewer is faster, and completes
                less.

        Returns:
            The panorama and the world; ``save("folder/")`` writes both.

        Raises:
            InvalidRequestError: The request cannot be served as asked; the message says what to change.
            CardError: The card has too little memory for it.
            ReconstructionError: No world could be built from the panorama.
        """
        request = Request.of(prompt, images, panorama)
        request.check_for(type(self.model), resolution=resolution, iterations=iterations)
        check_card(self.model.device, self.variant.name, self.model.NEEDS)
        with LOCK:
            if request.panorama is not None:
                own = parse_panorama(request.panorama)
                return MundusResult(own, self._built(own, request.prompt, resolution, iterations))
            made = self._painted(request, seed, enhance)
            try:
                return MundusResult(made, self._built(made, made.prompt, resolution, iterations))
            except Exception as error:
                error.panorama = made  # type: ignore[attr-defined]  # whatever stopped the world, the panorama is kept
                raise

    def panorama(
        self, prompt: str = "", *, images: Images = None, seed: int = 0, enhance: bool | None = None
    ) -> Panorama:
        """Make the panorama alone: the first step, run by iris-360.

        Args:
            prompt: What the place is; blank with photographs alone.
            images: Up to four photographs of the place.
            seed: Seed of the panorama.
            enhance: Whether iris-360 rewrites the prompt first; None rewrites a prompt alone.

        Returns:
            The panorama, 3200 x 1600. ``panorama.prompt`` is the prompt iris-360 received; give both back to the
            pipeline to build the world.

        Raises:
            InvalidRequestError: The request cannot be served as asked; the message says what to change.
            CardError: The card has too little memory for it.
            WeightsError: The weights of iris-360 are missing or could not be downloaded.

        Example:
            >>> panorama = pipeline.panorama("a stone courtyard in soft evening light", seed=7)  # doctest: +SKIP
            >>> result = pipeline(panorama=panorama, prompt=panorama.prompt)  # doctest: +SKIP
        """
        with LOCK:
            return self._painted(Request.of(prompt, images), seed, enhance)

    def _built(self, panorama: Panorama, prompt: str, resolution: WorkingWidth | None, iterations: int | None) -> World:
        model = self.turns.build(self.variant.name)
        return model(panorama, prompt, resolution=resolution, iterations=iterations)

    def _painted(self, request: Request, seed: int, enhance: bool | None) -> Panorama:
        self.turns.paint(self.variant.iris, self.model.device)
        return self.turns.painter(self.variant.iris, request.prompt, request.images, seed=seed, enhance=enhance)

    @property
    def model(self) -> WorldModel:
        """The world model: `mundus.model.DevModel` or `mundus.model.FastModel`."""
        return self.turns.models[self.variant.name]

    def load(self) -> Self:
        """Read every model now instead of at the first request that needs it.

        Returns:
            The pipeline.
        """
        with LOCK:
            self.turns.paint(self.variant.iris, self.model.device)
            self.turns.build(self.variant.name).load()
        return self

    def to(self, device: str | torch.device) -> Self:
        """Move every model that was read; the others are read there when they are needed.

        It is for pipelines read into host memory (``device="cpu"``): with ``device="auto"`` the models find the card by
        themselves, and ``to("cuda")`` changes nothing. Pipelines that share parts move together.

        Args:
            device: ``"cuda"``, ``"cuda:N"`` or ``"cpu"``.

        Returns:
            The pipeline.

        Example:
            >>> pipeline = MundusPipeline.from_pretrained(variant="fast", device="cpu").to("cuda")  # doctest: +SKIP
        """
        with LOCK:
            self.turns.to(parse_device(device))
        return self


def parse_device(device: str | torch.device) -> torch.device:
    """Read a device, and refuse one Mundus does not know.

    Args:
        device: ``"cuda"``, ``"cuda:N"`` or ``"cpu"``.

    Returns:
        The device.

    Raises:
        InvalidRequestError: It is none of them.

    Example:
        >>> parse_device("cuda:1")
        device(type='cuda', index=1)
    """
    try:
        parsed = torch.device(device)
    except RuntimeError:
        parsed = None
    if parsed is None or parsed.type not in ("cuda", "cpu"):
        msg = f"device is 'auto', 'cuda', 'cuda:N' or 'cpu', not {device!r}"
        raise InvalidRequestError(msg)
    return parsed


def _check_new(turns: Turns, chosen: Variant) -> None:
    if chosen.name in turns.models:
        msg = f"variant {chosen.name!r} is already loaded in the pipeline to share with: use that one"
        raise InvalidRequestError(msg)


def _check_left_out(painter: Painter, device: str | torch.device, repository: str | Path, revision: str | None) -> None:
    """Refuse options that the pipeline to share with has already settled otherwise."""
    settled = (
        str(device) in (AUTO, str(painter.device))
        and str(repository) in (IRIS_REPOSITORY, str(painter.repository))
        and revision in (None, painter.revision)
    )
    if not settled:
        msg = "share= takes the device and the iris-360 of the pipeline to share with: leave the other options out"
        raise InvalidRequestError(msg)
