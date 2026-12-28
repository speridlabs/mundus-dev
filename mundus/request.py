"""What a request gives, checked before any model is read."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mundus.errors import InvalidRequestError
from mundus.types.panorama import K4, check_size, file_size, parse_panorama
from mundus.types.resolution import working_resolution

if TYPE_CHECKING:
    from collections.abc import Iterable

    from iris360.reference import Reference, ReferenceLike

    from mundus.model.base import WorldModel
    from mundus.types.panorama import Panorama, PanoramaLike
    from mundus.types.resolution import WorkingWidth

type Images = ReferenceLike | Iterable[ReferenceLike] | None
"""Photographs of one place: one or several paths, PIL images, arrays or tensors; None for none."""


@dataclass(frozen=True, slots=True)
class Request:
    """A request that has what it needs: words, photographs or both, or a panorama.

    Attributes:
        prompt: What the place is, without the spaces around it; "" when it was not given.
        images: The photographs, read and brought to the shapes iris-360 takes.
        panorama: The person's own panorama, or None when iris-360 makes it.
    """

    prompt: str
    images: tuple[Reference, ...]
    panorama: Panorama | Path | None = None

    @classmethod
    def of(cls, prompt: str, images: Images = None, panorama: PanoramaLike | None = None) -> Request:
        """Check what a request gives, and read its photographs.

        Args:
            prompt: What the place is.
            images: Photographs of the place.
            panorama: The person's own panorama.

        Returns:
            The request.

        Raises:
            InvalidRequestError: Nothing was given, a panorama and photographs at once, or photographs iris-360 does
                not take.
            InvalidPanoramaError: The panorama is not 2:1, is below 2048 x 1024 or cannot be read.
        """
        if not isinstance(prompt, str):
            msg = f"a prompt is a text, not {type(prompt).__name__}"
            raise InvalidRequestError(msg)
        if panorama is not None and images is not None and as_tuple(images):
            msg = "give photographs or a panorama, not both: a world is built from one panorama"
            raise InvalidRequestError(msg)
        if panorama is None:
            photographs = read_photographs(images)
            if not photographs and not prompt.strip():
                msg = "give a prompt, photographs (images=) or a panorama (panorama=): there is nothing to start from"
                raise InvalidRequestError(msg)
            return cls(prompt.strip(), photographs)
        if isinstance(panorama, str | Path):
            check_size(file_size(panorama))
            return cls(prompt.strip(), (), Path(panorama).expanduser())
        own = parse_panorama(panorama)
        check_size(own.resolution)
        return cls(prompt.strip() or own.prompt, (), own)

    def check_for(
        self, model: type[WorldModel], *, resolution: WorkingWidth | None = None, iterations: int | None = None
    ) -> None:
        """Refuse what a variant does not take. With `of`, this is every check that needs neither weights nor a card.

        Args:
            model: The variant's class.
            resolution: The most the panorama is worked at; None for the variant's limit.
            iterations: The most camera moves asked for; None for the variant's own.

        Raises:
            InvalidRequestError: The working width, the camera moves or a missing prompt; the message says which.
        """
        working_resolution("auto" if resolution is None else resolution, K4)
        model.check_iterations(iterations)
        if self.panorama is not None:
            model.check_prompt(self.prompt)


def as_tuple(images: ReferenceLike | Iterable[ReferenceLike]) -> tuple[ReferenceLike, ...]:
    """Return one photograph, or several in any iterable, as a tuple."""
    from iris360.reference import Reference  # noqa: PLC0415  loads iris-360's image code

    return Reference.sequence(images)  # type: ignore[arg-type]  # it takes any iterable


def read_photographs(images: Images) -> tuple[Reference, ...]:
    """Read photographs the way iris-360 will, so that one it does not take is refused before its weights are read.

    Args:
        images: One photograph, several, or None.

    Returns:
        The photographs, in order, at the shapes iris-360 takes.

    Raises:
        InvalidRequestError: There are too many, or one cannot be read or has a size iris-360 does not take.

    Example:
        >>> read_photographs(None)
        ()
    """
    if images is None:
        return ()
    from iris360.errors import InvalidReferenceError  # noqa: PLC0415  loads iris-360's image code
    from iris360.recipe import DEV_DISTILLED_RECIPE  # noqa: PLC0415
    from iris360.reference import Reference  # noqa: PLC0415

    photographs, most = as_tuple(images), DEV_DISTILLED_RECIPE.max_references
    if len(photographs) > most:
        msg = f"iris-360 takes at most {most} photographs, not {len(photographs)}"
        raise InvalidRequestError(msg)
    read: list[Reference] = []
    for number, photograph in enumerate(photographs, 1):
        source = Path(photograph).expanduser() if isinstance(photograph, str | Path) else photograph
        if isinstance(source, Path) and not source.is_file():
            msg = f"there is no photograph {photograph}"
            raise InvalidRequestError(msg)
        try:
            read.append(Reference.conformed(source, DEV_DISTILLED_RECIPE.view_shapes))
        except InvalidReferenceError as error:
            name = photograph if isinstance(photograph, str | Path) else number
            msg = f"photograph {name} cannot be used: {error}"
            raise InvalidRequestError(msg) from error
    return tuple(read)
