"""Errors the package raises on purpose.

Every one derives from `MundusError` and says in one sentence what went wrong and what to do. Failures that do not
come from a request, the weights or the card (a full disk, a driver error) propagate unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mundus.types.panorama import Panorama


class MundusError(Exception):
    """Base class of every error this package raises on purpose.

    Attributes:
        panorama: The panorama iris-360 had already made when the world could not be built, so that it is not lost; None
            when there was none.
    """

    panorama: Panorama | None = None


class InvalidRequestError(MundusError, ValueError):
    """A request that cannot be served as asked: no input, too many inputs, a missing prompt, a wrong option."""


class InvalidPanoramaError(InvalidRequestError):
    """A panorama that cannot be used: not 2:1, too small, unreadable or with values that are not colours."""


class PanoramaTooSmallError(InvalidPanoramaError):
    """A panorama below 2048 x 1024 pixels."""


class WeightsError(MundusError):
    """Weights that are missing, incomplete or could not be downloaded."""


class CardError(MundusError, RuntimeError):
    """What the graphics card cannot do: there is no CUDA card, or it has too little memory for the request."""


class ReconstructionError(MundusError, RuntimeError):
    """A panorama no world could be built from, or a step of the walk that failed."""


class NoSurfaceError(ReconstructionError):
    """A panorama that shows no surface, only sky."""

    def __init__(self) -> None:
        """Say so."""
        super().__init__("no world can be built from this panorama: no surface was found in it, only sky")
