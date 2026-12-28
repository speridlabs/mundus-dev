"""Public names of the release: the one place the package writes them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from mundus.errors import InvalidRequestError

DISPLAY_NAME: Final = "Mundus Dev"
"""The name of the release as people read it."""

IDENTIFIER: Final = "mundus"
"""The Python package, its logger and the prefix of its environment variables."""

NAMESPACE: Final = "speridlabs"
"""The owner of the GitHub and Hugging Face repositories."""

REPOSITORY: Final = f"{NAMESPACE}/mundus-dev"
"""The Hugging Face repository with the weights that turn a panorama into a world."""

IRIS_REPOSITORY: Final = f"{NAMESPACE}/iris-360"
"""The Hugging Face repository of iris-360, the model that makes the panorama."""


@dataclass(frozen=True, slots=True)
class Variant:
    """One way from a panorama to a world, with the iris-360 variant that makes its panorama.

    Attributes:
        name: The variant's name in the Python API and on the command line.
        iris: The variant of iris-360 it is paired with.
        summary: What it does, in a few words.
    """

    name: str
    iris: str
    summary: str


PUBLISHED: Final[tuple[Variant, ...]] = (
    Variant("dev", "dev", "walks through the scene and completes what the first point of view cannot see"),
    Variant("fast", "fast", "one look: the surfaces seen from the centre, in seconds"),
)
"""The published variants, the default first."""

VARIANTS: Final[dict[str, Variant]] = {item.name: item for item in PUBLISHED}
"""Every published variant by name."""

DEFAULT_VARIANT: Final = PUBLISHED[0].name
"""The variant loaded when none is named: ``dev``."""


def find_variant(name: str) -> Variant:
    """Return a published variant by name.

    Args:
        name: A key of `VARIANTS`, for instance ``"fast"``.

    Returns:
        The variant.

    Raises:
        InvalidRequestError: No published variant has this name.
    """
    if name not in VARIANTS:
        msg = f"unknown variant {name!r}; the published variants are {', '.join(VARIANTS)}"
        raise InvalidRequestError(msg)
    return VARIANTS[name]
