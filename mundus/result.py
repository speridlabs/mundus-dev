"""What a request returns: the panorama and the world made from it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mundus.errors import InvalidRequestError
from mundus.types.world import FORMATS, write_splats

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mundus.types.panorama import Panorama
    from mundus.types.world import World

PANORAMA_FILE: Final = "panorama.png"
WORLD_FILE: Final = "world"


@dataclass(frozen=True, slots=True)
class MundusResult:
    """A panorama and the world made from it.

    Attributes:
        panorama: The panorama: the one iris-360 made, or the person's own.
        world: The world.
    """

    panorama: Panorama
    world: World

    def save(self, folder: str | Path, *, formats: str | Sequence[str] = FORMATS[0]) -> Path:
        """Write the panorama and the world in a folder: ``panorama.png`` and ``world.sog``.

        Args:
            folder: The folder. It is created when it does not exist; files with those names are replaced.
            formats: ``"sog"`` (the default: the light file, for the web), ``"ply"`` (every splat uncompressed) or both,
                ``("sog", "ply")``.

        Returns:
            The folder.

        Raises:
            InvalidRequestError: Another file type, or none.

        Example:
            >>> pipeline("a quiet alpine lake at dawn", seed=7).save("lake/")  # doctest: +SKIP
            PosixPath('lake')
        """
        kinds = tuple(dict.fromkeys([formats] if isinstance(formats, str) else formats))
        if not kinds or any(kind not in FORMATS for kind in kinds):
            msg = f"the formats of a world are {' and '.join(FORMATS)}, not {formats!r}"
            raise InvalidRequestError(msg)
        target = Path(folder)
        self.panorama.save(target / PANORAMA_FILE)
        write_splats(self.world.splats, [target / f"{WORLD_FILE}.{kind}" for kind in kinds])
        return target
