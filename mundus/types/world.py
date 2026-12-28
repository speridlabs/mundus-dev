"""A world of Gaussian splats, and how it is written to a file.

SOG is the light file, compressed for the web: most viewers open it, and it is what `World.save` writes unless told
otherwise. PLY keeps every number as it is, in a file many times larger.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Final, Literal

import torch

from mundus.errors import InvalidRequestError
from mundus.types.splats import Splats, oversized, select, splat_count, without_oversized

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fornax.training.save import SimplifyConfig

    from mundus.types.geometry import Geometry
    from mundus.types.panorama import Panorama

type WorldFormat = Literal["sog", "ply"]
"""A file type of a world."""

FORMATS: Final[tuple[WorldFormat, ...]] = ("sog", "ply")
"""The file types of a world, the default first."""

ASIDE: Final = 1 / 3
"""The share of a world's size limit from which a splat is not merged with others.

At most a few hundred splats of a world are that large, and nearly every merge that goes over the limit has one of them
in it. Four worlds were merged down to 500,000 splats: without this one of them got 8 over the limit, with it none did.
"""

INVISIBLE: Final = -100.0
"""The logit opacity of a splat nobody sees: 0 in the 8 bits a SOG file gives it."""


@dataclass(frozen=True, slots=True)
class World:
    """A 3D world made from one panorama.

    Units are metres. +X is right, +Y is down and +Z is ahead; the panorama was seen from the origin, so a viewer
    starts there, looking along +Z.

    Attributes:
        panorama: The panorama the colours of the world come from, at most 4096 x 2048.
        geometry: What the depth model saw from the centre of it.
        splats: The Gaussians (`mundus.types.splats.Splats`).
        size_limit: The largest scale a splat of this world may have, over its distance from the origin. Merging splats
            makes larger ones, so it is applied again after every merge. None, as in ``fast``, is no limit.
    """

    panorama: Panorama
    geometry: Geometry
    splats: Splats
    size_limit: float | None = None

    def __len__(self) -> int:
        """Return the number of splats."""
        return splat_count(self.splats)

    def save(self, path: str | Path, *, gaussians: int | None = None) -> Path:
        """Write the world as a SOG or PLY file.

        Both hold every splat. A SOG file stores them in square pictures, so it is filled up to the next square number
        with splats nobody sees (at most 0.2 % of a world of a million).

        Args:
            path: ``.sog`` (default: compressed, for the web) or ``.ply`` (every number as it is, a much larger file).
                Parent folders are created.
            gaussians: The most splats to write. A world with more is simplified by merging splats; the world in
                memory is left as it is. None writes them all.

        Returns:
            The written path.

        Raises:
            InvalidRequestError: Another file type, or a limit that is not a positive number.

        Example:
            >>> result.world.save("lake.sog", gaussians=1_000_000)  # doctest: +SKIP
            PosixPath('lake.sog')
        """
        target = Path(path) if Path(path).suffix else Path(path).with_suffix(f".{FORMATS[0]}")
        write_splats(self.simplified(gaussians), [target])
        return target

    def save_lod(
        self, directory: str | Path, ratios: Sequence[float] = (1.0, 0.5, 0.25), *, gaussians: int | None = None
    ) -> Path:
        """Write the world as a folder of SOG files with levels of detail, for viewers that stream them.

        Args:
            directory: The folder to write.
            ratios: The share of the splats each level holds, the full level first.
            gaussians: The most splats of the full level; None keeps them all.

        Returns:
            The path of the file that lists the levels.
        """
        from fornax.training.save import LodConfig, export_lod_levels  # noqa: PLC0415  only an export needs it

        config = LodConfig(ratios=list(ratios))  # refuses a ratio before any work
        full = self.simplified(gaussians)
        counts = [max(1, int(splat_count(full) * ratio)) for ratio in config.ratios]
        levels = [_on_host(merged(full, count, self.size_limit)) for count in counts]
        return Path(export_lod_levels(levels, str(directory), cfg=config))

    def simplified(self, gaussians: int | None) -> Splats:
        """Return the splats, merged down to a limit when there are more.

        Args:
            gaussians: The most splats to return; None returns them all.

        Returns:
            The world's own splats, or a simplified copy.

        Raises:
            InvalidRequestError: The limit is not a positive number.
        """
        if gaussians is None:
            return self.splats
        if not isinstance(gaussians, int) or isinstance(gaussians, bool) or gaussians <= 0:
            msg = f"gaussians is a positive number of splats, not {gaussians!r}"
            raise InvalidRequestError(msg)
        return merged(self.splats, gaussians, self.size_limit)


def merged(splats: Splats, count: int, size_limit: float | None) -> Splats:
    """Merge neighbouring splats until at most a number of them are left.

    This is the one place that merges the splats of a world, for a file and for its levels of detail. Two splats merge
    into a larger one, which can be over the limit of the world. So the few that already measure `ASIDE` of it sit out
    the merge, and what is still over the limit after it is dropped: a few splats less than asked may be left.

    Args:
        splats: The splats.
        count: The most splats to return.
        size_limit: The limit the world carries (`World.size_limit`).

    Returns:
        The same splats when there are no more than that, or a simplified copy.

    Raises:
        InvalidRequestError: So few splats were asked for that every one is over the limit.
    """
    if count >= splat_count(splats):
        return splats
    from fornax.training.save import simplify  # noqa: PLC0415  only an export needs the splat library

    if size_limit is None:
        return simplify(splats, count=count, cfg=_simplify_config())
    large = oversized(splats, ASIDE * size_limit)
    if int(large.sum()) >= count:
        large = torch.zeros_like(large)
    aside = select(splats, large)
    small = simplify(select(splats, ~large), count=count - splat_count(aside), cfg=_simplify_config())
    joined = {name: torch.cat([rows, aside[name].to(rows)]) for name, rows in small.items()}
    fewer = without_oversized(Splats(joined).requires_grad_(False), size_limit)
    if not splat_count(fewer):
        msg = f"{count} splats are too few for this world: ask for more"
        raise InvalidRequestError(msg)
    return fewer


def write_splats(splats: Splats, targets: Sequence[Path]) -> None:
    """Write splats to files, each one complete or not at all.

    Args:
        splats: The splats.
        targets: The files, ``.sog`` or ``.ply``, in one folder. The folder is created.

    Raises:
        InvalidRequestError: Another file type.
    """
    kinds = [target.suffix.lower().removeprefix(".") for target in targets]
    for kind in kinds:
        if kind not in FORMATS:
            msg = f"a world is written as {' or '.join(FORMATS)}, not {kind}"
            raise InvalidRequestError(msg)
    from fornax.training.save import export_splats  # noqa: PLC0415  only an export needs the splat library

    folder = targets[0].parent
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as scratch:
        for target, kind in zip(targets, kinds, strict=True):
            written = Path(scratch) / f"world.{kind}"
            export_splats(squared(splats) if kind == "sog" else splats, path=str(written), formats=[kind])
            written.replace(target)


def squared(splats: Splats) -> Splats:
    """Fill splats up to the next square number with invisible ones, for the square pictures of a SOG file.

    Without them the exporter drops the faintest splats down to the square below. Each one is a copy of the smallest
    splat with no opacity, so it changes neither the space the file covers nor its precision.

    Args:
        splats: The splats.

    Returns:
        The same splats, or a copy with the invisible ones at the end.

    Example:
        >>> rows = Splats({"means": torch.zeros(5, 3), "scales": torch.zeros(5, 3), "opacities": torch.zeros(5)})
        >>> splat_count(squared(rows))
        9
    """
    count = splat_count(splats)
    side = isqrt(count)
    if side**2 == count:
        return splats
    extra = (side + 1) ** 2 - count
    smallest = splats["scales"].detach().sum(-1).argmin()
    filled = {
        name: torch.cat([rows.detach(), rows.detach()[smallest].expand(extra, *rows.shape[1:])])
        for name, rows in splats.items()
    }
    filled["opacities"][count:] = INVISIBLE
    return Splats({name: torch.nn.Parameter(rows, requires_grad=False) for name, rows in filled.items()})


def _on_host(splats: Splats) -> Splats:
    """Copy splats to host memory, so that the card holds one level of detail at a time."""
    return Splats({name: torch.nn.Parameter(rows.detach().cpu(), requires_grad=False) for name, rows in splats.items()})


def _simplify_config() -> SimplifyConfig:
    from fornax.training.save import SimplifyConfig  # noqa: PLC0415  only an export needs the splat library

    from mundus.fast.surfels import EIGH_BATCH  # noqa: PLC0415

    return SimplifyConfig(merge_chunk=EIGH_BATCH)
