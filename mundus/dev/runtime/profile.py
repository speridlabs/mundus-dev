"""How much of the card the walk needs, from the peaks measured for each step."""

from typing import Final

from mundus.memory import GIB

RESIDENT_BYTES: Final = 60_000_000_000
"""Free memory from which every image model stays on the card; below it, one at a time."""

WHOLE_BYTES: Final = 29 * GIB
"""Free memory from which the model that fills holes works with its 22 GiB of weights on the card.

Worlds were built that way with this process limited to 31 and to 28 GiB of a card, and not with 26. Below it, 10 GiB
of its blocks stay in host memory and visit the card one at a time.
"""

MINIMUM_BYTES: Final = 21 * GIB
"""Free memory below which a walk has no room to work."""

_WIDTHS: Final = (2048, 2560, 3072, 3840, 4096)
_PEAK: Final = (12.3, 17.9, 37.2, 37.2, 26.8)
_MARGIN: Final = 4.0


def native_peak(width: int) -> int:
    """Return the bytes the last refinement takes at a panorama's own width, up to 4096."""
    bucket = next(index for index, maximum in enumerate(_WIDTHS) if width <= maximum)
    return int((_PEAK[bucket] + _MARGIN) * GIB)
