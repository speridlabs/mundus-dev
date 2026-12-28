"""The width a world is worked at."""

from __future__ import annotations

from typing import Final, Literal

from mundus.errors import InvalidRequestError
from mundus.types.panorama import K2, K4, Resolution

type WorkingWidth = Literal["auto", "2k", "4k"] | int | Resolution
"""The most a world is worked at: ``"auto"`` and ``"4k"`` are 4096 pixels wide, ``"2k"`` 2048, or a number of pixels."""

MINIMUM: Final = 32
"""The narrowest working width accepted, in pixels."""

_NAMED: Final = {"auto": K4, "2k": K2, "4k": K4}


def working_resolution(value: WorkingWidth, source: Resolution) -> Resolution:
    """Return the resolution a panorama is worked at: its own, or less when the request or the limit asks for less.

    Args:
        value: The most the request asks for.
        source: The panorama's own resolution.

    Returns:
        The working resolution: never more than the panorama's own, nor than 4096 x 2048.

    Raises:
        InvalidRequestError: The width is not an even number from 32 to 4096.

    Example:
        >>> working_resolution("auto", Resolution(3200)).width, working_resolution("2k", Resolution(3200)).width
        (3200, 2048)
    """
    most = _parse(value)
    if most is None or not MINIMUM <= most.width <= K4.width:
        msg = f"resolution is 'auto', '2k', '4k' or an even width from {MINIMUM} to {K4.width}, not {value!r}"
        raise InvalidRequestError(msg)
    return source if source.width <= most.width else most


def _parse(value: WorkingWidth) -> Resolution | None:
    if isinstance(value, str):
        return _NAMED.get(value.lower())
    if isinstance(value, Resolution):
        return value
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0 or value % 2:
        return None
    return Resolution(value)
