"""A 360-degree equirectangular panorama and its resolution."""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Self, override

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch import Tensor

from mundus.errors import InvalidPanoramaError, InvalidRequestError, PanoramaTooSmallError

if TYPE_CHECKING:
    from collections.abc import Iterator

    import iris360

CHANNELS: Final = 3
"""Colour channels of an image, and the axes of an image array."""

BYTE: Final = 255

WIDEST_FILE: Final = 16384
"""The widest panorama file that is read, in pixels: 16384 x 8192."""


@dataclass(frozen=True, slots=True)
class Resolution:
    """The size of a panorama, given by its width: the height is half of it.

    Attributes:
        width: Width in pixels, even.
    """

    width: int

    def __post_init__(self) -> None:
        """Refuse a width that is not a positive even number."""
        if not isinstance(self.width, int) or self.width <= 0 or self.width % 2:
            msg = f"the width of a panorama is a positive even number of pixels, not {self.width!r}"
            raise InvalidRequestError(msg)

    @property
    def height(self) -> int:
        """Height in pixels."""
        return self.width // 2

    @property
    def size(self) -> tuple[int, int]:
        """(height, width) in pixels."""
        return self.height, self.width

    @override
    def __str__(self) -> str:
        """Return ``width x height``."""
        return f"{self.width} x {self.height}"


K2: Final = Resolution(2048)
"""2048 x 1024, the smallest panorama a world is built from."""

K4: Final = Resolution(4096)
"""4096 x 2048, the largest size a world is worked at."""


@dataclass(frozen=True, slots=True)
class Panorama:
    """A 360-degree equirectangular panorama.

    The centre of the image looks straight ahead, the left and right edges meet behind the viewer, the top row is
    straight up and the bottom row straight down.

    Attributes:
        rgb: (H, W, 3) float32 in [0, 1] with W = 2H. Bytes and values up to 255 are brought to that range.
        prompt: What iris-360 was told when it made the panorama, after its prompt enhancer; "" for any other.
        notes: What the request changed on its way to iris-360, such as a photograph brought to a supported shape.
        pixels: The bytes the panorama was made from, or None when it was given as floating-point numbers. `to` sends
            them and divides on the new device: a card and a processor round the division by 255 differently, so the
            colours of a file depend only on where they are used, not on where the file was read.
    """

    rgb: Tensor
    prompt: str = ""
    notes: tuple[str, ...] = ()
    pixels: Tensor | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Check the shape and bring the colours to [0, 1]."""
        shape = tuple(self.rgb.shape)
        if len(shape) != CHANNELS or shape[0] == 0 or shape[1] != 2 * shape[0] or shape[2] != CHANNELS:
            raise InvalidPanoramaError(not_a_panorama(shape))
        if self.rgb.dtype == torch.uint8:
            object.__setattr__(self, "pixels", self.rgb)
        object.__setattr__(self, "rgb", _unit_range(self.rgb))

    @property
    def height(self) -> int:
        """Height in pixels."""
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        """Width in pixels."""
        return int(self.rgb.shape[1])

    @property
    def resolution(self) -> Resolution:
        """The panorama's size."""
        return Resolution(self.width)

    @property
    def device(self) -> torch.device:
        """The device the colours are on."""
        return self.rgb.device

    def to(self, device: torch.device | str) -> Panorama:
        """Return the panorama on another device."""
        if self.device == torch.device(device):
            return self
        return replace(self, rgb=(self.rgb if self.pixels is None else self.pixels).to(device))

    @classmethod
    def open(cls, path: str | Path) -> Self:
        """Read a panorama from an image file.

        Args:
            path: The file.

        Returns:
            The panorama, in host memory.

        Raises:
            InvalidPanoramaError: The file cannot be read, is not 2:1 or has more than 16384 x 8192 pixels.
        """
        with _opened(path) as image:
            return cls.from_image(image)

    @classmethod
    def from_image(cls, image: Image.Image, *, prompt: str = "", notes: tuple[str, ...] = ()) -> Self:
        """Take the pixels of a PIL image; the class describes the other arguments."""
        return cls(torch.from_numpy(np.array(image.convert("RGB"))), prompt=prompt, notes=notes)

    def image(self) -> Image.Image:
        """Return the panorama as an 8-bit RGB PIL image."""
        pixels = (self.rgb.clamp(0, 1) * BYTE).round().to(torch.uint8).cpu().contiguous()
        return Image.fromarray(pixels.numpy())

    def save(self, path: str | Path, *, quality: int | None = None, description: str | None = None) -> Path:
        """Write the panorama with the metadata 360-degree viewers read.

        Args:
            path: ``.png`` (default) or ``.jpg`` / ``.jpeg``. Parent folders are created.
            quality: JPEG quality from 1 to 95; required for a JPEG, refused for a PNG.
            description: Text stored in the file; None stores the prompt.

        Returns:
            The written path.

        Raises:
            InvalidRequestError: The file type or the quality is not supported.

        Example:
            >>> result.panorama.save("lake.png")  # doctest: +SKIP
            PosixPath('lake.png')
        """
        from iris360.errors import InvalidRequestError as Refused  # noqa: PLC0415  only writing needs iris-360
        from iris360.saving import write_image  # noqa: PLC0415

        try:
            told = self.prompt if description is None else description
            return write_image(self.image(), path, quality=quality, description=told)
        except Refused as refusal:
            raise InvalidRequestError(str(refusal)) from refusal


type PanoramaLike = Panorama | iris360.Panorama | str | Path | Image.Image | np.ndarray | Tensor
"""A panorama in any form a request accepts: a path, a PIL image, an (H, W, 3) array or tensor, a (3, H, W) tensor, or
one that iris-360 returned."""


def parse_panorama(source: PanoramaLike, device: torch.device | None = None) -> Panorama:
    """Read a panorama from any of the forms a request accepts.

    Args:
        source: The panorama.
        device: Where to put it; None leaves it where it is.

    Returns:
        The panorama.

    Raises:
        InvalidPanoramaError: It cannot be read, is not 2:1 or holds values that are not colours.

    Example:
        >>> parse_panorama(torch.zeros(1024, 2048, 3)).resolution
        Resolution(width=2048)
    """
    panorama = Panorama.open(source) if isinstance(source, str | Path) else _in_memory(source)
    return panorama if device is None else panorama.to(device)


def file_size(path: str | Path) -> Resolution:
    """Return the size of a panorama file without decoding it, so that a wrong one is refused before any work.

    Args:
        path: The file.

    Returns:
        Its size.

    Raises:
        InvalidPanoramaError: There is no such file, it is not an image, it is not 2:1 or it is too large.
    """
    with _opened(path) as image:
        width, height = image.size
    if width != 2 * height:
        raise InvalidPanoramaError(not_a_panorama((height, width, CHANNELS)))
    return Resolution(width)


def check_size(source: Resolution) -> None:
    """Refuse a panorama below 2048 x 1024.

    Args:
        source: The panorama's size.

    Raises:
        PanoramaTooSmallError: It is smaller.
    """
    if source.width < K2.width:
        msg = f"this panorama is {source} pixels; a world needs one of at least {K2}"
        raise PanoramaTooSmallError(msg)


def not_a_panorama(shape: tuple[int, ...]) -> str:
    """Say why an image of this (height, width, channels) shape is not a 360-degree panorama."""
    if len(shape) == CHANNELS and shape[2] == CHANNELS:
        return (
            f"a 360-degree panorama is twice as wide as it is high; this image is {shape[1]} x {shape[0]}. "
            "Give ordinary photographs as images="
        )
    return f"a panorama has the shape (height, width, 3), not {shape}"


def _in_memory(source: object) -> Panorama:
    if isinstance(source, Panorama):
        return source
    if isinstance(source, Image.Image):
        return Panorama.from_image(source)
    if isinstance(source, np.ndarray):
        source = torch.from_numpy(np.require(source, requirements=["C", "W"]))
    rgb = getattr(source, "rgb", source)
    if not isinstance(rgb, Tensor):
        msg = f"a panorama is a path, an image, an array or a tensor, not {type(source).__name__}"
        raise InvalidPanoramaError(msg)
    if rgb.ndim == CHANNELS and rgb.shape[0] == CHANNELS and rgb.shape[2] != CHANNELS:
        rgb = rgb.permute(1, 2, 0)
    told = getattr(getattr(source, "prompt", None), "text", "")  # a panorama of iris-360 carries its prompt
    return Panorama(rgb, prompt=told)


def _unit_range(rgb: Tensor) -> Tensor:
    if rgb.dtype == torch.uint8:
        return rgb.float().div_(BYTE)
    if not rgb.is_floating_point():
        msg = f"the colours of a panorama are bytes or floating-point numbers, not {rgb.dtype}"
        raise InvalidPanoramaError(msg)
    low, high = torch.aminmax(rgb.detach())
    if not (low >= 0 and high <= BYTE):
        msg = "the colours of a panorama are finite numbers in [0, 1] or [0, 255]"
        raise InvalidPanoramaError(msg)
    values = rgb.float()
    return values / BYTE if high > 1 else values


@contextmanager
def _opened(path: str | Path) -> Iterator[Image.Image]:
    """Open an image file for reading, and say in plain words why one cannot be used."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)  # our own limit is checked instead
            with Image.open(Path(path).expanduser()) as image:
                _check_area(path, image.width * image.height)
                yield image
    except Image.DecompressionBombError as error:  # Pillow's own limit, a little above ours
        raise InvalidPanoramaError(_too_large(path)) from error
    except FileNotFoundError as error:
        msg = f"there is no file {path}"
        raise InvalidPanoramaError(msg) from error
    except (OSError, UnidentifiedImageError) as error:
        msg = f"{path} is not an image that can be read ({error})"
        raise InvalidPanoramaError(msg) from error


def _check_area(path: str | Path, pixels: int) -> None:
    if pixels > WIDEST_FILE * WIDEST_FILE // 2:
        raise InvalidPanoramaError(_too_large(path))


def _too_large(path: str | Path) -> str:
    return f"{path} is too large: a panorama file has at most {Resolution(WIDEST_FILE)} pixels"
