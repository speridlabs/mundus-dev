"""The geometry read from a panorama: distances, normals and masks on its own pixels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from orb import OrbOutput
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class Geometry:
    """What the depth model sees from the centre of a panorama.

    Attributes:
        rgb: (H, W, 3) colours in [0, 1].
        distance: (H, W) distance along each ray in metres; infinite where there is sky or no geometry.
        normal: (H, W, 3) surface normals.
        mask: (H, W) where there is geometry.
        sky_mask: (H, W) where there is sky.
    """

    rgb: Tensor
    distance: Tensor
    normal: Tensor
    mask: Tensor
    sky_mask: Tensor

    @property
    def height(self) -> int:
        """Height in pixels."""
        return int(self.distance.shape[0])

    @property
    def width(self) -> int:
        """Width in pixels."""
        return int(self.distance.shape[1])

    @property
    def valid(self) -> Tensor:
        """Where there is geometry and no sky."""
        return self.mask & ~self.sky_mask

    @classmethod
    def from_orb(cls, out: OrbOutput) -> Self:
        """Take the maps of the depth model's output."""
        return cls(rgb=out.rgb, distance=out.distance, normal=out.normal, mask=out.mask, sky_mask=out.sky_mask)
