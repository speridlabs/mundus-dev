"""Where the bands of the decoder start, end and overlap."""

from dataclasses import dataclass

from torch import Tensor

from ..errors import DifixContractError, InvalidDifixInputError


@dataclass(frozen=True, slots=True)
class AxisWindow:
    """A band of rows: the part it owns and the rows around it that its convolutions read."""

    total: int
    core_start: int
    core_end: int
    halo: int

    @property
    def tile_start(self) -> int:
        """First row it reads."""
        return max(self.core_start - self.halo, 0)

    @property
    def tile_end(self) -> int:
        """The row after the last it reads."""
        return min(self.core_end + self.halo, self.total)

    @property
    def tile_size(self) -> int:
        """Number of rows it reads."""
        return self.tile_end - self.tile_start

    def crop(self, tensor: Tensor) -> Tensor:
        """Take the rows of the band from a whole tensor."""
        if tensor.ndim != 4 or tensor.shape[-2] != self.total:
            raise InvalidDifixInputError(f"Expected NCHW height {self.total}, got {tuple(tensor.shape)}")
        return tensor[:, :, self.tile_start : self.tile_end]

    def core(self, tensor: Tensor) -> Tensor:
        """Take the rows the band owns from its tile."""
        if tensor.ndim != 4 or tensor.shape[-2] != self.tile_size:
            raise InvalidDifixInputError(f"Expected band height {self.tile_size}, got {tuple(tensor.shape)}")
        return tensor[:, :, self.core_start - self.tile_start : self.core_end - self.tile_start]


@dataclass(frozen=True, slots=True)
class BandSpec:
    """A band before and after the upsampling that doubles its rows."""

    output: AxisWindow
    source: AxisWindow


@dataclass(frozen=True, slots=True)
class BandPlan:
    """The bands of one resolution."""

    output_height: int
    width: int
    bands: tuple[BandSpec, ...]

    def stitch(self, tiles: list[Tensor]) -> Tensor:
        """Put the rows each band owns together."""
        if len(tiles) != len(self.bands):
            raise InvalidDifixInputError("Tile count does not match the band plan")
        output = tiles[0].new_empty((*tiles[0].shape[:2], self.output_height, self.width))
        for spec, tile in zip(self.bands, tiles, strict=True):
            window = spec.output
            if tile.shape[-1] != self.width:
                raise InvalidDifixInputError("Band width changed")
            output[:, :, window.core_start : window.core_end] = window.core(tile)
        return output


def build_band_plan(output_height: int, width: int, *, output_tile: int = 768, output_core: int = 576) -> BandPlan:
    """Cut a height into bands that overlap."""
    if min(output_height, width, output_tile, output_core) <= 0:
        raise InvalidDifixInputError("Output dimensions and band geometry must be positive")
    if output_height % 2 or output_tile % 2 or output_core % 2:
        raise InvalidDifixInputError("Output height and band geometry must be even")
    overlap = output_tile - output_core
    if overlap <= 0 or overlap % 4:
        raise InvalidDifixInputError("Band overlap must be positive and the halo must map exactly to half resolution")
    bands: list[BandSpec] = []
    for start in range(0, output_height, output_core):
        end = min(start + output_core, output_height)
        bands.append(
            BandSpec(
                AxisWindow(output_height, start, end, overlap // 2),
                AxisWindow(output_height // 2, start // 2, end // 2, overlap // 4),
            )
        )
    return BandPlan(output_height, width, tuple(bands))


def decoder_plans(sample: Tensor, half_skip: Tensor, full_skip: Tensor) -> tuple[BandPlan, BandPlan]:
    """Plan the bands of the decoder's two largest resolutions."""
    height, width = full_skip.shape[-2:]
    if width % 4 or sample.shape[-2:] != (height // 4, width // 4) or half_skip.shape[-2:] != (height // 2, width // 2):
        raise DifixContractError("DiFix quarter-resolution cut and half-resolution skip must align with the full skip")
    full = build_band_plan(height, width)
    half = build_band_plan(height // 2, width // 2, output_tile=384, output_core=288)
    if any(low.output != high.source for low, high in zip(half.bands, full.bands, strict=True)):
        raise DifixContractError("Misaligned DiFix decoder bands")
    return half, full
