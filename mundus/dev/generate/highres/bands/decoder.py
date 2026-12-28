"""The decoder of Difix, run band by band where its activations are largest."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import ref

from torch import Tensor

from ..contracts import DecoderBlock, Resnet, check_resnet, decode_inputs, output_norm, projections, resolve, upsampler
from ..errors import DifixContractError
from .geometry import BandPlan, decoder_plans
from .groupnorm import normalize_bands

if TYPE_CHECKING:
    from ...difix_models.vae import _Decoder


@dataclass(frozen=True, slots=True)
class BandedDecoder:
    """Decodes in bands that share their normalization statistics, so the picture is the same as in one piece."""

    target: ref[_Decoder]
    blocks: list[DecoderBlock]

    def __call__(self, sample: Tensor, latent_embeds: Tensor | None = None) -> Tensor:
        """Decode a latent."""
        decoder = resolve(self.target)
        sample, incoming = decode_inputs(decoder, sample, latent_embeds)
        sample = self.blocks[0](sample + decoder.skip_conv_1(incoming.pop()), None)
        sample = sample + decoder.skip_conv_2(incoming.pop())
        for layer in self.blocks[1].resnets:
            sample = layer(sample, temb=None)

        half_skip, full_skip = incoming.pop(), incoming.pop()
        half, full = decoder_plans(sample, half_skip, full_skip)
        tiles = self._upsample([band.source.crop(sample) for band in half.bands], half_skip, half, 1)
        del sample, half_skip
        for layer in self.blocks[2].resnets:
            tiles = _resnet(layer, tiles, half)

        tiles = self._upsample(tiles, full_skip, full, 2)
        del full_skip
        for layer in self.blocks[3].resnets:
            tiles = _resnet(layer, tiles, full)
        tiles = normalize_bands(tiles, full, output_norm(decoder))
        tiles = [decoder.conv_act(tile) for tile in tiles]
        tiles = [decoder.conv_out(tile) for tile in tiles]
        return full.stitch(tiles)

    def _upsample(self, tiles: list[Tensor], skip: Tensor, plan: BandPlan, index: int) -> list[Tensor]:
        decoder = resolve(self.target)
        projection = projections(decoder)[index + 1]
        resize = upsampler(self.blocks[index])
        output: list[Tensor] = []
        for spec, tile in zip(plan.bands, tiles, strict=True):
            value = resize(tile)
            if value.shape[-2:] != (spec.output.tile_size, plan.width):
                raise DifixContractError("DiFix upsampler produced a misaligned band")
            output.append(value + projection(spec.output.crop(skip)))
            del value
        return output


def _resnet(block: Resnet, tiles: list[Tensor], plan: BandPlan) -> list[Tensor]:
    check_resnet(block)
    hidden = normalize_bands(tiles, plan, block.norm1)
    hidden = [block.conv1(block.nonlinearity(value)) for value in hidden]
    hidden = normalize_bands(hidden, plan, block.norm2)
    hidden = [block.conv2(block.dropout(block.nonlinearity(value))) for value in hidden]
    if block.conv_shortcut is not None:
        tiles = [block.conv_shortcut(tile) for tile in tiles]
    return [(skip + value) / block.output_scale_factor for skip, value in zip(tiles, hidden, strict=True)]
