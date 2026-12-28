"""What the banded decoder expects of the networks, checked before it replaces anything."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from types import MethodType
from typing import TYPE_CHECKING, Protocol, TypeGuard
from weakref import WeakMethod, ref

import torch
from torch import Tensor, nn

from .errors import DifixContractError, InvalidDifixInputError

if TYPE_CHECKING:
    from ..difix_models.vae import DifixVAE, _Decoder


class Refiner(Protocol):
    """Something with a Difix pipeline."""

    @property
    def pipe(self) -> _Pipeline:
        """The networks."""
        ...


class Resnet(Protocol):
    """A residual block of the autoencoder."""

    upsample: nn.Module | None
    downsample: nn.Module | None
    time_emb_proj: nn.Module | None
    time_embedding_norm: str
    pre_norm: bool
    norm1: nn.GroupNorm
    norm2: nn.GroupNorm
    nonlinearity: nn.Module
    dropout: nn.Module
    conv1: nn.Module
    conv2: nn.Module
    conv_shortcut: nn.Module | None
    output_scale_factor: float

    def __call__(self, value: Tensor, /, *, temb: Tensor | None) -> Tensor:
        """Run the block."""
        ...


def resolve[Module: nn.Module](target: ref[Module]) -> Module:
    """Return the module of a weak reference, or fail if it is gone."""
    layer = target()
    if layer is None:
        raise DifixContractError("DiFix module was released")
    return layer


def weak_forward[**Params](forward: Callable[Params, Tensor]) -> Callable[Params, Tensor]:
    """Wrap a module's forward so that it does not keep the module alive."""
    if not isinstance(forward, MethodType):
        return forward
    target = WeakMethod(forward)

    def invoke(*args: Params.args, **kwargs: Params.kwargs) -> Tensor:
        method = target()
        if method is None:
            raise DifixContractError("DiFix module was released")
        return method(*args, **kwargs)

    return invoke


def check_resnet(block: Resnet) -> None:
    """Refuse a residual block the banded decoder does not reproduce."""
    if (
        block.upsample is not None
        or block.downsample is not None
        or block.time_emb_proj is not None
        or block.time_embedding_norm not in ("default", "group")
        or not block.pre_norm
        or not isinstance(block.nonlinearity, nn.SiLU)
    ):
        raise DifixContractError("Unsupported DiFix VAE ResNet structure")


def up_blocks(decoder: _Decoder) -> list[DecoderBlock]:
    """Return the four blocks of the decoder."""
    blocks: list[DecoderBlock] = []
    for block in decoder.up_blocks:
        if not _is_decoder_block(block):
            raise DifixContractError("Expected DiFix decoder blocks")
        blocks.append(block)
    if len(blocks) != 4 or blocks[-1].upsamplers is not None:
        raise DifixContractError("Expected four DiFix decoder blocks with no final upsampler")
    for block in blocks[:3]:
        upsampler(block)
    return blocks


def upsampler(block: DecoderBlock) -> _Sampler:
    """Return the only upsampler of a block."""
    if block.upsamplers is None or len(block.upsamplers) != 1:
        raise DifixContractError("Expected a single DiFix upsampler")
    return block.upsamplers[0]


def decode_inputs(decoder: _Decoder, sample: Tensor, latent_embeds: Tensor | None) -> tuple[Tensor, list[Tensor]]:
    """Take what the decoder was given: the first activations and the encoder's details."""
    if decoder.training or torch.is_grad_enabled():
        raise DifixContractError("DiFix decode requires eval and no_grad")
    if latent_embeds is not None:
        raise DifixContractError("DiFix decode does not accept latent embeddings")
    if sample.ndim != 4 or sample.shape[0] != 1:
        raise InvalidDifixInputError("DiFix decode requires one NCHW sample")
    incoming = decoder.incoming_skip_acts
    if incoming is None or len(incoming) != 4:
        raise DifixContractError("DiFix decode requires four learned image skips")
    decoder.incoming_skip_acts = None
    sample = decoder.mid_block(decoder.conv_in(sample), None)
    return sample.to(next(decoder.up_blocks.parameters()).dtype), incoming


def projections(decoder: _Decoder) -> tuple[nn.Module, ...]:
    """Return the projections of the encoder's details, from the smallest resolution to the largest."""
    return decoder.skip_conv_1, decoder.skip_conv_2, decoder.skip_conv_3, decoder.skip_conv_4


def output_norm(decoder: _Decoder) -> nn.GroupNorm:
    """Return the last normalization of the decoder."""
    if not isinstance(decoder.conv_norm_out, nn.GroupNorm):
        raise DifixContractError("Expected DiFix output GroupNorm")
    return decoder.conv_norm_out


def _is_decoder_block(block: nn.Module) -> TypeGuard[DecoderBlock]:
    return isinstance(getattr(block, "resnets", None), nn.ModuleList) and hasattr(block, "upsamplers")


class DecoderBlock(Protocol):
    """A block of the decoder."""

    resnets: Sequence[Resnet]
    upsamplers: Sequence[_Sampler] | None

    def __call__(self, value: Tensor, temb: Tensor | None, /) -> Tensor:
        """Run the block."""
        ...


class _Sampler(Protocol):
    conv: nn.Module

    def __call__(self, value: Tensor, /) -> Tensor: ...


class _Pipeline(Protocol):
    @property
    def vae(self) -> DifixVAE: ...

    @property
    def unet(self) -> nn.Module: ...
