# Adapted third-party source; see NOTICE in the folder above.
# The autoencoder is Copyright 2023 The HuggingFace Team, Apache License 2.0. The path from the encoder to the decoder
# and its adapter are Copyright (c) 2024 img-to-img-turbo, MIT License.
"""The autoencoder of Difix: the decoder receives the encoder's details."""

from __future__ import annotations

from typing import Final, override

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders.peft import PeftAdapterMixin
from diffusers.models.autoencoders.vae import Decoder, DiagonalGaussianDistribution, Encoder
from diffusers.models.modeling_utils import ModelMixin
from peft import LoraConfig
from torch import Tensor, nn

from ..highres.errors import DifixContractError

ADAPTER_RANK: Final = 4
"""Rank of the decoder's adapter in the published weights."""


class DifixVAE(ModelMixin, ConfigMixin, PeftAdapterMixin):
    """An autoencoder whose decoder adds projections of the encoder's activations, with adapter weights."""

    @register_to_config
    def __init__(
        self,
        *,
        in_channels: int = 3,
        out_channels: int = 3,
        down_block_types: tuple[str, ...] = ("DownEncoderBlock2D",) * 4,
        up_block_types: tuple[str, ...] = ("UpDecoderBlock2D",) * 4,
        block_out_channels: tuple[int, ...] = (128, 256, 512, 512),
        layers_per_block: int = 1,
        act_fn: str = "silu",
        latent_channels: int = 4,
        norm_num_groups: int = 32,
        sample_size: int = 32,  # noqa: ARG002  part of the published configuration
        scaling_factor: float = 0.18215,
        force_upcast: bool = True,  # noqa: ARG002  part of the published configuration
    ) -> None:
        super().__init__()
        self.scaling_factor = scaling_factor
        self.encoder = _Encoder(
            in_channels=in_channels,
            out_channels=latent_channels,
            down_block_types=down_block_types,
            block_out_channels=block_out_channels,
            layers_per_block=layers_per_block,
            act_fn=act_fn,
            norm_num_groups=norm_num_groups,
            double_z=True,
        )
        self.decoder = _Decoder(
            in_channels=latent_channels,
            out_channels=out_channels,
            up_block_types=up_block_types,
            block_out_channels=block_out_channels,
            layers_per_block=layers_per_block,
            act_fn=act_fn,
            norm_num_groups=norm_num_groups,
        )
        self.quant_conv = nn.Conv2d(2 * latent_channels, 2 * latent_channels, 1)
        self.post_quant_conv = nn.Conv2d(latent_channels, latent_channels, 1)
        first, second, third, fourth = block_out_channels
        self.decoder.skip_conv_1 = nn.Conv2d(third, fourth, 1, bias=False)
        self.decoder.skip_conv_2 = nn.Conv2d(second, fourth, 1, bias=False)
        self.decoder.skip_conv_3 = nn.Conv2d(first, third, 1, bias=False)
        self.decoder.skip_conv_4 = nn.Conv2d(first, second, 1, bias=False)
        suffixes = (
            "conv1",
            "conv2",
            "conv_in",
            "conv_shortcut",
            "conv",
            "conv_out",
            "skip_conv_1",
            "skip_conv_2",
            "skip_conv_3",
            "skip_conv_4",
            "to_k",
            "to_q",
            "to_v",
            "to_out.0",
        )
        targets = [name for name, _ in self.named_modules() if name.startswith("decoder.") and name.endswith(suffixes)]
        config = LoraConfig(r=ADAPTER_RANK, init_lora_weights="gaussian", target_modules=targets)
        self.add_adapter(config, adapter_name="vae_skip")

    def encode(self, images: Tensor) -> DiagonalGaussianDistribution:
        """Return the distribution of a picture's latents."""
        return DiagonalGaussianDistribution(self.quant_conv(self.encoder(images)))

    def decode(self, latents: Tensor) -> Tensor:
        """Decode latents, adding the details the encoder left for the decoder."""
        return self.decoder(self.post_quant_conv(latents))


class _Encoder(Encoder):
    current_down_blocks: list[Tensor] | None = None

    @override
    def forward(self, sample: Tensor) -> Tensor:
        sample = self.conv_in(sample)
        skips: list[Tensor] = []
        for block in self.down_blocks:
            skips.append(sample)
            sample = block(sample)
        sample = self.mid_block(sample)
        self.current_down_blocks = skips
        return self.conv_out(self.conv_act(self.conv_norm_out(sample)))


class _Decoder(Decoder):
    incoming_skip_acts: list[Tensor] | None = None
    skip_conv_1: nn.Module
    skip_conv_2: nn.Module
    skip_conv_3: nn.Module
    skip_conv_4: nn.Module

    @override
    def forward(self, sample: Tensor, latent_embeds: Tensor | None = None) -> Tensor:
        sample = self.mid_block(self.conv_in(sample), latent_embeds)
        sample = sample.to(next(self.up_blocks.parameters()).dtype)
        if self.incoming_skip_acts is None:
            raise DifixContractError("Missing DiFix encoder skips")
        projections = (self.skip_conv_1, self.skip_conv_2, self.skip_conv_3, self.skip_conv_4)
        for block, project, skip in zip(self.up_blocks, projections, reversed(self.incoming_skip_acts), strict=True):
            sample = block(sample + project(skip), latent_embeds)
        sample = self.conv_norm_out(sample) if latent_embeds is None else self.conv_norm_out(sample, latent_embeds)
        return self.conv_out(self.conv_act(sample))
