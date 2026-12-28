"""The Difix networks and their single denoising step."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final, override

import torch
from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from torch import Tensor, nn
from transformers import CLIPTextModel, CLIPTokenizer

from mundus.progress import only_errors

from ..highres.errors import DifixContractError
from .spatial import YawPadding, pair_attention
from .vae import ADAPTER_RANK, DifixVAE

PUBLISHED: Final = {"lora_rank": ADAPTER_RANK, "gamma": 1.0, "ignore_skip": False}
"""Settings of the published autoencoder that have one value: the adapter's rank, and details that pass whole."""


class DifixPipeline(nn.Module):
    """Encodes a picture, takes one denoising step and decodes it with the encoder's details carried across."""

    def __init__(
        self,
        vae: DifixVAE,
        unet: UNet2DConditionModel,
        scheduler: DDPMScheduler,
        text_encoder: CLIPTextModel,
        tokens: Tensor,
        *,
        reference: bool,
        attention_mask: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.unet = unet
        self.scheduler = scheduler
        self.text_encoder = text_encoder
        self.register_buffer("tokens", tokens, persistent=False)
        self.register_buffer("attention_mask", attention_mask, persistent=False)
        if reference:
            pair_attention(self.unet)
        self.yaw = YawPadding(self)
        self.eval()

    @torch.no_grad()
    @override
    def forward(self, image: Tensor, reference: Tensor | None, timestep: int, seed: int) -> Tensor:
        """Refine a picture, with an optional reference, from a seed."""
        generator = torch.Generator(device="cpu").manual_seed(seed)
        prompt = self.text_encoder(self.tokens, attention_mask=self.attention_mask)[0]
        pixels = 2.0 * image - 1.0
        if reference is not None:
            pixels = torch.cat((pixels, 2.0 * reference - 1.0))
            prompt = torch.cat((prompt, prompt))
        self.scheduler.set_timesteps(timesteps=[timestep], device=prompt.device)
        try:
            latents = self.vae.encode(pixels.to(prompt)).sample(generator) * self.vae.scaling_factor
            scaled = self.scheduler.scale_model_input(latents, timestep)
            prediction = self.unet(scaled, self.scheduler.timesteps[0], encoder_hidden_states=prompt, return_dict=False)
            denoised = self.scheduler.step(prediction[0], timestep, latents, generator=generator, return_dict=False)[0]
            skips = self.vae.encoder.current_down_blocks
            if skips is None:
                raise DifixContractError("DiFix encoder did not produce skips")
            self.vae.decoder.incoming_skip_acts = [skip[:1] for skip in skips] if reference is not None else skips
            self.vae.encoder.current_down_blocks = None
            del skips
            decoded = self.vae.decode(denoised[:1] / self.vae.scaling_factor)
        finally:
            self.vae.encoder.current_down_blocks = None
            self.vae.decoder.incoming_skip_acts = None
        return (decoded * 0.5 + 0.5).clamp(0, 1)


def check_autoencoder(folder: Path) -> None:
    """Refuse an autoencoder published with other settings than the ones `DifixVAE` is written for."""
    published = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    different = [name for name, value in PUBLISHED.items() if published.get(name, value) != value]
    if different:
        raise DifixContractError(f"the autoencoder in {folder} has other settings: {', '.join(different)}")


def load_pipeline(snapshot: Path, *, reference: bool) -> DifixPipeline:
    """Read the networks of a Difix folder in bfloat16."""
    snapshot = snapshot.resolve(strict=True)
    dtype = torch.bfloat16
    check_autoencoder(snapshot / "vae")
    with only_errors("diffusers.configuration_utils"):  # it warns about the settings that were just checked
        vae = DifixVAE.from_pretrained(snapshot / "vae", local_files_only=True, torch_dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(snapshot / "unet", local_files_only=True, torch_dtype=dtype)
    text_encoder = CLIPTextModel.from_pretrained(snapshot / "text_encoder", local_files_only=True, dtype=dtype)
    tokenizer = CLIPTokenizer.from_pretrained(snapshot / "tokenizer", local_files_only=True)
    tokens = tokenizer(
        ["remove degradation"],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    attention_mask = tokens.attention_mask if getattr(text_encoder.config, "use_attention_mask", False) else None
    scheduler = DDPMScheduler.from_pretrained(
        snapshot / "scheduler",
        local_files_only=True,
        steps_offset=1,
        clip_sample=False,
    )
    return DifixPipeline(
        vae,
        unet,
        scheduler,
        text_encoder,
        tokens.input_ids,
        reference=reference,
        attention_mask=attention_mask,
    )
