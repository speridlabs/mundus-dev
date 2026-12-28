# Adapted third-party source, Apache License 2.0:
# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates.
# Local changes: specialize to one image and pre-encode both prompts for reuse across a walk.
"""FLUX.1 Fill with a negative prompt, for one image, with prompts encoded once for the whole walk."""

from dataclasses import dataclass

import numpy as np
import torch
from diffusers.pipelines.flux.pipeline_flux_fill import FluxFillPipeline, calculate_shift, retrieve_timesteps
from PIL import Image
from torch import Tensor

from ...render.types import InvalidRenderError
from .. import constants


@dataclass(frozen=True, slots=True)
class PromptEmbeds:
    """An encoded prompt with its negative."""

    prompt: str
    tokens: Tensor
    pooled: Tensor
    text_ids: Tensor

    def to(self, device: torch.device) -> "PromptEmbeds":
        """Return them on another device."""
        return PromptEmbeds(self.prompt, self.tokens.to(device), self.pooled.to(device), self.text_ids.to(device))


@torch.no_grad()
def encode_prompt(pipe: FluxFillPipeline, prompt: str) -> PromptEmbeds:
    """Encode a prompt and the negative prompt of the walk."""

    def encode(text: str) -> tuple[Tensor, Tensor, Tensor]:
        tokens, pooled, text_ids = pipe.encode_prompt(
            prompt=text,
            prompt_2=text,
            device=pipe.device,
            num_images_per_prompt=1,
            max_sequence_length=constants.FILL_PROMPT_TOKENS,
        )
        if tokens is None or pooled is None:
            raise InvalidRenderError("FLUX requires T5 and CLIP embeddings")
        return tokens, pooled, text_ids

    tokens, pooled, text_ids = encode(prompt)
    negative, negative_pooled, _ = encode(constants.FILL_NEGATIVE_PROMPT)
    return PromptEmbeds(prompt, torch.cat((negative, tokens)), torch.cat((negative_pooled, pooled)), text_ids)


@torch.no_grad()
def fill_cfg(pipe: FluxFillPipeline, embeds: PromptEmbeds, image: Image.Image, mask_image: Image.Image) -> Tensor:
    """Fill the white parts of a mask in an image."""
    generator = torch.Generator("cpu").manual_seed(constants.FLUX_SEED)
    width, height = image.size
    device, dtype = pipe.device, embeds.tokens.dtype
    initial = pipe.image_processor.preprocess(image, height=height, width=width).float()
    timesteps = _timesteps(pipe, width, height)
    channels = pipe.vae.config.latent_channels
    latents, image_ids = pipe.prepare_latents(
        initial,
        timesteps[:1].repeat(1),
        1,
        channels,
        height,
        width,
        dtype,
        device,
        generator,
    )
    mask = pipe.mask_processor.preprocess(mask_image, height=height, width=width)
    masked_image = (initial * (1 - mask)).to(device=device, dtype=dtype)
    mask_latents, masked_latents = pipe.prepare_mask_latents(
        mask,
        masked_image,
        1,
        channels,
        1,
        height,
        width,
        dtype,
        device,
        generator,
    )
    conditioning = torch.cat((masked_latents, mask_latents), dim=-1)
    guidance = None
    if pipe.transformer.config.guidance_embeds:
        guidance = torch.full((2,), constants.FILL_GUIDANCE_SCALE, device=device, dtype=torch.float32)

    for step in timesteps:
        hidden = torch.cat((latents, conditioning), dim=2)
        prediction = pipe.transformer(
            hidden_states=torch.cat((hidden, hidden)),
            timestep=step.expand(2).to(latents.dtype) / 1000,
            guidance=guidance,
            pooled_projections=embeds.pooled,
            encoder_hidden_states=embeds.tokens,
            txt_ids=embeds.text_ids,
            img_ids=image_ids,
            joint_attention_kwargs=None,
            return_dict=False,
        )[0]
        negative, positive = prediction.chunk(2, dim=0)
        noise = negative + constants.FILL_TRUE_CFG * (positive - negative)
        latents = pipe.scheduler.step(noise, step, latents, return_dict=False)[0]

    unpacked = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor)
    unpacked = unpacked / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    decoded = pipe.vae.decode(unpacked, return_dict=False)[0]
    result = pipe.image_processor.postprocess(decoded, output_type="pt")
    if not isinstance(result, Tensor):
        raise InvalidRenderError("FLUX did not decode a tensor")
    return result[0].float()


def _timesteps(pipe: FluxFillPipeline, width: int, height: int) -> Tensor:
    steps = constants.FILL_NUM_STEPS
    config = pipe.scheduler.config
    factor = 2 * pipe.vae_scale_factor
    shift = calculate_shift(
        (height // factor) * (width // factor),
        config.get("base_image_seq_len", 256),
        config.get("max_image_seq_len", 4096),
        config.get("base_shift", 0.5),
        config.get("max_shift", 1.15),
    )
    sigmas = np.linspace(1.0, 1 / steps, steps).tolist()
    _, count = retrieve_timesteps(pipe.scheduler, steps, pipe.device, sigmas=sigmas, mu=shift)
    return pipe.get_timesteps(count, constants.FILL_STRENGTH, pipe.device)[0]
