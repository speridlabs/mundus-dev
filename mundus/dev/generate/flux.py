"""Filling the holes of a panorama with FLUX.1 Fill and the OneReward transformer."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from mundus import weights

from ..mask.fill import close_islands, working_width
from ..mask.stitch import known_canvas, stitch_fill_mask
from ..render.frame import WalkFrame
from ..render.types import RenderBundle, RenderedPanorama
from ..runtime.visits import keep_in_host
from . import constants
from .erp import roll_for_fill
from .highres.erp_resampler import downsample_erp, upsample_erp_bicubic

if TYPE_CHECKING:
    from diffusers.pipelines.flux.pipeline_flux_fill import FluxFillPipeline

    from .vendor.flux_fill_cfg import PromptEmbeds


class FluxFillInpainter:
    """The model that fills holes. Its text encoders are apart (`mundus.dev.generate.prompt.PromptEncoder`).

    Args:
        root: The folder of the weights.
        visiting: Keep the single-stream blocks of the transformer, 10 of its 22 GiB, in host memory: each visits the
            card while it computes. The picture is the same and takes some seconds more.
    """

    def __init__(self, root: Path, *, visiting: bool = False) -> None:
        self.visiting = visiting
        self.pipe = _load_pipeline(root)
        if visiting:
            keep_in_host(self.pipe.transformer.single_transformer_blocks)
        self.pipe.vae.enable_slicing()

    def inpaint_panorama(
        self,
        bundles: list[RenderBundle],
        known: RenderedPanorama,
        render_res: int,
        refine_working: Callable[[Tensor, int], Tensor],
        frame: WalkFrame,
        prompt: PromptEmbeds,
    ) -> tuple[Tensor, list[np.ndarray], list[np.ndarray], int]:
        """Fill the holes seen from a new position.

        The canvas is at most 2048 pixels wide; `refine_working` refines it there, and it is interpolated to the width
        of the panorama at the end.

        Returns:
            The painted panorama, the holes and the closed islands of each cube face, and how far it was turned.
        """
        hole, masks, islands = stitch_fill_mask(bundles, render_res, device=self.pipe.device)
        erp = known_canvas(known, hole)
        native_height, native_width = hole.shape
        shift = frame.roll_px(native_width)
        if shift:
            erp = torch.roll(erp, -shift, dims=1)
            hole = torch.roll(hole, -shift, dims=1)

        width = working_width(native_width)
        _, _, native_roll = roll_for_fill(erp, hole)
        working_roll = round(native_roll * width / native_width) % width
        native_roll = round(working_roll * native_width / width) % native_width
        if native_roll:
            erp = torch.roll(erp, -native_roll, dims=1)
            hole = torch.roll(hole, -native_roll, dims=1)
        rgb, working_hole = working_canvas(erp.cpu().numpy(), hole.cpu().numpy(), width)
        image = Image.fromarray(np.rint(rgb * 255).astype(np.uint8))
        mask = Image.fromarray((working_hole * 255).astype(np.uint8)).convert("RGB")
        output = self.fill_working(image, mask, prompt)
        filled = torch.where(
            torch.from_numpy(working_hole).to(erp.device).unsqueeze(0),
            output,
            torch.from_numpy(rgb).to(erp.device).permute(2, 0, 1),
        )
        refined = refine_working(filled, working_roll + frame.roll_px(width))
        painted = upsample_erp_bicubic(refined, (native_height, native_width), transfer="linear_srgb")
        return painted, masks, islands, native_roll + shift

    def fill_working(self, image: Image.Image, mask: Image.Image, prompt: PromptEmbeds) -> Tensor:
        """Fill the white parts of `mask` in a picture, from the encoded prompt."""
        from diffusers.hooks.first_block_cache import FirstBlockCacheConfig

        from .vendor.flux_fill_cfg import fill_cfg

        attention = (
            sdpa_kernel(
                [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION],
                set_priority=True,
            )
            if self.pipe.device.type == "cuda"
            else nullcontext()
        )
        transformer = self.pipe.transformer
        transformer.enable_cache(FirstBlockCacheConfig(threshold=constants.FILL_FBCACHE_THRESHOLD))
        try:
            with attention, transformer.cache_context("fill"):
                return fill_cfg(self.pipe, prompt.to(self.pipe.device), image, mask)
        finally:
            transformer.disable_cache()


def working_canvas(erp: np.ndarray, hole: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a panorama and its hole to the working width; a pixel mostly hole counts as hole."""
    rgb, coverage = downsample_erp(
        erp,
        (width // 2, width),
        transfer="linear_srgb",
        coverage=(~hole).astype(np.float32),
    )
    working_hole = close_islands(coverage < 0.5)
    rgb[working_hole] = 0.0
    return rgb, working_hole


def _load_pipeline(root: Path) -> FluxFillPipeline:
    """Read the parts that paint: the transformer and the autoencoder."""
    from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel
    from diffusers.pipelines.flux.pipeline_flux_fill import FluxFillPipeline

    transformer = FluxTransformer2DModel.from_pretrained(
        (root / weights.FILL_TRANSFORMER).resolve(strict=True),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    return FluxFillPipeline.from_pretrained(
        (root / weights.FILL).resolve(strict=True),
        transformer=transformer,
        text_encoder=None,
        text_encoder_2=None,
        tokenizer=None,
        tokenizer_2=None,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
