"""Completing what a camera move uncovers: fill the holes, refine the picture, find its sky."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from mundus.dev.generate.constants import DIFIX_SEED, SKY_COMPOSE_THRESHOLD
from mundus.dev.generate.erp import close_seam, compose_sky
from mundus.dev.generate.highres.erp_resampler import downsample_erp, upsample_erp_bicubic
from mundus.dev.mask.fill import working_width
from mundus.dev.mask.routes import generated_routes
from mundus.dev.render.frame import WalkFrame
from mundus.dev.render.types import RenderBundle, RenderedPanorama, hybrid_depth
from mundus.dev.train.corpus import TrainingCorpus
from mundus.types.panorama import Panorama

if TYPE_CHECKING:
    from mundus.dev.generate.difix import DifixRefiner
    from mundus.dev.runtime.models import DevRuntime


@dataclass(frozen=True, slots=True)
class Completion:
    """A completed panorama: its picture, the generated pixels of each cube face, the closed islands and the sky."""

    image: Tensor
    masks: list[np.ndarray]
    islands: list[np.ndarray]
    sky: Tensor


class Completer:
    """Completes the panorama seen from a new position, from the prompt the runtime read and the first panorama.

    Holes are painted on a canvas at most 2048 pixels wide. For a wider panorama the painted canvas is interpolated to
    the panorama's own width and refined there; only the painted parts are used, the known ones come from the splats.
    """

    def __init__(self, runtime: DevRuntime, panorama: Panorama, corpus: TrainingCorpus) -> None:
        self.runtime, self.panorama, self.corpus = runtime, panorama, corpus

    def __call__(self, bundles: list[RenderBundle], known: RenderedPanorama, frame: WalkFrame) -> Completion:
        """Complete the panorama rendered from a new position."""
        image, masks, islands, roll = self.runtime.flux().inpaint_panorama(
            bundles,
            known,
            self.panorama.height,
            self._refine_working,
            frame,
            self.runtime.prompt,
        )
        masks = generated_routes(bundles, masks, islands)
        for bundle in bundles:
            bundle.depth = hybrid_depth(bundle)
        if working_width(image.shape[-1]) != image.shape[-1]:
            image = self._refine_native(image)
        image = close_seam(image)
        if roll:
            image = torch.roll(image, roll, dims=-1)
        if self.corpus.founder.has_sky:
            sky = self.runtime.sky().predict(image).mask
        else:
            sky = torch.zeros(image.shape[-2:], dtype=torch.bool, device=image.device)
        return Completion(image, masks, islands, sky)

    @cached_property
    def _reference(self) -> Tensor:
        width = working_width(self.panorama.width)
        rgb = self.panorama.rgb.detach().cpu().numpy()
        working = downsample_erp(rgb, (width // 2, width), transfer="linear_srgb")
        return torch.from_numpy(np.ascontiguousarray(working)).permute(2, 0, 1)[None]

    def _refine_working(self, image: Tensor, roll_px: int) -> Tensor:
        reference = self._reference.to(device=image.device, dtype=torch.bfloat16)
        if roll_px:
            reference = torch.roll(reference, -roll_px, dims=-1)
        guided = _refine(self.runtime.guided(), image, reference)
        if not self.corpus.founder.has_sky:
            return guided
        clean = _refine(self.runtime.noref(), image)
        sky = self.runtime.sky().predict(clean, SKY_COMPOSE_THRESHOLD, permissive=True).mask
        return compose_sky(guided, clean, sky)

    def _refine_native(self, image: Tensor) -> Tensor:
        exclusive = self.runtime.native_exclusive(image.shape[-1])
        with parked(self.corpus, enabled=exclusive):
            if exclusive:
                self.runtime.park_for_native()
            return _refine(self.runtime.native(), image)


@contextmanager
def parked(corpus: TrainingCorpus, *, enabled: bool) -> Generator[None]:
    """Keep the training points in host memory while a block runs, when `enabled`."""
    if not enabled or not corpus.on_gpu:
        yield
        return
    corpus.park()
    try:
        yield
    finally:
        corpus.unpark(corpus.founder.radial.device)


def _refine(model: DifixRefiner, image: Tensor, reference: Tensor | None = None) -> Tensor:
    height, width = image.shape[-2:]
    aligned = height // 8 * 8
    refined = (
        model.refine_batch(
            images=image[None].to(torch.bfloat16),
            refs=reference,
            width=2 * aligned,
            height=aligned,
            seeds=[DIFIX_SEED],
        )[0]
        .float()
        .clamp(0, 1)
    )
    if aligned == height:
        return refined
    return upsample_erp_bicubic(refined, (height, width), transfer="linear_srgb")
