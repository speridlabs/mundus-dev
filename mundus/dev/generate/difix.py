"""Difix, the one-step refiner that removes the marks of rendered splats from a picture."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from mundus import weights

from .highres.errors import DifixContractError, InvalidDifixInputError


class DifixRefiner:
    """The refiner, for panoramas or perspective views, with or without a reference picture.

    Args:
        root: The folder of the weights.
        timestep: How much noise it assumes: more changes the picture more.
        reference: Whether it takes a clean picture of the same place beside each one.
        banded: Decode panoramas in bands at any width, for a card with little memory. From 4096 pixels it is always so;
            below, the picture differs from the one decoded whole by rounding alone, under a thousandth on average.
    """

    def __init__(self, root: Path, *, timestep: int, reference: bool, banded: bool = False) -> None:
        from .difix_models.pipeline import load_pipeline

        self.timestep = timestep
        self.reference = reference
        self.banded = banded
        self.pipe = load_pipeline(
            root / (weights.GUIDED_REFINER if reference else weights.REFINER), reference=reference
        )
        self._resolution: tuple[int, int] | None = None

    @contextmanager
    def perspective(self) -> Generator[DifixRefiner]:
        """Refine perspective views inside this block: the left and right edges are not joined."""
        with self.pipe.yaw.perspective():
            yield self

    def refine_view(self, image: Tensor, seed: int) -> Tensor:
        """Refine one view."""
        self._check_reference(None)
        height, width = image.shape[-2:]
        _check_size(width, height)
        return self._refine_one(image, None, width, height, seed)[0].float()

    def refine_batch(self, images: Tensor, refs: Tensor | None, width: int, height: int, seeds: list[int]) -> Tensor:
        """Refine panoramas of one size, one by one, each with its own seed."""
        count = images.shape[0]
        if not count:
            return torch.empty(0, device=images.device)
        self._check_reference(refs)
        if (refs is not None and refs.shape[0] != count) or len(seeds) != count:
            raise InvalidDifixInputError("DiFix images, references and seeds must have the same length")
        self._configure_resolution(width, height)
        images = _resize(images, width, height)
        if refs is not None:
            refs = _resize(refs, width, height)
        outputs = [
            self._refine_one(
                images[index : index + 1], None if refs is None else refs[index : index + 1], width, height, seed
            )
            for index, seed in enumerate(seeds)
        ]
        return torch.cat(outputs).float()

    def _configure_resolution(self, width: int, height: int) -> None:
        if self._resolution == (width, height):
            return
        if self._resolution is not None:
            raise DifixContractError(f"Cannot change DiFix resolution from {self._resolution} to {(width, height)}")
        _check_size(width, height)
        if width != 2 * height:
            raise InvalidDifixInputError(f"DiFix panoramas must be 2:1, got {width}x{height}")
        from .highres.difix_highres import install_for_size

        install_for_size(self, width, banded=self.banded)
        self._resolution = (width, height)

    def _check_reference(self, refs: Tensor | None) -> None:
        if (refs is not None) != self.reference:
            raise InvalidDifixInputError("DiFix requires a reference only for the guided model")

    def _refine_one(self, images: Tensor, refs: Tensor | None, width: int, height: int, seed: int) -> Tensor:
        if images.shape != (1, 3, height, width) or (refs is not None and refs.shape != images.shape):
            raise InvalidDifixInputError("DiFix requires one RGB image and a matching reference when guided")
        return self.pipe(images, refs, self.timestep, seed)


def _check_size(width: int, height: int) -> None:
    if height <= 0 or width <= 0 or height % 8 or width % 8:
        raise InvalidDifixInputError(f"DiFix dimensions must be positive multiples of 8, got {width}x{height}")


def _resize(images: Tensor, width: int, height: int) -> Tensor:
    if images.shape[-2:] == (height, width):
        return images
    return F.interpolate(images, size=(height, width), mode="bilinear", align_corners=False)
