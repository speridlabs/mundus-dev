"""The depth model as the walk uses it."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Protocol, Self

import torch
from torch import Tensor, nn

from mundus.dev.depth import constants


class MoGe3Resident:
    """The MoGe-3 depth model, already on the card, asked for depth or for normals."""

    def __init__(self, model: MoGe3Model) -> None:
        self.model = model

    @property
    def device(self) -> torch.device:
        """The device the model is on."""
        return next(self.model.parameters()).device

    @torch.no_grad()
    def depth(self, image: Tensor, fov_deg: float) -> Tensor:
        """Return the depth of a view with a known field of view."""
        output = self.model.infer(
            image,
            apply_mask=False,
            fov_x=torch.tensor(fov_deg, device=image.device, dtype=torch.float32),
            num_tokens=constants.MOGE_DEPTH_TOKENS,
            refine_steps=constants.MOGE_REFINE_STEPS,
        )
        return output["depth"].float()

    @torch.no_grad()
    def normals(self, image: Tensor) -> Tensor:
        """Return the surface normals of a view."""
        output = self.model.forward(
            image[None].to(self.device, torch.float32),
            num_tokens=constants.MOGE_NORMAL_TOKENS,
            refine_steps=0,
        )
        return output["normal"][0].float()


class MoGe3Model(Protocol):
    """What the walk needs of the depth model."""

    @property
    def num_tokens_range(self) -> Sequence[int]:
        """Fewest and most tokens the model reads an image with."""
        ...

    def parameters(self) -> Iterator[nn.Parameter]:
        """Return the model's weights."""
        ...

    def to(self, device: torch.device, /) -> Self:
        """Move the model."""
        ...

    def forward(self, image: Tensor, *, num_tokens: int, refine_steps: int) -> Mapping[str, Tensor]:
        """Run the model on a batch of images."""
        ...

    def infer(
        self,
        image: Tensor,
        num_tokens: int,
        *,
        apply_mask: bool,
        fov_x: Tensor,
        refine_steps: int,
    ) -> Mapping[str, Tensor]:
        """Run the model on an image and return its maps."""
        ...
