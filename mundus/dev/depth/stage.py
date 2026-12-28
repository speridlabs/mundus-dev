"""The stage that predicts depth and normals on a set of views."""

from typing import Self

import torch
from torch import Tensor

from mundus.dev.align.anchor import anchor_views
from mundus.dev.depth.moge import MoGe3Model, MoGe3Resident


class DepthStage:
    """Predicts the depth of views and anchors it to what is known.

    The normals of the last run stay in `last_normals` until they are read.
    """

    def __init__(self, model: MoGe3Model) -> None:
        self.moge = MoGe3Resident(model)
        self.last_normals: Tensor | None = None

    @property
    def device(self) -> torch.device:
        """The device the depth model is on."""
        return self.moge.device

    def to(self, device: torch.device | str) -> Self:
        """Move the depth model."""
        self.moge.model.to(torch.device(device))
        return self

    def run(
        self,
        rgb: Tensor,
        depth: Tensor,
        mask: Tensor,
        fovs: list[float],
    ) -> Tensor:
        """Return the depth of each view, in the scale of the known depth."""
        raws, normals = [], []
        device = self.device
        for index in range(len(rgb)):
            image = rgb[index].to(device, torch.float32)
            raws.append(self.moge.depth(image, float(fovs[index])))
            normals.append(self.moge.normals(image))
        predictions = anchor_views(torch.stack(raws), depth, mask, device)
        self.last_normals = torch.stack(normals)
        return predictions
