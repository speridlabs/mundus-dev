"""The geometry stage: distances, normals and sky of a panorama, read by Orb with the MoGe-3 depth model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, override

import torch

from mundus.stage import Stage
from mundus.types.geometry import Geometry
from mundus.types.panorama import K4, Panorama
from mundus.weights import DEPTH

if TYPE_CHECKING:
    from pathlib import Path

    from moge.model.v3 import MoGeModel
    from orb import Orb
    from orb.stages.sky import Sky

WIDEST: Final = K4.width
"""The widest panorama the depth model works at, in pixels."""


class OrbGeometry(Stage[Panorama, Geometry]):
    """Orb, the panorama depth model. Both variants read the scene with it, each with its own settings (`set_up`).

    Args:
        root: The folder of the weights, as `mundus.weights.locate` returns it.
    """

    def __init__(self, root: Path) -> None:
        """Initialize; the class docstring describes the argument."""
        super().__init__()
        self.root = root
        self.max_size = WIDEST
        self.fusion_size = WIDEST
        self.model: Orb | None = None

    @property
    def orb(self) -> Orb:
        """The loaded model, read now when it was not yet."""
        if self.model is None:
            from orb import Orb  # noqa: PLC0415  loads OpenCV and the depth model's code

            model = Orb(weights=self.root / DEPTH).to(self.device).eval()
            if self.device.type == "cuda":
                model.load()
            else:
                model.depth.model = read_on_host(self.root / DEPTH)
            self.model = model
        return self.model

    def set_up(self, *, max_size: int, fusion_size: int, sky: type[Sky] | None = None) -> OrbGeometry:
        """Set how the next panorama is read.

        Args:
            max_size: The widest its views are cut from; a wider panorama is read at this width.
            fusion_size: The width its views are fused at.
            sky: The stage that finds the sky; None for Orb's own.

        Returns:
            The stage.
        """
        from orb.stages.sky import Sky  # noqa: PLC0415  loads OpenCV and the depth model's code

        self.max_size, self.fusion_size = max_size, fusion_size
        wanted = sky or Sky
        if type(self.orb.sky) is not wanted:
            self.orb.sky = wanted(self.orb.depth).eval()
        return self

    @override
    @torch.inference_mode()
    def forward(self, x: Panorama) -> Geometry:
        """Read the geometry of a panorama.

        Args:
            x: The panorama.

        Returns:
            Its maps, at the panorama's own size.
        """
        from orb import Panorama as OrbPanorama  # noqa: PLC0415  loads OpenCV and the depth model's code

        panorama = OrbPanorama(x.rgb.to(self.device))
        return Geometry.from_orb(self.orb(panorama, max_size=self.max_size, fusion_size=self.fusion_size))


def read_on_host(checkpoint: Path) -> MoGeModel:
    """Read the depth model into host memory, to move it to a card later; Orb reads it only onto a card.

    Args:
        checkpoint: The file of the depth model.

    Returns:
        The model, with the precision Orb gives it on a card: a bfloat16 encoder.
    """
    from moge.model.v3 import MoGeModel  # noqa: PLC0415  loads the depth model's code
    from orb.stages.depth.loader import CpuLinspace  # noqa: PLC0415

    class DepthModel(MoGeModel):
        """The depth model, whose inputs take the precision of its neck, as in Orb."""

        @property
        def dtype(self) -> torch.dtype:
            """The precision its inputs are converted to."""
            return next(self.neck.parameters()).dtype

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    with torch.device("meta"), CpuLinspace():
        model = DepthModel(**state["model_config"])
    model.load_state_dict(state["model"], strict=False, assign=True)
    model.eval()
    model.encoder.to(torch.bfloat16)
    model.enable_mixed_precision(torch.bfloat16)
    return model
