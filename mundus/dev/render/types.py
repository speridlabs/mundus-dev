"""What the renderer returns."""

from dataclasses import dataclass
from typing import override

import numpy as np
import torch

from mundus.dev.render.constants import HYBRID_TOLERANCE
from mundus.errors import ReconstructionError


@dataclass(slots=True)
class InvalidRenderError(ReconstructionError):
    """The renderer was given data that does not fit together."""

    reason: str

    @override
    def __str__(self) -> str:
        return self.reason


class SplatIndexError(ReconstructionError):
    """There are more splats than the renderer can index."""

    @override
    def __str__(self) -> str:
        return "Gaussian count exceeds the SH kernel's uint32 index range"


@dataclass(slots=True)
class RenderBundle:
    """A rendered camera: colour, opacity, depth, pose, calibration, and two finer estimates of depth."""

    rgb: np.ndarray
    alpha: np.ndarray
    depth: np.ndarray
    c2w: np.ndarray
    K: np.ndarray
    median_depth: np.ndarray | None = None
    plane_depth: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class RenderedPanorama:
    """A rendered panorama: colour multiplied by opacity, and opacity."""

    rgb: torch.Tensor
    alpha: torch.Tensor

    def cpu(self) -> "RenderedPanorama":
        """Return it in host memory."""
        return RenderedPanorama(self.rgb.cpu(), self.alpha.cpu())


def hybrid_depth(bundle: RenderBundle) -> np.ndarray:
    """Return the depth of the planes where it agrees with the median depth, and the median depth elsewhere."""
    median, plane = bundle.median_depth, bundle.plane_depth
    if median is None or plane is None:
        raise InvalidRenderError("Hybrid depth requires median and plane depths")
    differ = np.abs(median - plane) > HYBRID_TOLERANCE * np.maximum(plane, 1e-6)
    return np.where(differ, median, plane)
