"""Mundus Dev: a prompt, photographs or a 360-degree panorama in, a 3D world of Gaussian splats out.

The public API is importable from this module. Heavy dependencies (PyTorch, diffusers, transformers) load on first
use, so ``import mundus`` and ``python -m mundus.sample --help`` stay fast.

Example:
    >>> from mundus import MundusPipeline
    >>> pipeline = MundusPipeline.from_pretrained("speridlabs/mundus-dev", variant="dev")  # doctest: +SKIP
    >>> pipeline("a quiet alpine lake at dawn, a wooden pier", seed=7).save("lake/")  # doctest: +SKIP
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from mundus.names import DISPLAY_NAME, IDENTIFIER
from mundus.version import __version__

if TYPE_CHECKING:
    from mundus.errors import (
        CardError,
        InvalidPanoramaError,
        InvalidRequestError,
        MundusError,
        PanoramaTooSmallError,
        ReconstructionError,
        WeightsError,
    )
    from mundus.model import DevModel, FastModel
    from mundus.names import VARIANTS
    from mundus.pipeline import MundusPipeline
    from mundus.result import MundusResult
    from mundus.types import K2, K4, Geometry, Panorama, PanoramaLike, Resolution, Splats, World

_LAZY: dict[str, str] = {
    "MundusPipeline": "mundus.pipeline",
    "MundusResult": "mundus.result",
    "VARIANTS": "mundus.names",
    "DevModel": "mundus.model",
    "FastModel": "mundus.model",
    "Panorama": "mundus.types",
    "PanoramaLike": "mundus.types",
    "Resolution": "mundus.types",
    "K2": "mundus.types",
    "K4": "mundus.types",
    "Geometry": "mundus.types",
    "Splats": "mundus.types",
    "World": "mundus.types",
    "MundusError": "mundus.errors",
    "InvalidRequestError": "mundus.errors",
    "InvalidPanoramaError": "mundus.errors",
    "PanoramaTooSmallError": "mundus.errors",
    "WeightsError": "mundus.errors",
    "CardError": "mundus.errors",
    "ReconstructionError": "mundus.errors",
}


def __getattr__(name: str) -> object:
    """Import a public name on first use."""
    if name not in _LAZY:
        msg = f"module {IDENTIFIER!r} has no attribute {name!r}"
        raise AttributeError(msg)
    value: object = getattr(import_module(_LAZY[name]), name)
    globals()[name] = value
    return value


__all__ = [
    "DISPLAY_NAME",
    "K2",
    "K4",
    "VARIANTS",
    "CardError",
    "DevModel",
    "FastModel",
    "Geometry",
    "InvalidPanoramaError",
    "InvalidRequestError",
    "MundusError",
    "MundusPipeline",
    "MundusResult",
    "Panorama",
    "PanoramaLike",
    "PanoramaTooSmallError",
    "ReconstructionError",
    "Resolution",
    "Splats",
    "WeightsError",
    "World",
    "__version__",
]
