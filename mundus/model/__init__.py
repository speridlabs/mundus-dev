"""The two ways from a panorama to a world, by variant name."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from mundus.model.dev import DevModel
from mundus.model.fast import FastModel

if TYPE_CHECKING:
    from mundus.model.base import WorldModel

MODELS: Final[dict[str, type[WorldModel]]] = {"dev": DevModel, "fast": FastModel}
"""The class of each variant."""

__all__ = ["MODELS", "DevModel", "FastModel"]
