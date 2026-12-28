"""Whose turn it is on the card: iris-360 paints the panorama, then a world model builds from it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mundus.memory import available, current_card
from mundus.painter import AUTO
from mundus.progress import LOG

if TYPE_CHECKING:
    from mundus.model.base import WorldModel
    from mundus.painter import Painter


@dataclass(slots=True)
class Turns:
    """The models of one pipeline, or of the pipelines that share parts, and the card they take turns on.

    A model leaves the card only when the next step does not fit beside it: on a large card nothing moves.

    Attributes:
        painter: iris-360.
        models: The world models, by variant.
    """

    painter: Painter
    models: dict[str, WorldModel] = field(default_factory=dict)

    def paint(self, iris: str, device: torch.device) -> None:
        """Make room for iris-360, and bring it to the card.

        Args:
            iris: The variant of iris-360.
            device: The card.
        """
        if device.type == "cuda":
            with torch.cuda.device(device):
                if self.painter.need(iris) + self._held() > available():
                    for name, model in self.models.items():
                        if model.held:
                            LOG.info("variant %s leaves the card to iris-360", name)
                            model.leave()
        self.painter.enter(iris)

    def build(self, variant: str) -> WorldModel:
        """Make room for a world model.

        Args:
            variant: The variant.

        Returns:
            The model.
        """
        model = self.models[variant]
        if model.device.type == "cuda":
            with torch.cuda.device(model.device):
                others = [other for name, other in self.models.items() if name != variant and other.held > model.held]
                if model.PEAK + self.painter.held + sum(other.held for other in others) > available():
                    if self.painter.held:
                        LOG.info("iris-360 leaves the card to variant %s", variant)
                        self.painter.leave(model.HOST)
                    for other in others:
                        other.leave()
        return model

    def to(self, home: torch.device) -> None:
        """Move everything that takes turns here.

        With the automatic placement the models are on the card already, as far as they fit: nothing moves.

        Args:
            home: A CUDA card, or the processor.
        """
        if self.painter.device == AUTO and current_card(home):
            return
        self.painter.to(home)
        for model in self.models.values():
            if model.device != home:
                model.to(home)

    def _held(self) -> int:
        """Bytes of the card the world models take; the depth model they share is counted once."""
        return max((model.held for model in self.models.values()), default=0)
