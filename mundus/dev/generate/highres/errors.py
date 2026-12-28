"""Errors of the refiner."""

from dataclasses import dataclass
from typing import override

from mundus.errors import ReconstructionError


@dataclass(slots=True)
class InvalidDifixInputError(ReconstructionError):
    """The refiner was given a picture or a size it cannot take."""

    reason: str

    @override
    def __str__(self) -> str:
        return self.reason


@dataclass(slots=True)
class DifixContractError(ReconstructionError):
    """The networks of the refiner are not the ones this code was written for."""

    reason: str

    @override
    def __str__(self) -> str:
        return self.reason
