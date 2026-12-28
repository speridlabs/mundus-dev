"""The image models of the walk, each in its seat: all on the card when they fit, one at a time when they do not."""

from __future__ import annotations

import gc
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from mundus import memory
from mundus.geometry import OrbGeometry
from mundus.seat import Seat
from mundus.types.geometry import Geometry
from mundus.types.panorama import Panorama

from .profile import MINIMUM_BYTES, RESIDENT_BYTES, WHOLE_BYTES, native_peak

if TYPE_CHECKING:
    from ..depth.moge import MoGe3Model
    from ..depth.sky.moge import MogeSkyModel
    from ..depth.stage import DepthStage
    from ..generate.difix import DifixRefiner
    from ..generate.flux import FluxFillInpainter
    from ..generate.prompt import PromptEncoder
    from ..generate.vendor.flux_fill_cfg import PromptEmbeds


class DevRuntime:
    """The models a walk uses, where their weights are, and the prompt they work from.

    With `RESIDENT_BYTES` of free memory every model stays on the card. With less they take turns, and the text encoders
    have theirs first, while nothing else is there: they read the prompt and are dropped. They are used once a request
    and the model that fills once a move, so the host memory is better kept for the latter.

    Args:
        root: The folder of the weights.
        device: The card.
        geometry: The seat of the depth model, which variant ``fast`` may share.
    """

    def __init__(self, root: Path, device: torch.device, geometry: Seat[OrbGeometry]) -> None:
        """Initialize; no weights are read yet."""
        self.device = device
        self._root = root
        self._orb = geometry
        self._flux: Seat[FluxFillInpainter] = Seat(lambda model: model.pipe, immutable=("transformer", "vae"))
        self._guided: Seat[DifixRefiner] = Seat(lambda model: model.pipe)
        self._noref: Seat[DifixRefiner] = Seat(lambda model: model.pipe)
        self._native: Seat[DifixRefiner] = Seat(lambda model: model.pipe)
        self._text: Seat[PromptEncoder] = Seat(lambda model: model.pipe, immutable=("text_encoder", "text_encoder_2"))
        self._seats = (self._orb, self._flux, self._guided, self._noref, self._native, self._text)
        self._prompt: PromptEmbeds | None = None
        self._working: int | None = None
        self._width: int | None = None
        self._depth: DepthStage | None = None
        self.resident = False
        self._tight = False

    @property
    def held(self) -> int:
        """Bytes of the card the weights take now."""
        return sum(seat.gpu_bytes for seat in self._seats)

    @property
    def prompt(self) -> PromptEmbeds:
        """The encoded prompt of the request, as `prepare` left it."""
        assert self._prompt is not None
        return self._prompt

    def load(self) -> None:
        """Bring the weights to the card, as many as it holds at once."""
        with torch.cuda.device(self.device):
            self.resident = self._capacity() >= RESIDENT_BYTES
            self._warm()
            if self.resident:
                self._use(self._text, self._read_text)

    def read(self) -> None:
        """Read every model into host memory, to bring them to a card later."""
        self._orb.read(lambda: self._read_geometry(torch.device("cpu")))
        self._flux.read(self._read_flux)
        self._guided.read(self._read_guided)
        self._noref.read(self._read_noref)
        self._native.read(self._read_native)
        self._text.read(self._read_text)

    def place(self, device: torch.device) -> None:
        """Move the models that were read to a device, as many as fit there."""
        self._clear_depth()
        self.device = device
        for seat in self._seats:
            seat.place(device)

    def prepare(self, width: int, prompt: str) -> None:
        """Get ready for a request.

        Args:
            width: The width of its panorama, worked at its own size.
            prompt: What the place is. It is encoded here, unless it is the prompt of the request before.
        """
        from ..mask.fill import working_width

        with torch.cuda.device(self.device):
            self.resident = self._capacity() >= RESIDENT_BYTES
            if self._tight and self._flux.model is not None and not self._flux.model.visiting:
                self._flux.discard()
            if self._tight and self._native.model is not None and not self._native.model.banded:
                self._native.discard()
            working = working_width(width)
            if self._working is not None and self._working != working:
                self._guided.discard()
                self._noref.discard()
            self._working = working
            if self._width is not None and self._width != width:
                self._native.discard()
            self._width = width
            self._read_prompt(prompt)
            self._warm()

    def leave_card(self) -> None:
        """Move every weight off the card."""
        self._park_except(None)
        self.resident = False
        torch.cuda.empty_cache()

    def unload(self) -> None:
        """Drop every weight from the card and from host memory."""
        if all(seat.model is None for seat in self._seats):
            return
        self._clear_depth()
        for seat in self._seats:
            seat.discard()
        self._working = self._width = self._prompt = None
        self.resident = False
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def clear_request(self) -> None:
        """Drop the depth maps a request leaves behind. Its encoded prompt stays, for a next one with the same words."""
        self._clear_depth()
        self.before_fit()

    def geometry(self, panorama: Panorama) -> Geometry:
        """Read the geometry of the first panorama."""
        with torch.cuda.device(self.device):
            return self._geometry()(panorama)

    def depth(self) -> DepthStage:
        """Return the stage that reads the depth of a completed panorama."""
        from ..depth.stage import DepthStage

        if self._depth is None:
            self._depth = DepthStage(self._moge())
        return self._depth

    def sky(self) -> MogeSkyModel:
        """Return the stage that finds the sky of a completed panorama."""
        from ..depth.sky.moge import MogeSkyModel

        return MogeSkyModel(self._moge())

    def flux(self) -> FluxFillInpainter:
        """Return the model that fills holes, on the card."""
        return self._use(self._flux, self._read_flux)

    def guided(self) -> DifixRefiner:
        """Return the refiner that takes the first panorama as its reference, on the card."""
        return self._use(self._guided, self._read_guided)

    def noref(self) -> DifixRefiner:
        """Return the refiner without a reference, on the card."""
        return self._use(self._noref, self._read_noref)

    def native(self) -> DifixRefiner:
        """Return the refiner that works at the panorama's own width, on the card."""
        return self._use(self._native, self._read_native)

    def before_fit(self) -> None:
        """Make room for a fit: the image models leave the card unless all of them fit beside it."""
        if self.resident:
            self._clear_depth()
        elif any(seat.active for seat in self._seats):
            self._park_except(None)

    def native_exclusive(self, width: int) -> bool:
        """Say whether the refiner needs the card to itself at this width."""
        with torch.cuda.device(self.device):
            return not self.resident or memory.room() < native_peak(width)

    def park_for_native(self) -> None:
        """Move every model but the refiner that works at the panorama's own width off the card."""
        self._park_except(self._native)

    def _read_flux(self) -> FluxFillInpainter:
        from ..generate.flux import FluxFillInpainter

        return FluxFillInpainter(self._root, visiting=self._tight)

    def _read_text(self) -> PromptEncoder:
        from ..generate.prompt import PromptEncoder

        return PromptEncoder(self._root)

    def _read_guided(self) -> DifixRefiner:
        from ..generate.difix import DifixRefiner

        return DifixRefiner(self._root, timestep=199, reference=True)

    def _read_noref(self) -> DifixRefiner:
        from ..generate.difix import DifixRefiner

        return DifixRefiner(self._root, timestep=199, reference=False)

    def _read_native(self) -> DifixRefiner:
        from ..generate.difix import DifixRefiner

        return DifixRefiner(self._root, timestep=99, reference=False, banded=self._tight)

    def _read_geometry(self, device: torch.device) -> OrbGeometry:
        stage = OrbGeometry(self._root).to(device)
        assert stage.orb is not None
        return stage

    def _capacity(self) -> int:
        capacity = memory.room() + self.held
        memory.check_room(capacity, "dev", MINIMUM_BYTES)
        self._tight = capacity < WHOLE_BYTES
        if self._tight:
            memory.avoid_fragments()
        return capacity

    def _read_prompt(self, prompt: str) -> None:
        if self._prompt is not None and self._prompt.prompt == prompt:
            return
        self._prompt = self._use(self._text, self._read_text)(prompt)
        if not self.resident:
            self._text.discard(evict=True)
            torch.cuda.empty_cache()

    def _warm(self) -> None:
        self._geometry()
        if self.resident:
            self.flux()
            self.guided()
            self.noref()

    def _park_except[Model](self, target: Seat[Model] | None) -> None:
        with torch.cuda.device(self.device):
            if target is not self._orb:
                self._clear_depth()
            for seat in self._seats:
                if seat is not target:
                    seat.park()

    def _clear_depth(self) -> None:
        if self._depth is not None:
            self._depth.last_normals = None
        self._depth = None

    def _geometry(self) -> OrbGeometry:
        from ..found.sky import FounderSky

        stage = self._use(self._orb, lambda: self._read_geometry(self.device))
        return stage.set_up(max_size=4096, fusion_size=2048, sky=FounderSky)

    def _moge(self) -> MoGe3Model:
        model = self._geometry().orb.depth.model
        assert model is not None
        return model

    def _use[Model](self, target: Seat[Model], create: Callable[[], Model]) -> Model:
        with torch.cuda.device(self.device):
            if not self.resident:
                self._park_except(target)
            return target.activate(self.device, create)
