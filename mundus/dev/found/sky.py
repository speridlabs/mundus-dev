"""The sky of the first panorama, found the way the walk finds it later."""

from dataclasses import replace

from orb import Panorama as OrbPanorama
from orb.stages.sky import SKY_THRESHOLD, Sky
from orb.types.views import SkyMask

from mundus.dev.depth.sky.moge import MogeSkyModel
from mundus.types.geometry import Geometry


class FounderSky(Sky):
    """Orb's sky stage with the sky model of the walk."""

    def forward(self, x: OrbPanorama, threshold: float = SKY_THRESHOLD) -> SkyMask:
        """Find the sky of a panorama."""
        self.depth.load()
        assert self.depth.model is not None
        prediction = MogeSkyModel(self.depth.model).predict(x.chw, threshold)
        return SkyMask(prediction.validity, threshold, prediction.mask)


def training_geometry(geometry: Geometry) -> Geometry:
    # Training treats unsupported rays as sky while preserving the original metric maps.
    """Return the geometry with rays without any support counted as sky, for training only."""
    return replace(geometry, sky_mask=geometry.sky_mask | ~geometry.mask)
