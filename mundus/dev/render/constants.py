"""Settings of the renderer."""

MEDIAN_MIN_ALPHA = 0.5
HYBRID_TOLERANCE = 0.05
PANORAMA_VIEWS = (
    tuple((0.0, 45.0 * index) for index in range(8))
    + tuple((pitch, 90.0 * index) for pitch in (45.0, -45.0) for index in range(4))
    + ((90.0, 0.0), (-90.0, 0.0))
)
