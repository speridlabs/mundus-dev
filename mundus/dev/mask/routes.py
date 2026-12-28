"""Which filled pixels count as generated."""

import numpy as np

from mundus.dev.render.types import RenderBundle

OPAQUE_ALPHA = 0.95


def generated_routes(
    bundles: list[RenderBundle],
    masks: list[np.ndarray],
    islands: list[np.ndarray],
) -> list[np.ndarray]:
    """Return, for each face, the filled pixels that were not already opaque, and the closed islands."""
    routes = []
    for index, bundle in enumerate(bundles):
        depth = np.asarray(bundle.depth)
        opaque = (np.asarray(bundle.alpha) >= OPAQUE_ALPHA) & np.isfinite(depth) & (depth > 0)
        routes.append((masks[index] & ~opaque) | islands[index])
    return routes
