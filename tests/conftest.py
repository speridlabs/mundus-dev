from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from mundus.types.geometry import Geometry
from mundus.types.panorama import Panorama

if TYPE_CHECKING:
    from pathlib import Path


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("gpu") and not torch.cuda.is_available():
        pytest.skip("needs a CUDA card")


@pytest.fixture
def panorama() -> Panorama:
    return Panorama(torch.rand(64, 128, 3))


@pytest.fixture(scope="module")
def source_2k() -> Panorama:
    return Panorama(torch.rand(1, 2048, 3).expand(1024, -1, -1))


@pytest.fixture
def geometry() -> Geometry:
    from orb.types.erp import erp_directions

    height, width = 32, 64
    distance = torch.full((height, width), 2.0)
    sky = torch.zeros((height, width), dtype=torch.bool)
    sky[:4] = True
    distance[sky] = torch.inf
    normal = -erp_directions(width, height, "cpu")
    normal[sky] = 0
    return Geometry(rgb=torch.rand(height, width, 3), distance=distance, normal=normal, mask=~sky, sky_mask=sky)


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """A local copy of the model repository, with files that only exist."""
    from mundus.weights import FILES

    root = tmp_path / "mundus-dev"
    for name in FILES["dev"]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"weights")
    return root
