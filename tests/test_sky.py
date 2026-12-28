from contextlib import contextmanager
from dataclasses import replace

import pytest
import torch

from mundus.errors import NoSurfaceError
from mundus.fast.sky import complete_distance
from mundus.types.geometry import Geometry


@pytest.fixture
def geometry() -> Geometry:
    return Geometry(
        rgb=torch.zeros(32, 64, 3),
        distance=torch.full((32, 64), 2.0),
        normal=torch.zeros(32, 64, 3),
        mask=torch.ones(32, 64, dtype=torch.bool),
        sky_mask=torch.zeros(32, 64, dtype=torch.bool),
    )


def test_preserves_metric_samples_without_sky(geometry: Geometry) -> None:
    distance = torch.linspace(0.01, 123, geometry.distance.numel()).reshape_as(geometry.distance)

    result = complete_distance(replace(geometry, distance=distance.double()))

    assert result.dtype == torch.float32
    assert result.device == distance.device
    assert torch.equal(result, distance)


def test_holes_use_local_geometry_without_mutating_input(geometry: Geometry) -> None:
    geometry.distance[:, :32] = 8
    geometry.distance[5, 6:10] = torch.tensor([torch.inf, torch.nan, 0, -1])
    geometry.mask[12:16, 40:48] = False
    geometry.distance[~geometry.mask] = 500
    original = geometry.distance.clone()

    result = complete_distance(geometry)

    torch.testing.assert_close(geometry.distance, original, equal_nan=True)
    torch.testing.assert_close(result[:, :32], torch.full((32, 32), 8.0))
    torch.testing.assert_close(result[:, 32:], torch.full((32, 32), 2.0))


def test_sky_attaches_to_rim_and_rises_smoothly(geometry: Geometry) -> None:
    geometry.sky_mask[:24] = True
    geometry.distance[geometry.sky_mask] = torch.inf
    geometry.distance[28, 12] = torch.nan

    result = complete_distance(geometry)

    assert 2 < result[23, 0] < 2.2
    assert result[0, 0] > 6
    slope = -result[:24].log().diff(dim=0)
    assert (slope > 0).all()
    assert (slope <= 0.05001).all()
    torch.testing.assert_close(result[24:], torch.full((8, 64), 2.0))
    assert geometry.distance[geometry.sky_mask].isinf().all()


def test_single_anchor_wraps_longitude_but_not_latitude(geometry: Geometry) -> None:
    geometry.sky_mask.fill_(True)
    geometry.sky_mask[0, 0] = False
    geometry.distance[geometry.sky_mask] = torch.nan

    result = complete_distance(geometry)

    assert result.isfinite().all()
    assert (result > 0).all()
    torch.testing.assert_close(result[:, 1], result[:, -1])
    assert result[0, -1] < 2.5
    assert result[-1, 0] > 8
    assert result.max() <= 2.04 * torch.exp(torch.tensor(32 * 0.05))


def test_hole_interpolates_in_log_space_across_seam(geometry: Geometry) -> None:
    geometry.distance[:, -1] = 8
    geometry.distance[:, 0] = torch.inf

    result = complete_distance(geometry)

    torch.testing.assert_close(result[:, 0], torch.full((32,), 4.0), atol=0.001, rtol=0)


def test_subcell_anchor_survives_downsampling_and_wraps_on_resize(geometry: Geometry) -> None:
    distance = torch.full((128, 1024), torch.inf)
    distance[64, 0] = 3.125
    valid = distance.isfinite()
    vectors = torch.zeros(128, 1024, 3)
    sparse = replace(geometry, distance=distance, mask=valid, sky_mask=~valid, normal=vectors, rgb=vectors)

    result = complete_distance(sparse)

    assert result.shape == distance.shape
    assert result[64, 0] == 3.125
    torch.testing.assert_close(result[:, -1], result[:, 2])
    assert result[64, 1] < result[64, -1] < result[64, -2] < 4
    assert 21 < result.max() <= 21.876


@pytest.mark.parametrize("pole", [0, -1])
def test_sky_meets_across_meridians_at_pole(geometry: Geometry, pole: int) -> None:
    geometry.sky_mask.fill_(True)
    row = 5 if pole == 0 else -6
    geometry.sky_mask[row, 0] = False
    geometry.sky_mask[row, 32] = False
    geometry.distance[row, 32] = 600

    result = complete_distance(geometry)

    assert result[row, 32] == 600
    assert result[pole].max() / result[pole].min() <= 1.052
    assert result[pole].max() < 3
    assert result[row, 31] < 4


def test_mixed_cells_do_not_leak_far_geometry_into_sky(geometry: Geometry) -> None:
    distance = torch.full((8, 1024), torch.inf)
    distance[:, 500] = 2
    distance[:, 504:507] = 600
    valid = distance.isfinite()
    sky = ~valid
    sky[3, 507] = False
    vectors = torch.zeros(8, 1024, 3)
    panel = replace(geometry, distance=distance, mask=valid, sky_mask=sky, normal=vectors, rgb=vectors)

    result = complete_distance(panel)

    assert torch.equal(result[valid], distance[valid])
    assert result[:, 507].max() < 3
    assert result[:, 507:516].log().diff(dim=1).abs().max() < 0.026


@pytest.mark.parametrize("sky", [True, False])
def test_requires_a_metric_anchor(geometry: Geometry, sky: bool) -> None:
    geometry.sky_mask.fill_(sky)
    if not sky:
        geometry.distance.zero_()

    @contextmanager
    def scope():
        yield

    with pytest.raises(NoSurfaceError), scope():
        complete_distance(geometry)
