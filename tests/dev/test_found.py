import math

import numpy as np
import pytest
import torch

from mundus.dev.found.founder import found_scene
from mundus.dev.train import constants
from mundus.dev.train.corpus import make_view
from mundus.dev.train.layers import IterationViews
from mundus.dev.train.reservoir import PointReservoir
from mundus.errors import NoSurfaceError
from mundus.types.geometry import Geometry


@pytest.fixture
def sphere(monkeypatch: pytest.MonkeyPatch) -> Geometry:
    monkeypatch.setattr(constants, "RESERVOIR_CAPACITY", 2048)
    row, col = torch.meshgrid(torch.arange(32), torch.arange(64), indexing="ij")
    rgb = torch.stack((col / 64, row / 32, (col + row) % 2), dim=-1)
    sky = torch.zeros((32, 64), dtype=torch.bool)
    return Geometry(rgb, torch.full((32, 64), 3.75), torch.zeros_like(rgb), ~sky, sky)


def test_pinhole_views_use_scene_axes_and_camera_z(sphere: Geometry) -> None:
    with torch.inference_mode():
        corpus = found_scene(sphere)

    assert [view.name for view in corpus.views] == [f"{index:03d}.jpg" for index in range(12)]
    assert corpus.scene_scale() == 0
    view = corpus.views[0]
    focal = 32 / math.tan(math.radians(50))
    np.testing.assert_allclose(view.K, [[focal, 0, 32], [0, focal, 32], [0, 0, 1]], rtol=1e-6)
    np.testing.assert_allclose(view.c2w[:3, 2], [0.8506508, 0, 0.5257311], atol=1e-6)
    np.testing.assert_allclose(view.c2w[:3, 1], [0, 1, 0], atol=1e-6)
    assert view.depth[15, 23].item() == pytest.approx(1 / math.sqrt(1 + (16.5**2 + 8.5**2) / focal**2))
    assert view.pixels.dtype == torch.uint8
    torch.testing.assert_close(view.pixels[32, 32], torch.tensor([165, 123, 109], dtype=torch.uint8), atol=2, rtol=0)
    assert not corpus.reservoir.positions.is_inference()
    assert not view.depth.is_inference()


def test_retained_median_excludes_edges_and_thins_longitude_near_poles(sphere: Geometry) -> None:
    sphere.distance[:9] = 2
    sphere.distance[-9:] = 2
    sphere.distance[9:-9] = 8

    corpus = found_scene(sphere)

    assert corpus.founder.scale == pytest.approx(1 / 8)
    assert corpus.founder.radial[0, 0] == 0.25
    assert any((view.depth == 0).any() for view in corpus.views)
    points = corpus.reservoir
    positions = points.positions[: points.size]
    rows, cols = corpus.founder.pixels(torch.nn.functional.normalize(positions, dim=-1))
    assert cols[rows == 0].tolist() == [0, 20, 40, 60]
    assert not torch.isin(rows, torch.tensor([8, 9, 22, 23])).any()
    center = int(torch.nonzero((rows == 16) & (cols == 32)).item())
    torch.testing.assert_close(positions[center], torch.tensor([0.0490086, 0.0490677, 0.9975924]))
    torch.testing.assert_close(points.normals[center], -positions[center])
    assert points.incidence[center].item() == pytest.approx(1)
    assert points.colors[center].tolist() == [128, 128, 0]


def test_small_sky_and_holes_have_no_depth_targets_or_points(sphere: Geometry) -> None:
    sphere.distance.fill_(1.05)
    sphere.mask[10:15, 5:9] = False
    sphere.distance[~sphere.mask] = torch.inf
    sphere.sky_mask[10, 5] = True

    corpus = found_scene(sphere)

    assert corpus.founder.scale == 1
    assert not corpus.founder.has_sky
    assert sphere.distance[~sphere.mask].isinf().all()
    assert (corpus.founder.radial[~sphere.mask] == 0).all()
    assert all(view.depth.isfinite().all() for view in corpus.views)
    assert any((view.depth == 0).any() for view in corpus.views)
    assert corpus.reservoir.positions[: corpus.reservoir.size].isfinite().all()


def test_sky_continues_from_geometry_but_not_across_holes(sphere: Geometry) -> None:
    sphere.sky_mask[4:6, 8:12] = True
    sphere.mask[sphere.sky_mask] = False
    sphere.mask[18, 30] = False
    sphere.distance[~sphere.mask] = torch.inf

    corpus = found_scene(sphere)

    founder = corpus.founder
    assert founder.has_sky
    assert founder.radial.isfinite().all()
    assert founder.radial[18, 30] == 0
    assert (founder.radial[sphere.sky_mask] > 1).all()
    assert sphere.distance[~sphere.mask].isinf().all()
    assert all(view.depth.isfinite().all() for view in corpus.views)


def test_empty_selection_refuses_normalization(sphere: Geometry) -> None:
    sphere.distance[:, ::2] = 10
    with pytest.raises(NoSurfaceError):
        found_scene(sphere)


def test_accumulation_ranks_new_points_and_masks_only_generated_views(sphere: Geometry) -> None:
    corpus = found_scene(sphere)
    start = corpus.reservoir.size
    initial = corpus.training_sample()
    pose = np.eye(4)
    pose[0, 3] = 1
    pixels = np.full((1, 2, 3), 127, dtype=np.uint8)
    view = make_view("cube_01_front.png", pose, np.eye(3), pixels, np.array([[0.0, 1.0]]))
    positions = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]])
    colors = torch.tensor([[10, 20, 30], [40, 50, 60]], dtype=torch.uint8)

    corpus.add(IterationViews([], [view], [], positions, colors, torch.zeros_like(positions), torch.ones(2)))

    assert corpus.reservoir.observed[start : start + 2].tolist() == [True, False]
    sample = corpus.training_sample()
    assert sample is not initial
    torch.testing.assert_close(sample.positions[-1], positions[-1])
    torch.testing.assert_close(sample.colors[-1], colors[-1].float() / 255)
    assert corpus.scene_scale() == pytest.approx(12 / 13)
    batch, depth, unknown = corpus.batch(12, torch.device("cpu"))
    assert unknown is not None
    assert unknown.tolist() == [[[True, False]]]
    assert depth.tolist() == [[[0.0, 1.0]]]
    torch.testing.assert_close(batch.pixels, torch.full((1, 1, 2, 3), 127 / 255))
    assert corpus.batch(0, torch.device("cpu"))[2] is None


def test_reservoir_matches_sequential_replacement_across_adds() -> None:
    reservoir = PointReservoir(5, 42, "cpu")
    rows = torch.arange(60).float().view(20, 3)
    reference = rows[:5].clone()
    draws = torch.rand(15, dtype=torch.float64, generator=torch.Generator().manual_seed(42))
    for index, draw in enumerate(draws, 5):
        slot = int(draw * (index + 1))
        if slot < len(reference):
            reference[slot] = rows[index]

    for chunk in rows.split(9):
        reservoir.add(chunk, chunk.byte(), -chunk, chunk[:, 0] > 10, chunk[:, 0])

    assert reservoir.seen == 20
    torch.testing.assert_close(reservoir.positions, reference)
    torch.testing.assert_close(reservoir.colors, reference.byte())
    torch.testing.assert_close(reservoir.normals, -reference)
    torch.testing.assert_close(reservoir.observed, reference[:, 0] > 10)
    torch.testing.assert_close(reservoir.incidence, reference[:, 0])
