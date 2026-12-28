import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from orb import OrbOutput

from mundus.dev.depth.types import DepthResult, RouteMasks
from mundus.dev.found.geometry import FounderGeometry
from mundus.dev.render.faces import CUBE_FACES
from mundus.dev.render.types import RenderBundle
from mundus.dev.train.emit import build_iteration_views
from mundus.dev.train.faces import smooth_by_route
from mundus.dev.train.layers import FaceLayers, FacePaths, InvalidEmissionError
from mundus.dev.train.rank import retire_replaced
from mundus.dev.train.reservoir import PointReservoir


def test_generated_points_follow_pixel_centers_and_world_pose(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    paths, depth = _inputs()

    iteration = build_iteration_views(paths, depth, iter_tag="iter02_forward")

    assert iteration.views[0].name == "cube_iter02_forward_front.png"
    torch.testing.assert_close(iteration.positions, torch.tensor([[3, 1.5, 3.5], [3, 1.5, 2.5]]))
    torch.testing.assert_close(iteration.colors, torch.tensor([[255, 128, 0]] * 2, dtype=torch.uint8))
    torch.testing.assert_close(iteration.normals, torch.tensor([[0.0, 1, 0], [-1.0, 0, 0]]))
    torch.testing.assert_close(iteration.incidence, torch.full((2,), 2 / math.sqrt(4.5)))
    front = iteration.layers[0]
    assert torch.equal(front.replaced, depth.routes.proposal[0] | depth.routes.sky[0])
    assert torch.equal(front.island, depth.routes.proposal[0])
    assert torch.equal(front.depth, iteration.views[0].depth)
    assert front.depth[3, 0] == 0


def test_emission_rejects_mismatched_composition_masks() -> None:
    paths, depth = _inputs()
    depth = replace(depth, generated_mask=depth.routes.proposal)
    with pytest.raises(InvalidEmissionError, match="exact composed masks"):
        build_iteration_views(paths, depth, iter_tag="test")


def test_observed_route_must_match_the_render() -> None:
    paths, depth = _inputs()
    depth.composed_z_depth[0, 0, 0] = 3
    with pytest.raises(InvalidEmissionError, match="observed depth differs"):
        build_iteration_views(paths, depth, iter_tag="test")


def test_sky_and_proposal_routes_cannot_overlap() -> None:
    paths, depth = _inputs()
    depth.routes.sky[0, 1, 1] = True
    with pytest.raises(InvalidEmissionError, match="pairwise disjoint"):
        build_iteration_views(paths, depth, iter_tag="test")


def test_depth_smoothing_does_not_cross_routes() -> None:
    depth = np.full((8, 8), 3.0, dtype=np.float32)
    depth[:, :4] = 1.0
    depth[:, 1] = 2.0
    generated = depth < 3.0

    result = smooth_by_route(depth, (generated, ~generated), 2.0)

    assert (result[:, 1] < 2).all()
    assert (result[:, 3] < 2).all()
    np.testing.assert_allclose(result[:, 4:], 3.0, rtol=1e-6)


@pytest.mark.parametrize(("island", "kept"), [(False, [0, 4, 5]), (True, [4, 5])])
def test_replacement_preserves_front_facing_observations_except_on_islands(island: bool, kept: list[int]) -> None:
    rgb = torch.zeros((8, 16, 3))
    sky = torch.zeros((8, 16), dtype=torch.bool)
    source = OrbOutput(rgb=rgb, mask=~sky, normal=rgb, distance=torch.full((8, 16), 2.0), sky_mask=sky)
    founder = FounderGeometry(source, 1.0, False)
    reservoir = PointReservoir(6, 42, "cpu")
    points = torch.tensor([[0.0, 0, depth] for depth in (2, 2, 2, 1.5, 2.2, -1)])
    reservoir.add(
        points,
        torch.arange(6).byte()[:, None].expand(-1, 3),
        torch.zeros_like(points),
        torch.tensor([True, False, True, False, False, False]),
        torch.tensor([1, 1, 0.1, 1, 1, 1]),
    )
    mask = torch.ones((4, 4), dtype=torch.bool)
    layer = FaceLayers(
        "front",
        np.eye(4),
        np.array([[2, 0, 2], [0, 2, 2], [0, 0, 1]]),
        torch.zeros((4, 4, 3), dtype=torch.uint8),
        torch.full((4, 4), 2.0),
        mask,
        mask & island,
    )

    retire_replaced(reservoir, [layer], founder, chunk=2)

    assert reservoir.colors[: reservoir.size, 0].tolist() == kept


def _inputs() -> tuple[dict[str, FacePaths], DepthResult]:
    depth = torch.full((6, 4, 4), 2.0)
    proposal = torch.zeros_like(depth, dtype=torch.bool)
    proposal[0, 1, 1] = True
    sky = torch.zeros_like(proposal)
    sky[0, 1, 2] = True
    generated = proposal | sky
    generated[0, 3, 0] = True
    normals = torch.zeros((*depth.shape, 3))
    normals[0, 1, 1, 1] = 1
    intrinsics = np.array([[2, 0, 2], [0, 2, 2], [0, 0, 1]], dtype=np.float64)
    pose = np.array([[0, 0, 1, 1], [0, 1, 0, 2], [-1, 0, 0, 3], [0, 0, 0, 1]], dtype=np.float64)
    image = torch.tensor([1.25, 0.5, -0.5], dtype=torch.bfloat16)[:, None, None].expand(3, 4, 4)
    paths = {
        face.name: FacePaths(
            RenderBundle(np.zeros((3, 4, 4)), np.ones((4, 4)), depth[index].numpy().copy(), pose, intrinsics),
            image,
            generated[index].numpy().copy(),
            proposal[index].numpy(),
        )
        for index, face in enumerate(CUBE_FACES)
    }
    return paths, DepthResult(
        composed_z_depth=depth,
        routes=RouteMasks(~generated, proposal, sky),
        generated_mask=generated,
        sky_mask=sky,
        generated_mask_erp=torch.zeros(1),
        radial_erp=torch.zeros(1),
        overlap_mad=torch.zeros(1),
        view_count=torch.ones(1),
        proposal_normal_world=normals,
    )
