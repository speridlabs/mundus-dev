import math

import numpy as np
import pytest
import torch

from mundus.dev.render.cubemap import CubemapRenderer
from mundus.dev.render.discs import disc_depth, plane_depth, plane_features
from mundus.dev.render.erp import erp_directions, erp_pixels, stitch_cubemap_fields
from mundus.dev.render.faces import CUBE_FACES
from mundus.dev.render.frame import WalkFrame
from mundus.dev.render.median import median_depths
from mundus.dev.render.proxy import KeyframeProxy
from mundus.dev.render.types import RenderBundle, hybrid_depth

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Fornax rasterization requires CUDA")


def _layers(opacities: tuple[float, float]) -> torch.nn.ParameterDict:
    means = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]])
    count = len(means)
    return torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(means),
            "scales": torch.nn.Parameter(torch.full((count, 3), math.log(3.0))),
            "quats": torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * count)),
            "opacities": torch.nn.Parameter(torch.logit(torch.tensor(opacities))),
            "sh0": torch.nn.Parameter(torch.zeros(count, 1, 3)),
            "shN": torch.nn.Parameter(torch.zeros(count, 15, 3)),
        }
    )


def _front(splats: torch.nn.ParameterDict) -> RenderBundle:
    renderer = CubemapRenderer(splats=splats.cuda())
    return renderer.render_faces([CUBE_FACES[0]], "POS_Z", 0.0, 32)["front"]


def _centre(opacities: tuple[float, float]) -> tuple[float, float, float]:
    bundle = _front(_layers(opacities))
    assert bundle.median_depth is not None
    return float(bundle.median_depth[16, 16]), float(bundle.depth[16, 16]), float(bundle.alpha[16, 16])


@requires_cuda
def test_median_depth_is_the_front_layer_once_it_covers_half() -> None:
    median, expected, _ = _centre((0.9, 0.9))
    assert median == pytest.approx(2.0, abs=1e-4)
    assert expected > median


@requires_cuda
def test_median_depth_reaches_the_back_layer_through_a_thin_front() -> None:
    median, _, _ = _centre((0.3, 0.9))
    assert median == pytest.approx(4.0, abs=1e-4)


@requires_cuda
def test_median_depth_keeps_the_expected_depth_where_coverage_stays_under_half() -> None:
    median, expected, alpha = _centre((0.2, 0.2))
    assert alpha < 0.5
    assert median == expected


@requires_cuda
@torch.no_grad()
def test_pruning_medians_use_input_camera_order() -> None:
    splats = _layers((0.3, 0.9)).cuda()
    viewmats = torch.eye(4, device="cuda").repeat(2, 1, 1)
    viewmats[1, 2, 3] = -1.0
    matrix = torch.tensor([[16.0, 0.0, 16.0], [0.0, 16.0, 16.0], [0.0, 0.0, 1.0]], device="cuda")

    depths = median_depths(
        splats["means"],
        splats["quats"],
        splats["scales"].exp(),
        splats["opacities"].sigmoid(),
        viewmats,
        matrix.repeat(2, 1, 1),
        32,
        32,
    )

    torch.testing.assert_close(depths[:, 16, 16], torch.tensor([4.0, 3.0], device="cuda"))


def _disc(*tilts_deg: float, opacity: float = 0.99) -> torch.nn.ParameterDict:
    halves = [math.radians(tilt) / 2 for tilt in tilts_deg]
    count = len(halves)
    return torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(torch.tensor([[0.0, 0.0, 2.0]] * count)),
            "scales": torch.nn.Parameter(torch.log(torch.tensor([[3.0, 3.0, 0.03]] * count))),
            "quats": torch.nn.Parameter(torch.tensor([[math.cos(half), math.sin(half), 0.0, 0.0] for half in halves])),
            "opacities": torch.nn.Parameter(torch.logit(torch.tensor([opacity] * count))),
            "sh0": torch.nn.Parameter(torch.zeros(count, 1, 3)),
            "shN": torch.nn.Parameter(torch.zeros(count, 15, 3)),
        }
    )


def _plane(tilt_deg: float, row: int) -> float:
    normal = torch.tensor([0.0, -math.sin(math.radians(tilt_deg)), math.cos(math.radians(tilt_deg))])
    ray = torch.tensor([0.5 / 16.0, (row + 0.5 - 16.0) / 16.0, 1.0])
    return float(2.0 * normal[2] / (normal @ ray))


@requires_cuda
def test_a_tilted_disc_renders_where_each_ray_meets_its_plane() -> None:
    tilt = 60.0
    bundle = _front(_disc(tilt))
    assert bundle.median_depth is not None
    assert bundle.plane_depth is not None
    for row in (12, 20):
        plane = _plane(tilt, row)
        assert bundle.alpha[row, 16] >= 0.5
        assert bundle.depth[row, 16] == pytest.approx(plane, rel=1e-3)
        assert bundle.median_depth[row, 16] == pytest.approx(plane, rel=1e-3)
        assert bundle.plane_depth[row, 16] == pytest.approx(plane, rel=1e-3)
        assert abs(plane - 2.0) > 0.3


@requires_cuda
def test_overlapping_discs_blend_their_planes_for_the_views_unless_the_blend_leaves_the_median_plane() -> None:
    bundle = _front(_disc(55.0, 65.0, opacity=0.6))
    assert bundle.median_depth is not None
    assert bundle.plane_depth is not None
    near, far = sorted((_plane(55.0, 18), _plane(65.0, 18)))
    assert near + 0.05 < bundle.plane_depth[18, 16] < far - 0.05
    assert bundle.median_depth[18, 16] == pytest.approx(near, rel=1e-3)
    assert bundle.depth[18, 16] == pytest.approx(near, rel=1e-3)
    assert bundle.plane_depth[20, 16] == pytest.approx(bundle.median_depth[20, 16])


def _shell(count: int = 40000, radius: float = 3.0) -> torch.nn.ParameterDict:
    index = torch.arange(count, dtype=torch.float32) + 0.5
    polar = torch.acos(1 - 2 * index / count)
    azimuth = math.pi * (1 + 5**0.5) * index
    directions = torch.stack(
        [
            torch.sin(polar) * torch.cos(azimuth),
            torch.cos(polar),
            torch.sin(polar) * torch.sin(azimuth),
        ],
        -1,
    )
    colour = 0.5 + 0.35 * directions
    return torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(directions * radius),
            "scales": torch.nn.Parameter(torch.full((count, 3), math.log(0.06))),
            "quats": torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(count, 1)),
            "opacities": torch.nn.Parameter(torch.logit(torch.full((count,), 0.99))),
            "sh0": torch.nn.Parameter(((colour - 0.5) / 0.28209479177387814)[:, None]),
            "shN": torch.nn.Parameter(torch.zeros(count, 15, 3)),
        }
    )


@requires_cuda
def test_the_panorama_covers_every_direction_and_agrees_with_the_faces_at_their_centres() -> None:
    renderer = CubemapRenderer(splats=_shell().cuda())
    panorama = renderer.render_panorama("POS_Z", 0.0, 256, 256)
    faces = renderer.render_faces(list(CUBE_FACES), "POS_Z", 0.0, 256)
    stitched = stitch_render([faces[face.name] for face in CUBE_FACES], 256)
    assert float(panorama.alpha.min()) > 0.9
    centre = (slice(None), slice(120, 136), slice(248, 264))
    assert float((panorama.rgb[centre] - stitched[centre]).abs().max()) < 0.02


def stitch_render(bundles: list[RenderBundle], height: int) -> torch.Tensor:
    images = np.stack([np.clip(bundle.rgb, 0, 1).astype(np.float32) for bundle in bundles])
    rgb = torch.from_numpy(images).permute(0, 3, 1, 2).cuda()
    c2w = torch.from_numpy(np.stack([bundle.c2w for bundle in bundles])).cuda()
    intrinsics = torch.from_numpy(np.stack([bundle.K for bundle in bundles])).cuda()
    (erp,), covered = stitch_cubemap_fields((rgb,), ("bilinear",), c2w, intrinsics, height)
    return erp * covered


def _equator_steps(rgb: torch.Tensor) -> torch.Tensor:
    equator = rgb[:, 120:136].mean(1)
    return (equator - equator.roll(1, -1)).abs().amax(0)


@requires_cuda
def test_the_panorama_has_no_step_where_the_cube_faces_meet() -> None:
    splats = _shell(3000, 0.6)
    splats["scales"] = torch.nn.Parameter(torch.full((3000, 3), math.log(0.12)))
    renderer = CubemapRenderer(splats=splats.cuda())
    faces = renderer.render_faces(list(CUBE_FACES), "POS_Z", 0.0, 256)
    stitched = _equator_steps(stitch_render([faces[face.name] for face in CUBE_FACES], 256))
    panorama = _equator_steps(renderer.render_panorama("POS_Z", 0.0, 256, 256).rgb)
    assert float(stitched.max()) > 20 * float(stitched.median())
    assert float(panorama.max()) < 4 * float(panorama.median())


def test_erp_pixel_centres_round_trip_in_row_major_order() -> None:
    rays = erp_directions(32, 64, "cpu")

    rows, cols = erp_pixels(rays, 32, 64)

    assert torch.equal((rows * 64 + cols).flatten(), torch.arange(32 * 64))


def test_proxy_keeps_the_rear_seam_but_drops_triangles_touching_a_depth_jump() -> None:
    radial = torch.full((64, 128), 2.0)
    radial[30:34, 60:68] = 4.0
    proxy = KeyframeProxy(torch.device("cpu"))
    proxy.add_panorama("room", radial)
    matrix = np.array([[16.0, 0.0, 16.0], [0.0, 16.0, 16.0], [0.0, 0.0, 1.0]])

    back = proxy.depth(np.diag([-1.0, 1.0, -1.0, 1.0]), matrix, 32, 32)
    front = proxy.depth(np.eye(4), matrix, 32, 32)

    assert np.isfinite(back[14:18, 14:18]).all()
    assert np.isinf(front[14:18, 12:20]).any()


@torch.no_grad()
def test_median_ids_select_each_tilted_disc_and_skip_missing_hits() -> None:
    splats = _disc(55.0, 65.0)
    ids = torch.full((1, 32, 32), -1, dtype=torch.int32)
    ids[0, 12, 16], ids[0, 20, 16] = 1, 0
    camera = torch.eye(4)[None]
    intrinsics = torch.tensor([[[16.0, 0.0, 16.0], [0.0, 16.0, 16.0], [0.0, 0.0, 1.0]]])

    depth, hit = disc_depth(splats, ids, camera, intrinsics)

    assert torch.equal(hit, ids >= 0)
    assert float(depth[0, 12, 16]) == pytest.approx(_plane(65, 12), rel=1e-5)
    assert float(depth[0, 20, 16]) == pytest.approx(_plane(55, 20), rel=1e-5)


@torch.no_grad()
def test_blended_disc_depth_is_invariant_to_partial_coverage() -> None:
    features = plane_features(_disc(60), torch.eye(4)[None])
    intrinsics = torch.tensor([[[16.0, 0.0, 16.0], [0.0, 16.0, 16.0], [0.0, 0.0, 1.0]]])

    depth, coverage = plane_depth(0.75 * features[:, None].expand(1, 32, 32, 5), intrinsics)

    assert float(depth[0, 20, 16]) == pytest.approx(_plane(60, 20), rel=1e-5)
    assert float(coverage[0, 20, 16]) == 0.75


def test_hybrid_keeps_the_plane_only_within_five_percent_of_its_depth() -> None:
    median = np.array([[10.5, 10.51, 9.49]])
    planes = np.full_like(median, 10.0)
    bundle = RenderBundle(np.zeros((1, 3, 3)), np.ones_like(median), planes, np.eye(4), np.eye(3), median, planes)

    np.testing.assert_array_equal(hybrid_depth(bundle), [[10.0, 10.51, 9.49]])


def test_face_batches_keep_the_walk_frame_anchor_and_cubemap_order(monkeypatch: pytest.MonkeyPatch) -> None:
    renderer = CubemapRenderer(_disc(0), WalkFrame(90.0))
    batches: list[int] = []

    def bundles(cameras, intrinsics, width, height):
        batches.append(len(cameras))
        rgb = np.zeros((height, width, 3))
        field = np.ones((height, width))
        return [
            RenderBundle(rgb, field, field, pose.numpy(), matrix.numpy())
            for pose, matrix in zip(cameras, intrinsics, strict=True)
        ]

    monkeypatch.setattr(renderer, "render_bundles", bundles)
    result = renderer.render_faces(
        list(CUBE_FACES),
        "POS_Z",
        0.5,
        16,
        anchor=[1.0, 0.0, 2.0],
        max_batch=4,
    )

    assert batches == [4, 2]
    assert list(result) == ["front", "right", "back", "left", "up", "down"]
    np.testing.assert_allclose(result["front"].c2w[:3, 3], [1.5, 0.0, 2.0])
    np.testing.assert_allclose(result["right"].c2w[:3, 2], [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(result["up"].c2w[:3, 2], [0.0, -1.0, 0.0], atol=1e-6)
    np.testing.assert_array_equal(result["down"].K, [[8, 0, 8], [0, 8, 8], [0, 0, 1]])
