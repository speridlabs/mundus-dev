import pytest
import torch

from mundus.fast.cube import Cube, cube_rays, surface_indices
from mundus.fast.splats import _fillers
from mundus.fast.surfels import surfels


def test_trimming_keeps_face_interiors():
    indices = surface_indices(16, 1369, torch.device("cpu"))
    mask = torch.zeros(6 * 16**2, dtype=torch.bool)
    mask[indices] = True
    faces = mask.reshape(6, 16, 16)
    assert faces.sum() == 1369
    assert faces[:, 1:-1, 1:-1].all()
    counts = faces.sum((1, 2))
    assert counts.max() - counts.min() <= 1


def test_planar_disk_has_metric_spacing_and_inward_normal():
    rays = cube_rays(9, torch.device("cpu"))
    radius = 2 / rays.abs().amax(dim=-1)
    cube = Cube(rays, radius, torch.zeros_like(rays), torch.ones_like(radius, dtype=torch.bool))

    disks = surfels(cube)
    normals = _rotated_z(disks.quats)
    expected = -rays[:, 4, 4].repeat_interleave(81, dim=0)
    torch.testing.assert_close(normals, expected)
    torch.testing.assert_close(disks.scales[:, :2], torch.full((486, 2), 0.8 * 2 * 2.04082 / 9))
    torch.testing.assert_close(disks.scales[:, 2], radius.flatten() * 1e-4)


def test_depth_step_adds_bounded_radial_variance_without_face_wrap():
    rays = cube_rays(16, torch.device("cpu"))
    radius = torch.full((6, 16, 16), 2.0)
    radius[:, :, 8:] = 4
    sky = torch.zeros_like(radius, dtype=torch.bool)
    sky[0] = True

    disks = surfels(Cube(rays, radius, torch.zeros_like(rays), sky))
    opacity = disks.opacity.reshape_as(radius)
    assert (opacity[0] == 0.95).all()
    assert (opacity[1:, :, 7:9] == 0.5).all()
    assert (opacity[1:, :, [0, -1]] > 0.99).all()
    major = _rotated_z(disks.quats).reshape_as(rays)
    alignment = (major * rays).sum(-1).abs()
    assert (alignment[1:, :, 7:9] > 0.999).all()
    scale = disks.scales[:, 2].reshape_as(radius)
    torch.testing.assert_close(scale[1:, :, 7:9], radius[1:, :, 7:9] * (5 * 2.04082 / 16), rtol=0.001, atol=1e-6)


def test_isolated_sky_uses_same_depth_differentials_even_at_face_edges():
    rays = cube_rays(17, torch.device("cpu"))
    radius = torch.full((6, 17, 17), 9.0)
    radius[0, 8, 8] = radius[0, -1, -1] = 3
    sky = radius == 3
    expected = surfels(Cube(rays, torch.full_like(radius, 3), rays, torch.ones_like(sky)))

    disks = surfels(Cube(rays, radius, rays, sky))

    torch.testing.assert_close(disks.scales[sky.flatten()], expected.scales[sky.flatten()])
    torch.testing.assert_close(disks.quats[sky.flatten()], expected.quats[sky.flatten()])


def test_large_depth_edge_sets_stay_within_cusolver_limit(monkeypatch: pytest.MonkeyPatch):
    rays = cube_rays(105, torch.device("cpu"))
    radius = torch.ones(rays.shape[:-1])
    radius[..., ::2] = 2
    solve = torch.linalg.eigh

    def bounded_eigh(covariance: torch.Tensor):
        assert 0 < len(covariance) < 65_536
        return solve(covariance)

    monkeypatch.setattr(torch.linalg, "eigh", bounded_eigh)
    disks = surfels(Cube(rays, radius, rays, torch.zeros_like(radius, dtype=torch.bool)))
    assert len(disks.means) == 66_150
    assert (disks.opacity == 0.5).all()


def test_one_sided_sky_preserves_slope_despite_closer_non_sky_neighbor():
    rays = cube_rays(17, torch.device("cpu"))
    radius = torch.full((6, 17, 17), 3.01)
    radius[0, 8, 7:9] = torch.tensor([6.0, 3.0])
    sky = radius != 3.01
    horizontal = 3 * rays[0, 8, 8] - 6 * rays[0, 8, 7]
    vertical = 3 * (rays[0, 9, 8] - rays[0, 8, 8])
    normal = -torch.nn.functional.normalize(torch.linalg.cross(horizontal, vertical), dim=0)

    disks = surfels(Cube(rays, radius, rays, sky))

    center = 8 * 17 + 8
    torch.testing.assert_close(disks.scales[center, 0], 0.8 * horizontal.norm())
    torch.testing.assert_close(_rotated_z(disks.quats[center]), normal)


def test_sparse_sky_edge_helpers_cap_gap_and_keep_far_color():
    rays = cube_rays(16, torch.device("cpu"))
    radius = torch.full((6, 16, 16), 2.0)
    radius[0, 8, 8] = 100
    sky = radius > 2
    rgb = torch.zeros_like(rays)
    rgb[sky] = torch.tensor([0.3, 0.6, 0.9])
    cube = Cube(rays, radius, rgb, sky)

    helpers = _fillers(cube, surfels(cube).jump, 1536)

    torch.testing.assert_close(helpers.means.norm(dim=1), torch.full((2,), 2.3))
    torch.testing.assert_close(helpers.scales[:, 0], torch.full((2,), 0.24))
    torch.testing.assert_close(helpers.rgb, torch.tensor([[0.3, 0.6, 0.9]]).expand(2, 3))


def _rotated_z(quats: torch.Tensor) -> torch.Tensor:
    real, first, second, third = quats.unbind(-1)
    return torch.stack(
        [
            2 * (first * third + real * second),
            2 * (second * third - real * first),
            1 - 2 * (first.square() + second.square()),
        ],
        -1,
    )
