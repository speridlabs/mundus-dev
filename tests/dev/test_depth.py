import math
from weakref import ref

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from mundus.dev.depth import TrustedFaces, constants, estimate_depth, fusion
from mundus.dev.depth.fusion import estimate_radial_erp
from mundus.dev.depth.geometry import camera_rays_tensor, project_and_fuse, view_specs
from mundus.dev.depth.sky import edge
from mundus.dev.depth.sky.moge import MogeSkyModel
from mundus.dev.depth.stage import DepthStage
from mundus.dev.depth.types import DepthEstimationError, DepthInputError
from mundus.dev.render.faces import CUBE_FACES, euler_rotation
from mundus.dev.render.pinhole import pixel_rays
from mundus.dev.render.types import RenderBundle


def test_conditioned_views_route_observations_proposals_and_sky(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(edge, "SKY_SOLVE_HEIGHT", 24)
    model = _Sphere()
    stage = DepthStage(model)
    trusted = TrustedFaces.of(_bundles(), device="cpu")
    image = torch.full((3, 24, 48), 0.5)
    sky = torch.zeros((24, 48), dtype=torch.bool)
    sky[:10] = True
    generated = torch.zeros_like(trusted.valid)
    generated[[0, 4], 10:14, 10:14] = True

    result = estimate_depth(image, sky, generated, trusted, stage, device="cpu")

    assert model.fovs == [90.0] * 15 + [100.0] * 6
    assert model.normals == 21
    assert result.view_count.dtype == torch.uint8
    assert (result.view_count > 0).all()
    assert result.overlap_mad.max() < 1e-3
    torch.testing.assert_close(result.radial_erp, torch.full((24, 48), 4.0), atol=1e-3, rtol=0)
    routes = result.routes
    assert torch.equal(routes.observed, trusted.valid & ~generated)
    assert torch.equal(routes.proposal[0], generated[0])
    assert torch.equal(routes.sky[4], generated[4])
    assert torch.equal(routes.proposal ^ routes.sky, generated)
    observed = routes.observed
    assert torch.equal(result.composed_z_depth[observed], trusted.z_depth[observed])
    assert result.composed_z_depth[1, 2, 3].isnan()
    rays = pixel_rays(trusted.intrinsics[0], 24, 24)
    radial = result.composed_z_depth * rays.norm(dim=-1)
    torch.testing.assert_close(radial[generated], torch.full((32,), 4.0), rtol=1e-3, atol=0)
    normals = result.proposal_normal_world
    assert torch.count_nonzero(normals[~routes.proposal]) == 0
    assert ((normals[0] * rays).sum(-1)[generated[0]] < -0.98).all()


def test_fusion_uses_geometric_mean_and_even_median_across_bands(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cpu")
    views = view_specs()
    forward = torch.stack([camera_rays_tensor(16, fov, device)[..., 2] for _, _, fov in views])
    prediction = torch.cat([2 * forward, 8 * forward])
    monkeypatch.setattr(constants, "FUSION_BAND_BYTES", 42 * 32 * 4 * 5 * 3)
    radial, mad, count = project_and_fuse(prediction, views * 2, (16, 32), device)
    torch.testing.assert_close(radial, torch.full((16, 32), 4.0))
    torch.testing.assert_close(mad, torch.full((16, 32), math.log(2)))
    assert (count >= 2).all()
    assert (count % 2 == 0).all()


def test_fusion_releases_camera_space_buffers_before_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = DepthStage(_Sphere())
    run = stage.run
    buffers: list[ref[Tensor]] = []
    valid = torch.ones(16, 32, dtype=torch.bool)

    def track(rgb, depth, mask, fovs):
        prediction = run(rgb, depth, mask, fovs)
        assert stage.last_normals is not None
        buffers.extend(ref(value) for value in (rgb, depth, mask, stage.last_normals))
        return prediction

    def project(*args, **kwargs):
        assert stage.last_normals is None
        assert all(buffer() is None for buffer in buffers)
        return project_and_fuse(*args, **kwargs)

    monkeypatch.setattr(stage, "run", track)
    monkeypatch.setattr(fusion, "project_and_fuse", project)

    _, _, _, normals = estimate_radial_erp(
        torch.zeros(3, 16, 32),
        torch.full((16, 32), 4.0),
        valid,
        ~valid,
        stage,
        device="cpu",
    )

    torch.testing.assert_close(normals.norm(dim=-1), torch.ones(16, 32))


def test_view_without_support_rejects_unconditioned_prediction() -> None:
    valid = torch.zeros((16, 32), dtype=torch.bool)
    with pytest.raises(DepthEstimationError, match="view 0 has only 0 condition pixels"):
        estimate_radial_erp(
            torch.zeros(3, 16, 32),
            torch.ones(16, 32),
            valid,
            ~valid,
            DepthStage(_Sphere()),
            device="cpu",
        )


def test_trusted_faces_require_one_camera_center() -> None:
    trusted = TrustedFaces.of(_bundles(), device="cpu")
    trusted.c2w[2, 1, 3] = 0.1
    sky = torch.zeros(24, 48, dtype=torch.bool)
    with pytest.raises(DepthInputError, match="share one camera center"):
        estimate_depth(torch.zeros(3, 24, 48), sky, ~trusted.valid, trusted, DepthStage(_Sphere()), device="cpu")


@pytest.mark.parametrize("permissive", [False, True])
def test_generated_sky_combines_rotated_poles_at_1024_width(permissive: bool) -> None:
    model = _Sphere()
    prediction = MogeSkyModel(model).predict(torch.ones(3, 16, 32), permissive=permissive)
    assert model.sky_sizes == [(1, 3, 512, 1024)] * 2
    assert prediction.validity.shape == (16, 32)
    assert bool(prediction.mask[0].all()) == permissive
    assert not prediction.mask[8].any()
    assert prediction.mask[-1].all()
    torch.testing.assert_close(prediction.validity[-1], torch.full((32,), 0.05))


def test_sky_grows_from_geometry_and_preserves_known_sky_across_seam(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(edge, "SKY_SOLVE_HEIGHT", 32)
    radial = torch.full((32, 64), 2.0)
    geometry = torch.ones_like(radial, dtype=torch.bool)
    geometry[:8] = False
    existing = torch.zeros_like(geometry)
    existing[3, 0] = True
    solved = edge.edge_sky_depth(radial, geometry, 10 * radial, existing)
    torch.testing.assert_close(solved[geometry], radial[geometry])
    torch.testing.assert_close(solved[3, 0], torch.tensor(20.0))
    torch.testing.assert_close(solved[3, 1], solved[3, -1])
    assert solved[3, 1] > solved[3, 32] > solved[7, 32] > 2


def _bundles() -> list[RenderBundle]:
    intrinsics = torch.tensor([[9.6, 0, 12], [0, 9.6, 12], [0, 0, 1]])
    length = pixel_rays(intrinsics, 24, 24).norm(dim=-1)
    bundles = []
    for face in CUBE_FACES:
        pose = torch.eye(4)
        pose[:3, :3] = euler_rotation(face.pitch, face.yaw)
        bundles.append(
            RenderBundle(
                np.zeros((24, 24, 3)),
                np.ones((24, 24)),
                (6 / length).numpy(),
                pose.numpy(),
                intrinsics.numpy(),
                median_depth=(4 / length).numpy(),
            )
        )
    bundles[1].alpha[2, 3] = 0.94
    return bundles


class _Sphere(nn.Module):
    num_tokens_range = (1200, 3600)

    def __init__(self) -> None:
        super().__init__()
        self.radius = nn.Parameter(torch.tensor(2.0))
        self.fovs: list[float] = []
        self.normals = 0
        self.sky_sizes: list[tuple[int, ...]] = []

    def infer(self, image: Tensor, num_tokens: int, *, fov_x: Tensor, apply_mask: bool, refine_steps: int):
        assert not apply_mask
        assert (num_tokens, refine_steps) == (2500, 3)
        assert image.dtype == torch.float32
        self.fovs.append(float(fov_x))
        return {"depth": self.radius * camera_rays_tensor(image.size(-1), float(fov_x), image.device)[..., 2]}

    def forward(self, image: Tensor, *, num_tokens: int, refine_steps: int):
        assert refine_steps == 0
        if num_tokens == 600:
            self.normals += 1
            return {"normal": camera_rays_tensor(image.size(-1), self.fovs[-1], image.device)[None]}
        assert num_tokens == self.num_tokens_range[1]
        self.sky_sizes.append(tuple(image.shape))
        return {"mask": torch.full((1, 1, 6, 12), 0.9) if len(self.sky_sizes) == 1 else torch.full((1, 6, 12), 0.05)}
