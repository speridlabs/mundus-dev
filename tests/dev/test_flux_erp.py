import numpy as np
import pytest
import torch

from mundus.dev.generate.erp import close_seam, compose_sky, sample_erp_wrap
from mundus.dev.generate.flux import working_canvas
from mundus.dev.generate.ring_fill import ring_fill


def test_wrapped_bilinear_sampling_does_not_wrap_the_poles():
    pano = torch.zeros(3, 4, 8)
    pano[:, :, 0] = 1
    pano[:, 0] = 0.25
    pano[:, -1] = 0.75
    rays = torch.tensor([[[0.0, 0, -1], [0, -1, 0], [0, 1, 0]]])

    samples = sample_erp_wrap(pano, rays)

    torch.testing.assert_close(samples, torch.tensor([0.5, 0.25, 0.75]).expand(3, 1, 3))


def test_close_seam_removes_a_vertical_stripe_and_preserves_interior():
    pano = torch.full((3, 32, 64), 0.75)
    pano[:, :, 20] = 0.25
    striped = pano.clone()
    striped[:, :, [0, -1]] = 0

    torch.testing.assert_close(close_seam(striped), pano)


def test_sky_feather_spans_longitude_and_keeps_foreground():
    guided = torch.zeros(3, 16, 32)
    sky = torch.ones(16, 32, dtype=torch.bool)
    sky[:, 8:24] = False

    result = compose_sky(guided, torch.ones_like(guided), sky)

    torch.testing.assert_close(result[:, :, 0], torch.ones(3, 16))
    assert 0 < result[0, 8, 7] < 1
    assert result[0, 8, 16] == 0


def test_working_canvas_ignores_hole_rgb_and_keeps_half_coverage():
    hole = np.zeros((32, 64), dtype=bool)
    hole[:, :17] = True
    image = np.full((32, 64, 3), 0.6, dtype=np.float32)
    image[hole] = 0

    rgb, mask = working_canvas(image, hole, 32)

    assert mask[:, :8].all()
    assert not mask[:, 8:].any()
    assert not rgb[mask].any()
    np.testing.assert_allclose(rgb[~mask], 0.6, atol=1e-6)


@pytest.mark.parametrize(("near", "safe"), [(2.0, False), (8.0, True)])
def test_ring_uses_farther_surface_but_only_flags_single_surfaces_safe(near: float, safe: bool):
    alpha = np.ones((11, 11), dtype=np.float32)
    alpha[5, 5] = 0.25
    depth = np.full_like(alpha, 8.0)
    depth[:, :5] = near
    rgb = np.zeros((11, 11, 3), dtype=np.float32)
    rgb[..., 2] = 1
    rgb[depth < 8] = [1, 0, 0]
    rgb[5, 5] = [0.25, 0, 0]

    result, filled_depth, filled, single = ring_fill(rgb, alpha, depth)

    assert filled.sum() == 1
    assert single[5, 5] == safe
    assert filled_depth[5, 5] == 8
    np.testing.assert_allclose(result[5, 5], [0.25, 0, 0.75])
    np.testing.assert_array_equal(result[~filled], rgb[~filled])
