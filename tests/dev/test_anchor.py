import torch
from torch import Tensor

from mundus.dev.align.anchor import (
    anchor_views,
    snap_between_plateaus,
    snap_to_plateaus,
    step_band,
    weighted_harmonic,
)


def _anchored(prediction: Tensor, truth: Tensor, known: Tensor) -> Tensor:
    return anchor_views(prediction[None], truth[None], known[None], prediction.device)[0]


def test_known_pixels_keep_their_depth() -> None:
    truth = _step()
    known = torch.zeros_like(truth, dtype=torch.bool)
    known[:, ::3] = True
    anchored = _anchored(truth * 0.5, truth, known)
    torch.testing.assert_close(anchored[known], truth[known])


def test_a_step_stays_a_step_inside_a_hole() -> None:
    truth = _step()
    known = torch.zeros_like(truth, dtype=torch.bool)
    known[:, :7] = True
    known[:, -7:] = True
    anchored = _anchored(truth * 0.4, truth, known)
    torch.testing.assert_close(anchored[~known], truth[~known], rtol=2e-2, atol=0)
    assert not ((anchored > 1.1) & (anchored < 2.7)).any()


def test_the_step_band_marks_only_the_jump() -> None:
    band = step_band(_step().log())
    assert band[:, 14:18].all()
    assert not band[:, :10].any()
    assert not band[:, 22:].any()


def test_hole_band_leans_to_the_far_plateau() -> None:
    log_depth = _step().log()
    band = step_band(log_depth)
    log_depth[:, 16] = torch.log(torch.tensor(1.4))
    hole = torch.zeros_like(band)
    hole[0] = True
    snapped = snap_to_plateaus(log_depth, band, hole).exp()
    torch.testing.assert_close(snapped[:2, 16], torch.tensor([3.0, 1.0]))


def test_generated_pixels_between_plateaus_snap_to_the_nearer() -> None:
    depth = _step()
    depth[:, 16] = 1.3
    known = torch.zeros_like(depth, dtype=torch.bool)
    known[0] = True
    snapped = snap_between_plateaus(depth, known)
    torch.testing.assert_close(snapped[:2, 16], torch.tensor([1.3, 1.0]))


def test_batched_anchoring_is_deterministic_with_a_sparse_view() -> None:
    truth = torch.stack([_step(), _step() * 2, _step() * 3])
    known = torch.rand(truth.shape, generator=torch.Generator().manual_seed(0)) > 0.7
    known[1] = False
    known[1, 0, :15] = True
    prediction = truth * 0.7
    prediction[1, 0, -1] = torch.nan
    anchored = anchor_views(prediction, truth, known, "cpu", chunk=2)
    separate = anchor_views(prediction, truth, known, "cpu", chunk=1)
    assert torch.equal(anchored, separate)
    torch.testing.assert_close(anchored[1], truth[1] * 0.7)
    torch.testing.assert_close(anchored[[0, 2]], truth[[0, 2]], rtol=2e-2, atol=0)


def test_weighted_harmonic_obeys_fixed_boundaries_and_breaks_at_zero_weight() -> None:
    initial = torch.tensor([[[2.0, 0.0, 0.0, 8.0]], [[2.0, 0.0, 0.0, 8.0]]])
    horizontal = torch.tensor([[[1.0, 1.0, 1.0]], [[1.0, 0.0, 1.0]]])
    result = weighted_harmonic(initial, initial > 0, horizontal, torch.empty(2, 0, 4), 0.0, iterations=10)
    torch.testing.assert_close(result[:, 0], torch.tensor([[2.0, 4.0, 6.0, 8.0], [2.0, 2.0, 8.0, 8.0]]))


def test_generated_wall_stays_flat_under_affine_disparity_shift() -> None:
    pixel = (torch.arange(40) + 0.5 - 20) / 20
    vertical, horizontal = torch.meshgrid(pixel, pixel, indexing="ij")
    truth = 4 / (1 + 0.2 * horizontal - 0.15 * vertical)
    wall = (horizontal.abs() < 0.65) & (vertical.abs() < 0.65)
    prediction = truth / (1.6 + 0.1 * truth)
    anchored = _anchored(prediction, truth, ~wall)
    rays = torch.stack([horizontal[wall], vertical[wall], torch.ones_like(horizontal[wall])], dim=-1)
    points = rays * anchored[wall][:, None]
    centred = points - points.mean(0)
    normal = torch.linalg.svd(centred, full_matrices=False).Vh[2]
    flatness = (centred @ normal).square().mean().sqrt() / anchored[wall].median()
    assert flatness < 0.025
    torch.testing.assert_close(anchored[wall], truth[wall], rtol=0.01, atol=0)


def _step() -> Tensor:
    depth = torch.full((32, 32), 3.0)
    depth[:, :16] = 1.0
    return depth
