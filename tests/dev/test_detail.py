from __future__ import annotations

import numpy as np
import torch

from mundus.dev.train import detail as D
from mundus.dev.train.corpus import View

SIZE = 64
FOCAL = 32.0


def _view(pixels: torch.Tensor, depth: torch.Tensor) -> View:
    intrinsics = np.array([[FOCAL, 0.0, SIZE / 2], [0.0, FOCAL, SIZE / 2], [0.0, 0.0, 1.0]], dtype=np.float32)
    return View("cube_test.png", np.eye(4, dtype=np.float32), intrinsics, pixels, depth)


def _flat(value: int = 128) -> torch.Tensor:
    return torch.full((SIZE, SIZE, 3), value, dtype=torch.uint8)


def test_a_smooth_view_is_smooth_at_the_largest_scale() -> None:
    scale = D.smooth_scale(_flat(), torch.full((SIZE, SIZE), 2.0))
    assert bool((scale == 2**D.LEVELS).all())


def test_pixel_texture_and_depth_steps_need_single_pixels() -> None:
    checker = _flat()
    checker[::2, ::2] = 255
    assert bool((D.smooth_scale(checker, torch.full((SIZE, SIZE), 2.0)) == 1).all())
    step = torch.full((SIZE, SIZE), 2.0)
    step[:, SIZE // 2 :] = 3.0
    scale = D.smooth_scale(_flat(), step)
    assert bool((scale[:, SIZE // 2 - 1 : SIZE // 2 + 1] == 1).all())
    assert bool((scale[:, :8] > 1).all())
    assert bool((scale[:, -8:] > 1).all())


def test_unknown_pixels_have_no_scale() -> None:
    depth = torch.full((SIZE, SIZE), 2.0)
    depth[:8] = 0
    assert bool((D.smooth_scale(_flat(), depth)[:8] == 0).all())


def test_the_need_is_support_times_scale_times_footprint_and_infinite_when_unseen() -> None:
    view = _view(_flat(), torch.full((SIZE, SIZE), 2.0))
    need = D.needed_spacing(torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 3.0]]), [view])
    assert torch.isclose(need[0], torch.tensor(D.SUPPORT_PX * 2**D.LEVELS * 2.0 / FOCAL))
    assert torch.isinf(need[1])


def test_points_are_kept_by_their_spacing_over_their_need() -> None:
    view = _view(_flat(), torch.full((SIZE, SIZE), 2.0))
    points = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]])
    need = D.SUPPORT_PX * 2**D.LEVELS * 2.0 / FOCAL
    keep, _ = D.keep_probability(points, torch.tensor([need / 2, 2 * need, 0.01]), [view])
    assert torch.allclose(keep, torch.tensor([0.25, 1.0, 1.0]))


def test_a_view_sees_from_the_render_near_plane() -> None:
    from mundus.dev.render.median import NEAR

    close = 2 * NEAR
    view = _view(_flat(), torch.full((SIZE, SIZE), close))
    need = D.needed_spacing(torch.tensor([[0.0, 0.0, close], [0.0, 0.0, NEAR / 2]]), [view])
    assert torch.isfinite(need[0])
    assert torch.isinf(need[1])
