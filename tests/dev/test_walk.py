from unittest.mock import MagicMock
from weakref import ref

import numpy as np
import pytest
import torch
from torch import nn

from mundus.dev import iteration, walk
from mundus.dev.completion import Completer
from mundus.dev.depth import DepthResult, RouteMasks
from mundus.dev.generate.constants import DIFIX_SEED
from mundus.dev.nav.directions import NoViableDirectionError
from mundus.dev.nav.geom import InvalidNavigationError
from mundus.dev.render.cubemap import CubemapRenderer
from mundus.dev.render.faces import CUBE_FACES
from mundus.dev.render.frame import WalkFrame
from mundus.dev.render.types import RenderBundle, RenderedPanorama
from mundus.dev.runtime.models import DevRuntime
from mundus.dev.train import constants
from mundus.types.geometry import Geometry
from mundus.types.panorama import Panorama


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    monkeypatch.setattr(constants, "RESERVOIR_CAPACITY", 2048)
    model = MagicMock(spec=DevRuntime)
    model.resident = True
    rgb = torch.rand(32, 64, 3)
    sky = torch.zeros((32, 64), dtype=torch.bool)
    model.geometry.return_value = Geometry(rgb, torch.full((32, 64), 2.0), torch.zeros_like(rgb), ~sky, sky)
    return model


@pytest.mark.parametrize(
    ("limit", "available", "remaining"),
    [
        (8, 0, [8]),
        (8, 2, [8, 7, 6]),
        (5, 1, [5, 4]),
        (2, 3, [2, 1]),
    ],
)
def test_walk_stops_and_returns_frozen_metric_splats(monkeypatch, runtime, limit, available, remaining):
    panorama = Panorama(runtime.geometry.return_value.rgb)
    planner = MagicMock(frame=WalkFrame(), radial=torch.ones(32, 64))
    planner.anchor.return_value = None
    decisions = iter({"direction": "POS_Z", "tz": 0.1 * (index + 1)} for index in range(available))
    requests, fits, previous = [], [], []

    def decide(bind, left):
        assert not torch.is_grad_enabled()
        bind()
        assert planner.renderer.splats is previous[-1]()
        requests.append(left)
        return next(decisions, None)

    def train(corpus, *, base, final):
        assert torch.is_grad_enabled()
        assert not torch.is_inference_mode_enabled()
        assert not previous or previous[-1]() is None
        fits.append((base, final, len(corpus.views)))
        world = nn.ParameterDict(
            {
                "means": torch.arange(9).float().view(3, 3) + len(fits),
                "scales": torch.full((3, 3), 0.5).log(),
                "quats": torch.ones(3, 4),
                "opacities": torch.tensor([0.1, 0.09, 0.7]).logit(),
                "sh0": torch.zeros(3, 1, 3),
                "shN": torch.zeros(3, 0, 3),
            }
        )
        previous.append(ref(world))
        return world

    def sweep(world, views, refine, height):
        assert len(world.means) == 2
        assert height == 1
        assert [view.name for view in views[-6:]] == [
            f"cube_iter{len(fits) - 1:02d}_POS_Z_{face.name}.png" for face in CUBE_FACES
        ]
        refine(torch.zeros(1, 3, 8, 8), 3)
        return [views[0]]

    planner.decide.side_effect = decide
    monkeypatch.setattr(walk.Planner, "create", lambda radial, world: planner)
    monkeypatch.setattr(walk, "train_world", train)
    monkeypatch.setattr(walk, "sweep_views", sweep)
    monkeypatch.setattr(walk, "disocclusion_shell", lambda world, views: (world, 1))
    monkeypatch.setattr(walk, "shell_within_reach", lambda world, added, views: world)
    _cpu_views(monkeypatch, runtime)

    with torch.inference_mode():
        result = walk.reconstruct(runtime, panorama, "room", limit)

    moves = min(available, limit)
    assert requests == remaining
    assert planner.apply.call_count == moves
    expected = [(True, False, 12)] + [(False, False, 12 + 6 * index) for index in range(1, moves + 1)]
    if moves:
        expected.append((False, True, 13 + 6 * moves))
        assert runtime.noref().refine_view.call_args.args[-1] == DIFIX_SEED + 3
    else:
        runtime.noref.assert_not_called()
        runtime.flux.assert_not_called()
    assert fits == expected
    assert runtime.before_fit.call_count == len(fits)
    assert result.geometry is runtime.geometry.return_value
    assert result.panorama is panorama
    assert len(result) == 2
    means = torch.tensor([[0, 1, 2], [6, 7, 8]]).float() + len(fits)
    torch.testing.assert_close(result.splats["means"], means * 2)
    torch.testing.assert_close(result.splats["scales"].exp(), torch.ones(2, 3))
    torch.testing.assert_close(result.splats["opacities"].sigmoid(), torch.tensor([0.1, 0.7]))
    assert all(not value.requires_grad and not value.is_inference() for value in result.splats.values())


@pytest.fixture
def base_fit(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    fit = MagicMock(
        return_value=nn.ParameterDict(
            {
                "means": torch.eye(3),
                "scales": torch.full((3, 3), 0.1).log(),
                "opacities": torch.tensor([0.1, 0.01, 0.8]).logit(),
            }
        )
    )
    monkeypatch.setattr(walk, "train_world", fit)
    return fit


def test_blocked_planner_returns_filtered_metric_base(monkeypatch, runtime, base_fit):
    panorama = Panorama(runtime.geometry.return_value.rgb)
    monkeypatch.setattr(walk.Planner, "create", MagicMock(side_effect=NoViableDirectionError))

    result = walk.reconstruct(runtime, panorama, "room", 8)

    base_fit.assert_called_once()
    runtime.noref.assert_not_called()
    torch.testing.assert_close(result.splats["means"], torch.tensor([[2.0, 0, 0], [0, 0, 2]]))
    torch.testing.assert_close(result.splats["scales"].exp(), torch.full((2, 3), 0.2))


def test_the_last_step_drops_oversized_splats(monkeypatch, runtime, base_fit):
    base_fit.return_value["scales"].data[2] = 0
    monkeypatch.setattr(walk.Planner, "create", MagicMock(side_effect=NoViableDirectionError))

    result = walk.reconstruct(runtime, Panorama(runtime.geometry.return_value.rgb), "room", 8)

    torch.testing.assert_close(result.splats["means"], torch.tensor([[2.0, 0, 0]]))
    assert result.size_limit == constants.SIZE_LIMIT


def test_unsupported_rays_are_sky_only_during_founding(monkeypatch, runtime, base_fit):
    geometry = runtime.geometry.return_value
    geometry.mask[0] = False
    geometry.distance[0] = torch.inf
    planner = MagicMock(frame=WalkFrame())
    planner.decide.return_value = None
    monkeypatch.setattr(walk.Planner, "create", lambda radial, world: planner)

    result = walk.reconstruct(runtime, Panorama(geometry.rgb), "room", 1)

    torch.testing.assert_close(base_fit.call_args.args[0].founder.sky, ~geometry.mask)
    assert result.geometry is geometry
    assert not result.geometry.sky_mask.any()
    assert result.geometry.distance[0].isinf().all()


def test_anchor_cannot_take_camera_outside_founder_envelope(monkeypatch, runtime):
    planner = MagicMock(frame=WalkFrame())
    planner.decide.return_value = {"direction": "POS_X", "tz": 2.0}
    planner.anchor.return_value = [0, 0, 2]
    monkeypatch.setattr(walk.Planner, "create", lambda radial, world: planner)
    monkeypatch.setattr(walk, "train_world", lambda *args, **kwargs: nn.ParameterDict())

    with pytest.raises(InvalidNavigationError, match="founder envelope"):
        walk.reconstruct(runtime, Panorama(runtime.geometry.return_value.rgb), "room", 1)

    planner.apply.assert_not_called()
    runtime.flux.assert_not_called()


def test_low_memory_augmentation_releases_depth_before_restoring_corpus(monkeypatch, runtime):
    _cpu_views(monkeypatch, runtime)
    runtime.resident = False
    panorama = Panorama(runtime.geometry.return_value.rgb)
    corpus = MagicMock(on_gpu=True)
    corpus.founder.has_sky = False
    corpus.founder.radial = torch.ones(32, 64)
    events = []
    runtime.depth.side_effect = lambda: events.append("depth")
    runtime.before_fit.side_effect = lambda: events.append("release")
    corpus.unpark.side_effect = lambda device: events.append("restore")
    move = iteration.Iteration(Completer(runtime, panorama, corpus), WalkFrame())
    step = iteration.Step(1, "POS_Z", 0.1, None)
    rendered = move.render(nn.ParameterDict(), step)

    move.augment(rendered, step)

    assert events == ["depth", "release", "restore"]


def test_native_failure_restores_parked_corpus(runtime):
    panorama = Panorama(torch.zeros(33, 66, 3))
    corpus = MagicMock(on_gpu=True)
    corpus.founder.radial = torch.ones(33, 66)
    runtime.native_exclusive.return_value = True
    runtime.native().refine_batch.side_effect = torch.OutOfMemoryError()
    known = RenderedPanorama(torch.zeros(3, 33, 66), torch.ones(33, 66))
    runtime.flux().inpaint_panorama.return_value = (known.rgb, [], [], 0)

    with pytest.raises(torch.OutOfMemoryError):
        Completer(runtime, panorama, corpus)([], known, WalkFrame())

    corpus.park.assert_called_once()
    runtime.park_for_native.assert_called_once()
    corpus.unpark.assert_called_once_with(torch.device("cpu"))


def test_native_refinement_preserves_custom_panorama_shape_and_sky(runtime):
    panorama = Panorama(torch.zeros(33, 66, 3))
    corpus = MagicMock(on_gpu=False)
    corpus.founder.has_sky = True
    known = RenderedPanorama(torch.zeros(3, 33, 66), torch.ones(33, 66))

    def fill(bundles, canvas, resolution, refine, frame, prompt):
        image = refine(torch.zeros(3, 32, 64), 0)
        torch.testing.assert_close(image, torch.ones_like(image))
        return canvas.rgb, [], [], 5

    runtime.flux().inpaint_panorama.side_effect = fill
    runtime.guided().refine_batch.return_value = torch.zeros(1, 3, 32, 64)
    runtime.noref().refine_batch.return_value = torch.ones(1, 3, 32, 64)
    runtime.native().refine_batch.return_value = torch.ones(1, 3, 32, 64)
    runtime.sky().predict.side_effect = [
        MagicMock(mask=torch.ones(32, 64, dtype=torch.bool)),
        MagicMock(mask=torch.zeros(33, 66, dtype=torch.bool)),
    ]

    result = Completer(runtime, panorama, corpus)([], known, WalkFrame())

    assert result.image.shape == (3, 33, 66)
    assert not result.sky.any()
    native = runtime.native().refine_batch.call_args.kwargs
    assert (native["height"], native["width"]) == (32, 64)


def _cpu_views(monkeypatch, runtime):
    plane = np.ones((32, 32))
    matrix = np.array([[16, 0, 16], [0, 16, 16], [0, 0, 1]])
    known = RenderedPanorama(torch.zeros(3, 32, 64), torch.ones(32, 64))

    def render(*args, **kwargs):
        if kwargs["max_batch"] is None:
            raise torch.OutOfMemoryError
        return {
            face.name: RenderBundle(np.zeros((32, 32, 3)), plane, plane, np.eye(4), matrix, plane * 2, plane)
            for face in reversed(CUBE_FACES)
        }

    def fill(bundles, canvas, resolution, refine, frame, prompt):
        masks = [np.zeros((32, 32), dtype=bool) for _ in bundles]
        return refine(canvas.rgb, 3), masks, masks, 3

    def guided(images, refs, **kwargs):
        rgb = runtime.geometry.return_value.rgb
        torch.testing.assert_close(refs[0], torch.roll(rgb.permute(2, 0, 1).bfloat16(), -3, -1))
        return refs

    def depth(image, sky, generated, trusted, *args, **kwargs):
        assert not sky.any()
        assert (trusted.z_depth == 2).all()
        routes = RouteMasks(~generated, generated, generated)
        return DepthResult(trusted.z_depth, routes, sky, generated, sky, sky, sky, sky, torch.zeros(6, 32, 32, 3))

    monkeypatch.setattr(CubemapRenderer, "render_faces", render)
    monkeypatch.setattr(CubemapRenderer, "render_panorama", lambda *args: known)
    monkeypatch.setattr(iteration, "estimate_depth", depth)
    runtime.flux.return_value.inpaint_panorama.side_effect = fill
    runtime.guided.return_value.refine_batch.side_effect = guided
