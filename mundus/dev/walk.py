"""The whole of variant ``dev``: fit, walk, complete, fit again."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

import torch
from torch import nn

from mundus.dev.common import MIN_OPACITY
from mundus.dev.completion import Completer
from mundus.dev.found.founder import found_scene
from mundus.dev.found.sky import training_geometry
from mundus.dev.generate.constants import DIFIX_SEED
from mundus.dev.iteration import Iteration, Step
from mundus.dev.nav.directions import NoViableDirectionError
from mundus.dev.nav.geom import InvalidNavigationError
from mundus.dev.nav.parallax import camera_height
from mundus.dev.nav.planner import Planner
from mundus.dev.nav.step import founder_relative_offset, inside_founder_envelope
from mundus.dev.train.constants import SIZE_LIMIT
from mundus.dev.train.corpus import TrainingCorpus
from mundus.dev.train.reach import shell_within_reach
from mundus.dev.train.shell import disocclusion_shell
from mundus.dev.train.sweep import World as SweepWorld
from mundus.dev.train.sweep import opacity_mask, sweep_views
from mundus.dev.train.trainer import train_world
from mundus.progress import LOG
from mundus.types.splats import without_oversized
from mundus.types.world import World

if TYPE_CHECKING:
    from mundus.dev.runtime.models import DevRuntime
    from mundus.types.geometry import Geometry
    from mundus.types.panorama import Panorama


@torch.inference_mode(False)
@torch.no_grad()
def reconstruct(
    runtime: DevRuntime,
    panorama: Panorama,
    prompt: str,
    iterations: int,
) -> World:
    """Build a world from a panorama.

    Args:
        runtime: The image models.
        panorama: The panorama, on the card.
        prompt: What the place is; the parts nobody has seen are painted from it.
        iterations: The most camera moves.

    Returns:
        The world, in metres.
    """
    runtime.prepare(panorama.width, prompt)
    geometry = runtime.geometry(panorama)
    corpus = found_scene(training_geometry(geometry))
    scale = corpus.founder.scale
    world = _fit(runtime, corpus, base=True)
    try:
        planner = Planner.create(corpus.founder.radial, world)
    except NoViableDirectionError:
        LOG.info("walk: no free way to move, the world is what the first point of view sees")
        return _finished(panorama, geometry, _metric_splats(world, scale))
    iteration = Iteration(Completer(runtime, panorama, corpus), planner.frame)

    def bind() -> None:
        planner.renderer.splats = world

    moves = 0
    while moves < iterations:
        decision = planner.decide(bind, iterations - moves)
        planner.renderer.splats = nn.ParameterDict()
        if decision is None:
            break
        direction, tz, anchor = decision["direction"], decision["tz"], planner.anchor(decision)
        if not inside_founder_envelope(direction, tz, planner.frame, anchor):
            displacement = founder_relative_offset(direction, tz, planner.frame, anchor).norm()
            raise InvalidNavigationError(f"camera displacement {float(displacement):.6f} exceeds the founder envelope")
        started = time.perf_counter()
        step = Step(moves + 1, direction, tz, anchor)
        rendered = iteration.render(world, step)
        del world
        iteration.augment(rendered, step)
        del rendered
        world = _fit(runtime, corpus)
        planner.apply(decision)
        moves += 1
        LOG.info("walk: move %d of at most %d (%.1f s)", moves, iterations, time.perf_counter() - started)

    del iteration
    if moves:
        sweep = SweepWorld.of(world, MIN_OPACITY)
        del world
        _sweep(runtime, corpus, sweep, camera_height(planner.radial))
        del sweep
        world = _fit(runtime, corpus, final=True)
        views = corpus.views
        del corpus
        world, added = disocclusion_shell(world, views)
        world = shell_within_reach(world, added, views)
    return _finished(panorama, geometry, _metric_splats(world, scale))


def _fit(runtime: DevRuntime, corpus: TrainingCorpus, *, base: bool = False, final: bool = False) -> nn.ParameterDict:
    runtime.before_fit()
    with torch.inference_mode(False), torch.enable_grad():
        return train_world(corpus, base=base, final=final)


def _sweep(runtime: DevRuntime, corpus: TrainingCorpus, world: SweepWorld, height: float) -> None:
    difix = runtime.noref()
    with difix.perspective():
        views = sweep_views(
            world,
            corpus.views,
            lambda image, index: difix.refine_view(image, DIFIX_SEED + index),
            height,
        )
    corpus.extend(views)


def _finished(panorama: Panorama, geometry: Geometry, splats: nn.ParameterDict) -> World:
    return World(panorama, geometry, without_oversized(splats, SIZE_LIMIT), size_limit=SIZE_LIMIT)


def _metric_splats(world: nn.ParameterDict, scale: float) -> nn.ParameterDict:
    keep = opacity_mask(world, MIN_OPACITY)
    splats = nn.ParameterDict(
        {key: nn.Parameter(value.detach()[keep], requires_grad=False) for key, value in world.items()}
    )
    splats["means"].div_(scale)
    splats["scales"].sub_(math.log(scale))
    return splats
