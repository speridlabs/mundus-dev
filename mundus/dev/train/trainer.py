"""Fitting splats to the training data."""

from __future__ import annotations

import gc
from typing import override

import torch
import torch.nn.functional as F

from mundus.dev.train import constants
from mundus.dev.train.carve import soft_carve
from mundus.dev.train.corpus import TrainingCorpus
from mundus.dev.train.losses import surface_loss, view_loss
from mundus.dev.train.scale import cap_birth_scales
from mundus.dev.train.splats import create_splats, default_strategy
from mundus.errors import ReconstructionError


class InvalidTrainingPassError(ReconstructionError):
    """A fit was asked to be the first and the last at once."""

    @override
    def __str__(self) -> str:
        return "a retrain cannot be both the base and the final pass"


@torch.inference_mode(False)
@torch.enable_grad()
def train_world(corpus: TrainingCorpus, *, base: bool = False, final: bool = False) -> torch.nn.ParameterDict:
    """Fit splats from the points and views gathered so far.

    Args:
        corpus: The training data.
        base: The first fit, to the first panorama only.
        final: The last fit, longer, which also closes thin spots.

    Returns:
        The splats, frozen.
    """
    if base and final:
        raise InvalidTrainingPassError
    recipe = constants.BASE if base else constants.FINAL if final else constants.ITERATION
    splats = _fit(corpus, recipe, base=base)
    splats.zero_grad(set_to_none=True)
    splats.requires_grad_(False)
    gc.collect()
    torch.cuda.empty_cache()
    if not base:
        from mundus.dev.train.prune import prune_in_front

        soft_carve(splats, corpus.views)
        prune_in_front(splats, corpus.views, newest_only=not final)
    return splats


@torch.no_grad()
def scale_steps_to_size(splats: torch.nn.ParameterDict, before: torch.Tensor) -> None:
    """Make each splat move in proportion to its size."""
    size = splats["scales"].exp().amax(dim=-1, keepdim=True)
    splats["means"].copy_(before + (splats["means"] - before) * size)


def _fit(corpus: TrainingCorpus, recipe: constants.Recipe, *, base: bool) -> torch.nn.ParameterDict:
    from fornax.training import get_sh_degree, make_strategy
    from fornax.training.losses import opacity_reg, scale_reg
    from fornax.training.modules import BilateralGridModule, TrainingModules
    from fornax.training.optimizers import create_splat_optimizers, create_splat_schedulers, step_splat_optimizers
    from fornax.training.render import RenderConfig, render
    from fornax.training.utils import set_random_seed, sh_degree_interval_for

    device = corpus.founder.device
    max_steps = int(constants.FORNAX_MAX_STEPS * recipe.steps_scaler)
    set_random_seed(constants.FORNAX_SEED)
    sample = corpus.training_sample()
    normals = sample.normals.to(device)
    splats = create_splats(
        sample.positions.to(device),
        sample.colors.to(device),
        normals,
        init_opacity=recipe.init_opacity,
        flat_ratio=recipe.flat_ratio,
    )
    cap_birth_scales(splats, sample.need, corpus.founder)

    scene_scale = corpus.scene_scale() * 1.1
    modules = TrainingModules([BilateralGridModule(len(corpus.views)).to(device)])
    splats = modules.setup(splats)
    optimizers = create_splat_optimizers(
        splats,
        scene_scale=scene_scale if base else 1.0,
        sparse_grad=constants.FORNAX_SPARSE_GRAD,
        visible_adam=constants.FORNAX_VISIBLE_ADAM,
        lr_overrides=None if base else {"means": constants.FORNAX_POSITION_LR},
    )
    schedulers = create_splat_schedulers(optimizers, max_steps)
    modules.init_schedulers(max_steps)
    strategy = make_strategy(default_strategy(max_steps), scene_scale=scene_scale, max_steps=max_steps)
    strategy.check_sanity(splats, optimizers)
    if not base:
        oriented = normals.norm(dim=-1, keepdim=True) > 0.5
        strategy.state["birth_means"] = splats["means"].detach().clone()
        strategy.state["birth_normals"] = torch.where(oriented, F.normalize(normals, dim=-1), torch.zeros_like(normals))
    render_cfg = RenderConfig(packed=True, sparse_grad=constants.FORNAX_SPARSE_GRAD, absgrad=strategy.absgrad)
    sh_interval, degree = sh_degree_interval_for(max_steps), get_sh_degree(splats)
    order = torch.Generator().manual_seed(constants.FORNAX_SEED)
    permutation: list[int] = []
    for step in range(max_steps):
        if not permutation:
            permutation = torch.randperm(len(corpus.views), generator=order).tolist()
        batch, depth_target, unknown = corpus.batch(permutation.pop(), device)
        splats, batch = modules.pre_render(splats, batch)
        out = render(splats, batch, sh_degree=min(step // sh_interval, degree), cfg=render_cfg, device=str(device))
        splats, batch, out = modules.post_render(splats, batch, out)
        strategy.before_backward(splats, optimizers, out.info, step)
        loss = view_loss(out, batch.pixels, depth_target, unknown, recipe.coverage_lambda)
        if recipe.opacity_reg:
            loss = loss + opacity_reg(splats)
        loss = loss + scale_reg(splats) + modules.regularization()
        if not base and step % constants.FORNAX_SURFACE_EVERY == 0:
            flat, drift, orient = surface_loss(
                splats,
                out.info["gaussian_ids"],
                strategy.state["birth_means"],
                strategy.state["birth_normals"],
            )
            loss = loss + constants.FORNAX_SURFACE_EVERY * (
                constants.FORNAX_FLAT_LAMBDA * flat
                + constants.FORNAX_ANCHOR_LAMBDA * drift
                + constants.FORNAX_ORIENT_LAMBDA * orient
            )
        loss.backward()
        before = None if base else splats["means"].detach().clone()
        step_splat_optimizers(
            optimizers,
            splats,
            out.info,
            sparse_grad=constants.FORNAX_SPARSE_GRAD,
            packed=True,
            visible_adam=constants.FORNAX_VISIBLE_ADAM,
            schedulers=schedulers,
        )
        if before is not None:
            scale_steps_to_size(splats, before)
        modules.step()
        strategy.after_backward(
            splats,
            optimizers,
            out.info,
            step,
            lr=float(schedulers[0].get_last_lr()[0]),
            packed=True,
        )
    return modules.pre_export(splats)
