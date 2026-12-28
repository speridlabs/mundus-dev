"""A screened Poisson solver whose links weaken at depth edges."""

from collections.abc import Callable
from functools import partial

import torch
from torch import Tensor

from mundus.dev.align.cg import cg_step

SOLVE_TOLERANCE = 1e-12
GRAPH_STEPS = 50


def weighted_harmonic(
    initial: Tensor,
    fixed: Tensor,
    weight_x: Tensor,
    weight_y: Tensor,
    screen: float,
    *,
    iterations: int,
) -> Tensor:
    """Spread the fixed values over the free pixels, more easily where the edge weights are high."""
    free = ~fixed
    base = initial * fixed
    rhs = (-_divergence(base, weight_x, weight_y) + screen * initial) * free
    solution = (initial * free).clone()
    residual = rhs - _operator(solution, free, weight_x, weight_y, screen)
    energy = (residual * residual).sum(dim=(-2, -1), keepdim=True)
    done = torch.zeros_like(energy, dtype=torch.bool)
    state = (solution, residual, residual.clone(), energy, done)
    if solution.is_cuda:
        step = partial(
            cg_step,
            *state,
            free=free.float().contiguous(),
            weight_x=weight_x.contiguous(),
            weight_y=weight_y.contiguous(),
            screen=screen,
            tolerance=SOLVE_TOLERANCE,
        )
    else:
        step = partial(_cg_step, *state, free=free, weight_x=weight_x, weight_y=weight_y, screen=screen)
    blocks, rest = divmod(iterations, GRAPH_STEPS)
    replay = _captured(step, state) if solution.is_cuda and blocks else partial(_block, step)
    for _ in range(blocks):
        replay()
        if bool(done.all()):
            break
    for _ in range(rest):
        step()
    return solution * free + base


def _block(step: Callable[[], None]) -> None:
    for _ in range(GRAPH_STEPS):
        step()


def _captured(step: Callable[[], None], state: tuple[Tensor, ...]) -> Callable[[], None]:
    originals = tuple(tensor.clone() for tensor in state)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
        for tensor, original in zip(state, originals, strict=True):
            tensor.copy_(original)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _block(step)
    return graph.replay


def _cg_step(
    solution: Tensor,
    residual: Tensor,
    direction: Tensor,
    energy: Tensor,
    done: Tensor,
    *,
    free: Tensor,
    weight_x: Tensor,
    weight_y: Tensor,
    screen: float,
) -> None:
    product = _operator(direction, free, weight_x, weight_y, screen)
    step = energy / (direction * product).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
    moved = solution + step * direction
    reduced = residual - step * product
    next_energy = (reduced * reduced).sum(dim=(-2, -1), keepdim=True)
    converged = next_energy < SOLVE_TOLERANCE
    hold = done | converged
    solution.copy_(torch.where(done, solution, moved))
    residual.copy_(torch.where(done, residual, reduced))
    direction.copy_(torch.where(hold, direction, reduced + (next_energy / energy) * direction))
    energy.copy_(torch.where(hold, energy, next_energy))
    done.logical_or_(converged)


def _operator(values: Tensor, free: Tensor, weight_x: Tensor, weight_y: Tensor, screen: float) -> Tensor:
    masked = values * free
    return (_divergence(masked, weight_x, weight_y) + screen * masked) * free


def _divergence(values: Tensor, weight_x: Tensor, weight_y: Tensor) -> Tensor:
    flow_x = weight_x * (values[..., :, :-1] - values[..., :, 1:])
    flow_y = weight_y * (values[..., :-1, :] - values[..., 1:, :])
    out = torch.zeros_like(values)
    out[..., :, :-1] += flow_x
    out[..., :, 1:] -= flow_x
    out[..., :-1, :] += flow_y
    out[..., 1:, :] -= flow_y
    return out
