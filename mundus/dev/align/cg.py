"""One conjugate-gradient step on the card, as three Triton kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

BLOCK = 1024


def cg_step(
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
    tolerance: float,
) -> None:
    """Advance the solver of `mundus.dev.align.harmonic` by one step, in place."""
    height, width = direction.shape[-2:]
    total = direction.numel()
    channels = direction.shape[1] if direction.ndim == 4 else 1
    grid = (triton.cdiv(total, BLOCK),)
    shape = (total, height * width)
    product, dp, rr = torch.empty_like(direction), torch.empty_like(direction), torch.empty_like(direction)
    _operator_kernel.run(
        (direction, free),
        (weight_x, weight_y, screen),
        (product, dp),
        (total, height, width, channels, 0 if free.ndim == 2 else height * width),
        block=BLOCK,
        grid=grid,
        warmup=False,
        enable_fp_fusion=False,
    )
    step = energy / dp.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
    _update_kernel.run(
        (solution, residual, direction),
        (product, rr),
        (step, done),
        shape,
        block=BLOCK,
        grid=grid,
        warmup=False,
        enable_fp_fusion=False,
    )
    next_energy = rr.sum(dim=(-2, -1), keepdim=True)
    converged = next_energy < tolerance
    hold = done | converged
    _direction_kernel.run(
        direction,
        residual,
        (next_energy / energy, hold),
        shape,
        block=BLOCK,
        grid=grid,
        warmup=False,
        enable_fp_fusion=False,
    )
    energy.copy_(torch.where(hold, energy, next_energy))
    done.logical_or_(converged)


@triton.jit
def _operator_kernel(
    inputs: tl.tuple,
    stencil: tl.tuple,
    outputs: tl.tuple,
    shape: tl.tuple,
    block: tl.constexpr,
) -> None:
    direction_ptr, free_ptr = inputs
    wx_ptr, wy_ptr, screen = stencil
    product_ptr, dp_ptr = outputs
    total, height, width, channels, free_batch = shape
    index = tl.program_id(0) * block + tl.arange(0, block)
    mask = index < total
    area = height * width
    system = index // area
    pixel = index - system * area
    row = pixel // width
    col = pixel - row * width
    batch = system // channels
    free_index = batch * free_batch + pixel
    right, left = mask & (col < width - 1), mask & (col >= 1)
    down, up = mask & (row < height - 1), mask & (row >= 1)
    direction = tl.load(direction_ptr + index, mask=mask, other=0.0)
    free = tl.load(free_ptr + free_index, mask=mask, other=0.0)
    center = direction * free
    xr = tl.load(direction_ptr + index + 1, mask=right, other=0.0)
    xr *= tl.load(free_ptr + free_index + 1, mask=right, other=0.0)
    xl = tl.load(direction_ptr + index - 1, mask=left, other=0.0)
    xl *= tl.load(free_ptr + free_index - 1, mask=left, other=0.0)
    xd = tl.load(direction_ptr + index + width, mask=down, other=0.0)
    xd *= tl.load(free_ptr + free_index + width, mask=down, other=0.0)
    xu = tl.load(direction_ptr + index - width, mask=up, other=0.0)
    xu *= tl.load(free_ptr + free_index - width, mask=up, other=0.0)
    wx_row = batch * height * (width - 1) + row * (width - 1) + col
    wy_row = batch * (height - 1) * width + row * width + col
    wr = tl.load(wx_ptr + wx_row, mask=right, other=0.0)
    wl = tl.load(wx_ptr + wx_row - 1, mask=left, other=0.0)
    wd = tl.load(wy_ptr + wy_row, mask=down, other=0.0)
    wu = tl.load(wy_ptr + wy_row - width, mask=up, other=0.0)
    acc = tl.full([block], 0, tl.float32)
    acc = tl.where(right, acc + wr * (center - xr), acc)
    acc = tl.where(left, acc - wl * (xl - center), acc)
    acc = tl.where(down, acc + wd * (center - xd), acc)
    acc = tl.where(up, acc - wu * (xu - center), acc)
    product = (acc + screen * center) * free
    tl.store(product_ptr + index, product, mask=mask)
    tl.store(dp_ptr + index, direction * product, mask=mask)


@triton.jit
def _update_kernel(
    state: tl.tuple,
    products: tl.tuple,
    control: tl.tuple,
    shape: tl.tuple,
    block: tl.constexpr,
) -> None:
    solution_ptr, residual_ptr, direction_ptr = state
    product_ptr, rr_ptr = products
    step_ptr, done_ptr = control
    total, area = shape
    index = tl.program_id(0) * block + tl.arange(0, block)
    mask = index < total
    system = index // area
    step = tl.load(step_ptr + system, mask=mask, other=0.0)
    done = tl.load(done_ptr + system, mask=mask, other=0) != 0
    solution = tl.load(solution_ptr + index, mask=mask, other=0.0)
    residual = tl.load(residual_ptr + index, mask=mask, other=0.0)
    moved = solution + step * tl.load(direction_ptr + index, mask=mask, other=0.0)
    reduced = residual - step * tl.load(product_ptr + index, mask=mask, other=0.0)
    tl.store(rr_ptr + index, reduced * reduced, mask=mask)
    tl.store(solution_ptr + index, tl.where(done, solution, moved), mask=mask)
    tl.store(residual_ptr + index, tl.where(done, residual, reduced), mask=mask)


@triton.jit
def _direction_kernel(
    direction_ptr: tl.tensor,
    residual_ptr: tl.tensor,
    control: tl.tuple,
    shape: tl.tuple,
    block: tl.constexpr,
) -> None:
    ratio_ptr, hold_ptr = control
    total, area = shape
    index = tl.program_id(0) * block + tl.arange(0, block)
    mask = index < total
    system = index // area
    ratio = tl.load(ratio_ptr + system, mask=mask, other=0.0)
    hold = tl.load(hold_ptr + system, mask=mask, other=0) != 0
    direction = tl.load(direction_ptr + index, mask=mask, other=0.0)
    residual = tl.load(residual_ptr + index, mask=mask, other=0.0)
    tl.store(direction_ptr + index, tl.where(hold, direction, residual + ratio * direction), mask=mask)
