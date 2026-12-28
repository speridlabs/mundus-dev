"""Self-attention over the many tokens of a wide panorama."""

from collections.abc import Callable
from contextlib import nullcontext

import torch
from diffusers.models.attention import BasicTransformerBlock
from diffusers.models.attention_processor import Attention, AttnProcessor2_0
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from .contracts import weak_forward
from .errors import DifixContractError


def install_unet_attention(unet: nn.Module) -> None:
    """Run the self-attention of Difix with the first memory-saving implementation the card supports."""
    targets: list[Attention] = []
    for name, block in unet.named_modules():
        if not isinstance(block, BasicTransformerBlock):
            continue
        attention = block.attn1
        if not isinstance(attention, Attention) or not isinstance(attention.processor, AttnProcessor2_0):
            raise DifixContractError(f"Unexpected DiFix {name}.attn1 processor")
        if attention.inner_dim // attention.heads != 64:
            raise DifixContractError(f"Expected 64 features per DiFix {name}.attn1 head")
        targets.append(attention)
    if not targets:
        raise DifixContractError("No DiFix UNet self-attention blocks")
    for attention in targets:
        attention.forward = _preferred_backend(weak_forward(attention.forward))


def _preferred_backend[**Params](forward: Callable[Params, Tensor]) -> Callable[Params, Tensor]:
    choices = (SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, None)
    selected: tuple[SDPBackend | None, ...] = ()

    def attend(*args: Params.args, **kwargs: Params.kwargs) -> Tensor:
        nonlocal selected
        for backend in selected or choices:
            try:
                with sdpa_kernel(backend, set_priority=True) if backend is not None else nullcontext():
                    output = forward(*args, **kwargs)
            except torch.OutOfMemoryError:
                raise
            except RuntimeError:
                if selected or backend is None:
                    raise
                continue
            selected = (backend,)
            return output
        raise DifixContractError("No supported DiFix attention backend")

    return attend
