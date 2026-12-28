"""How Difix sees a panorama: edges that meet, and a picture that attends to its reference."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from functools import partial
from weakref import ref

import torch.nn.functional as F
from diffusers.models.attention import BasicTransformerBlock
from diffusers.models.downsampling import Downsample2D
from torch import Tensor, nn

from ..highres.errors import DifixContractError

_YAW_ATTRIBUTE = "_circular_yaw"


def pair_attention(unet: nn.Module) -> None:
    """Let a picture and its reference share self-attention."""
    for block in unet.modules():
        if isinstance(block, BasicTransformerBlock):
            block.norm1.register_forward_pre_hook(_join_views)
            block.attn1.register_forward_hook(_split_views)


class YawPadding:
    """Pads convolutions around the panorama, so that its left and right edges meet."""

    def __init__(self, model: nn.Module) -> None:
        self.enabled = True
        for layer in model.modules():
            if isinstance(layer, nn.Conv2d) and layer.padding != (0, 0):
                setattr(layer, _YAW_ATTRIBUTE, self)
                layer.forward = partial(self._convolve, ref(layer))
            elif isinstance(layer, Downsample2D) and layer.use_conv and layer.padding == 0:
                layer.conv.register_forward_pre_hook(self._wrap_right)

    def __bool__(self) -> bool:
        return self.enabled

    @contextmanager
    def perspective(self) -> Generator[None]:
        """Pad with zeros inside this block, for perspective views."""
        previous = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = previous

    def _convolve(self, source: ref[nn.Conv2d], value: Tensor) -> Tensor:
        layer = source()
        if layer is None:
            raise DifixContractError("DiFix convolution was released")
        if not self.enabled:
            return nn.Conv2d.forward(layer, value)
        if isinstance(layer.padding, str):
            raise DifixContractError("DiFix requires numeric convolution padding")
        height, width = layer.padding
        sample = F.pad(value, (width, width, 0, 0), mode="circular") if width else value
        if height:
            sample = F.pad(sample, (0, 0, height, height))
        return F.conv2d(sample, layer.weight, layer.bias, layer.stride, 0, layer.dilation, layer.groups)

    def _wrap_right(self, _module: nn.Module, inputs: tuple[Tensor]) -> None:
        if self.enabled:
            padded = inputs[0]
            padded[..., -1].copy_(padded[..., 0])


def _join_views(_module: nn.Module, inputs: tuple[Tensor]) -> Tensor:
    batch, tokens, channels = inputs[0].shape
    return inputs[0].reshape(batch // 2, 2 * tokens, channels)


def _split_views(_module: nn.Module, _inputs: tuple[Tensor], output: Tensor) -> Tensor:
    batch, tokens, channels = output.shape
    return output.reshape(2 * batch, tokens // 2, channels)
