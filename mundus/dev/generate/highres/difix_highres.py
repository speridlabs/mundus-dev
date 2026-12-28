"""Preparing Difix for a panorama 4096 pixels wide."""

from weakref import ref

from .attention import install_unet_attention
from .bands.decoder import BandedDecoder
from .contracts import Refiner, up_blocks
from .errors import DifixContractError

HIGHRES_WIDTH = 4096


def install_for_size(refiner: Refiner, width: int, *, banded: bool = False) -> None:
    """Replace the decoder by the banded one, and choose the attention, from `HIGHRES_WIDTH` on, or when `banded`.

    Every check comes before the first change, so a refused network is left as it was.
    """
    if width < HIGHRES_WIDTH and not banded:
        return
    vae = refiner.pipe.vae
    decoder = vae.decoder
    if isinstance(decoder.forward, BandedDecoder):
        raise DifixContractError("DiFix high-resolution hooks already set")
    if getattr(vae, "use_slicing", False) or getattr(vae, "use_tiling", False):
        raise DifixContractError("Stock VAE slicing and tiling must remain disabled")
    blocks = up_blocks(decoder)
    install_unet_attention(refiner.pipe.unet)
    decoder.forward = BandedDecoder(ref(decoder), blocks)
