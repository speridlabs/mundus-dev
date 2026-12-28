from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import ref

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from mundus.dev.generate.highres import difix_highres
from mundus.dev.generate.highres.bands.decoder import BandedDecoder
from mundus.dev.generate.highres.bands.geometry import build_band_plan
from mundus.dev.generate.highres.bands.groupnorm import normalize_bands
from mundus.dev.generate.highres.difix_highres import HIGHRES_WIDTH, install_for_size
from mundus.dev.generate.highres.erp_resampler import downsample_erp, upsample_erp_bicubic
from mundus.dev.generate.highres.errors import DifixContractError, InvalidDifixInputError

if TYPE_CHECKING:
    from mundus.dev.generate.difix_models.vae import DifixVAE


def test_downsample_weights_by_spherical_area():
    image = np.zeros((4, 8), dtype=np.float32)
    image[0] = 1
    result = downsample_erp(image, (2, 4), transfer="encoded")
    np.testing.assert_allclose(result[0], 1 - np.sqrt(0.5))
    np.testing.assert_array_equal(result[1], 0)


def test_linear_srgb_resampling_premultiplies_coverage_and_leaves_holes_black():
    image = np.tile(np.array([1, 0, 0, 1, 1, 1], dtype=np.float32), (3, 1))
    coverage = np.tile(np.array([1, 1, 0, 1, 0, 0], dtype=np.float32), (3, 1))[..., None]
    rgb, support = downsample_erp(image, (1, 3), transfer="linear_srgb", coverage=coverage)
    np.testing.assert_allclose(rgb, [[0.73535698, 1, 0]], atol=1e-6)
    np.testing.assert_allclose(support, [[[1], [0.5], [0]]])


def test_bicubic_wraps_longitude_and_reflects_the_pole_half_a_turn_away():
    image = torch.zeros(1, 4, 8)
    image[:, 0, 0] = 1
    poles = upsample_erp_bicubic(image, (8, 8), transfer="encoded")
    seam = upsample_erp_bicubic(image[None], (4, 16), transfer="encoded")
    assert poles[0, 0, 4].item() == pytest.approx(0.26171875, abs=1e-6)
    assert seam[0, 0, 0, -1].item() == pytest.approx(0.26171875, abs=1e-6)
    assert not poles[0, -1].any()


def test_nonstandard_erp_sizes_respect_the_longitude_grid():
    image = np.array([[0, 0, 1, 0, 0]], dtype=np.float32)
    result = downsample_erp(image, (1, 2), transfer="encoded")
    np.testing.assert_allclose(result, [[0.2, 0.2]])
    with pytest.raises(InvalidDifixInputError, match="even"):
        upsample_erp_bicubic(torch.ones(1, 3, 5), (4, 8), transfer="linear_srgb")


def test_groupnorm_counts_partial_cores_once_and_applies_statistics_to_the_halos():
    plan = build_band_plan(22, 10, output_tile=16, output_core=8)
    image = torch.linspace(-1, 2, 8 * 22 * 10).reshape(1, 8, 22, 10)
    tiles = [spec.output.crop(image) for spec in plan.bands]
    norm = nn.GroupNorm(4, 8)
    normalized = list(normalize_bands(tiles, plan, norm))
    expected = norm(image)
    for spec, result in zip(plan.bands, normalized, strict=True):
        torch.testing.assert_close(result, spec.output.crop(expected))
    torch.testing.assert_close(plan.stitch(normalized), expected)


@dataclass(frozen=True, slots=True)
class _Pipeline:
    vae: DifixVAE
    unet: nn.Module


@dataclass(frozen=True, slots=True)
class _Refiner:
    pipe: _Pipeline


@pytest.fixture
def refiner(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    from mundus.dev.generate.difix_models.spatial import YawPadding
    from mundus.dev.generate.difix_models.vae import DifixVAE

    monkeypatch.setattr(difix_highres, "install_unet_attention", lambda unet: None)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.set_rng_state(torch.Generator().manual_seed(7).get_state())
            vae = DifixVAE(block_out_channels=(4, 8, 16, 16), norm_num_groups=4, layers_per_block=2).eval()
            YawPadding(vae)
            for name, parameter in vae.named_parameters():
                if "lora_B" in name:
                    parameter.normal_(0, 0.01)
            yield _Refiner(_Pipeline(vae, nn.Identity()))
    finally:
        torch.set_num_threads(threads)


def _roundtrip(vae: DifixVAE, sample: Tensor) -> tuple[Tensor, Tensor]:
    latent = vae.encode(sample).mode()
    skips = vae.encoder.current_down_blocks
    assert skips is not None
    vae.decoder.incoming_skip_acts = [skip[:1] for skip in skips]
    vae.encoder.current_down_blocks = None
    return latent, vae.decode(latent[:1])


def test_banded_decoder_gives_the_same_picture(refiner: _Refiner):
    vae = refiner.pipe.vae
    sample = torch.randn(1, 3, 1600, 64)
    expected = _roundtrip(vae, sample)

    install_for_size(refiner, HIGHRES_WIDTH)

    actual = _roundtrip(vae, sample)
    assert isinstance(vae.decoder.forward, BandedDecoder)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)
    assert vae.decoder.incoming_skip_acts is None
    with pytest.raises(DifixContractError, match="already set"):
        install_for_size(refiner, HIGHRES_WIDTH)


def test_narrower_panoramas_keep_the_stock_decoder(refiner: _Refiner):
    install_for_size(refiner, 3200)
    assert not isinstance(refiner.pipe.vae.decoder.forward, BandedDecoder)


def test_the_banded_decoder_releases_the_vae_when_its_owner_drops_it(refiner: _Refiner):
    vae = refiner.pipe.vae
    decoder = ref(vae.decoder)
    install_for_size(refiner, HIGHRES_WIDTH)
    del vae.decoder
    assert decoder() is None
