from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch import Tensor, nn

from mundus.dev.generate.difix import DifixRefiner

pytest.importorskip("diffusers")
pytest.importorskip("peft")


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_models():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(314).get_state())
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def refiner(monkeypatch, request) -> DifixRefiner:
    from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
    from transformers import CLIPTextConfig, CLIPTextModel

    from mundus.dev.generate.difix_models import pipeline
    from mundus.dev.generate.difix_models.vae import DifixVAE

    guided = request.param

    def load(snapshot: Path, *, reference: bool) -> pipeline.DifixPipeline:
        assert snapshot == Path("local") / ("difix-ref" if guided else "difix")
        vae = DifixVAE(block_out_channels=(4, 8, 16, 16), norm_num_groups=4)
        unet = UNet2DConditionModel(
            block_out_channels=(8,),
            layers_per_block=1,
            norm_num_groups=4,
            down_block_types=("CrossAttnDownBlock2D",),
            up_block_types=("CrossAttnUpBlock2D",),
            cross_attention_dim=12,
            attention_head_dim=2,
        )
        config = CLIPTextConfig()
        config.vocab_size, config.hidden_size, config.intermediate_size = 20, 12, 24
        config.num_hidden_layers, config.num_attention_heads = 1, 2
        text = CLIPTextModel(config)
        return pipeline.DifixPipeline(
            vae,
            unet,
            DDPMScheduler(clip_sample=False),
            text,
            torch.tensor([[2, 4, 5]]),
            reference=reference,
        ).to("cpu")

    monkeypatch.setattr(pipeline, "load_pipeline", load)
    return DifixRefiner(Path("local"), timestep=99, reference=guided)


@pytest.mark.parametrize("refiner", [True, False], indirect=True)
def test_batch_preserves_per_image_seed_and_reference(refiner: DifixRefiner):
    images = torch.rand(2, 3, 16, 32)
    refs = torch.rand_like(images) if refiner.reference else None

    def one(index: int, seed: int, ref: int | None = None) -> Tensor:
        guide = None if refs is None else refs[index if ref is None else ref][None]
        return refiner.pipe(images[index][None], guide, refiner.timestep, seed)[0].float()

    results = refiner.refine_batch(images, refs, 32, 16, [81, 82])

    torch.testing.assert_close(results, torch.stack([one(0, 81), one(1, 82)]))
    assert results.shape == images.shape
    assert bool(((results >= 0) & (results <= 1)).all())
    assert not torch.equal(results[0], one(0, 82))
    if refs is not None:
        assert not torch.equal(results[0], one(0, 81, ref=1))


@pytest.mark.parametrize("refiner", [False], indirect=True)
def test_a_perspective_view_is_refined_alone(refiner: DifixRefiner):
    image = torch.rand(1, 3, 16, 32)
    with refiner.perspective():
        view = refiner.refine_view(image, 81)
        torch.testing.assert_close(view, refiner.pipe(image, None, 99, 81)[0].float())
    assert not torch.equal(view, refiner.refine_view(image, 81))


@pytest.mark.parametrize("refiner", [True], indirect=True)
def test_decoder_failure_releases_skips_and_restores_panorama(refiner: DifixRefiner):
    vae = refiner.pipe.vae
    image = torch.rand(1, 3, 16, 32)

    def fail(_module: nn.Module, inputs: tuple[Tensor]) -> None:
        assert inputs[0].shape[0] == 1
        raise RuntimeError("decoder failure")

    with (
        vae.decoder.skip_conv_1.register_forward_pre_hook(fail),
        pytest.raises(RuntimeError, match="decoder failure"),
        refiner.perspective(),
    ):
        refiner.refine_batch(image, image, 32, 16, [81])
    assert vae.encoder.current_down_blocks is None
    assert vae.decoder.incoming_skip_acts is None
    assert refiner.pipe.yaw.enabled


@pytest.mark.parametrize("refiner", [False], indirect=True)
def test_a_failed_wide_setup_leaves_the_pipeline_clean(refiner: DifixRefiner, monkeypatch):
    from mundus.dev.generate.highres import difix_highres
    from mundus.dev.generate.highres.bands.decoder import BandedDecoder
    from mundus.dev.generate.highres.errors import DifixContractError

    decoder = refiner.pipe.vae.decoder
    install = Mock(side_effect=[DifixContractError("attention setup failed"), None])
    monkeypatch.setattr(difix_highres, "install_unet_attention", install)
    with pytest.raises(DifixContractError, match="attention setup failed"):
        refiner._configure_resolution(4096, 2048)
    assert not isinstance(decoder.forward, BandedDecoder)

    refiner._configure_resolution(4096, 2048)

    assert isinstance(decoder.forward, BandedDecoder)
    with pytest.raises(DifixContractError, match="Cannot change"):
        refiner._configure_resolution(3200, 1600)


def test_only_guided_self_attention_shares_tokens():
    from diffusers.models.attention import BasicTransformerBlock

    from mundus.dev.generate.difix_models.spatial import pair_attention

    block = BasicTransformerBlock(8, 2, 4, cross_attention_dim=12)
    hidden = torch.randn(4, 6, 8)
    text = torch.randn(4, 5, 12)
    assert block.attn2 is not None
    assert block.norm2 is not None
    assert block.norm3 is not None
    joint = hidden.reshape(2, 12, 8)
    attended = (joint + block.attn1(block.norm1(joint))).reshape_as(hidden)
    conditioned = attended + block.attn2(block.norm2(attended), encoder_hidden_states=text)
    expected = conditioned + block.ff(block.norm3(conditioned))
    pair_attention(block)
    torch.testing.assert_close(block(hidden, encoder_hidden_states=text), expected)


def test_yaw_padding_wraps_longitude_only_including_stride_two():
    from diffusers.models.downsampling import Downsample2D

    from mundus.dev.generate.difix_models.spatial import YawPadding

    regular = nn.Conv2d(1, 1, 3, padding=1, bias=False)
    down = Downsample2D(1, use_conv=True, padding=0, bias=False)
    assert isinstance(down.conv, nn.Conv2d)
    nn.init.ones_(regular.weight)
    nn.init.ones_(down.conv.weight)
    yaw = YawPadding(nn.ModuleList([regular, down]))
    image = torch.zeros(1, 1, 4, 8)
    image[..., 0, 0] = 1
    for layer in (regular, down):
        assert layer(image)[0, 0, 0, -1] == 1
        assert layer(image)[0, 0, -1, 0] == 0
        with yaw.perspective():
            assert layer(image)[0, 0, 0, -1] == 0
        assert layer(image)[0, 0, 0, -1] == 1


def test_vae_skip_uses_trained_adapter_weights():
    from mundus.dev.generate.difix_models.vae import DifixVAE

    vae = DifixVAE(block_out_channels=(4, 8, 16, 16), norm_num_groups=4)
    weights = vae.state_dict()
    weights["decoder.skip_conv_1.base_layer.weight"].zero_()
    weights["decoder.skip_conv_1.lora_A.vae_skip.weight"].fill_(1)
    weights["decoder.skip_conv_1.lora_B.vae_skip.weight"].fill_(1)
    projected = vae.decoder.skip_conv_1(torch.ones(1, 16, 1, 1))
    torch.testing.assert_close(projected, torch.full_like(projected, 128))


def test_a_saved_autoencoder_is_read_without_noise_and_other_settings_are_refused(tmp_path: Path, caplog):
    from diffusers.utils import logging as diffusers_logging

    from mundus.dev.generate.difix_models import pipeline
    from mundus.dev.generate.difix_models.vae import DifixVAE
    from mundus.dev.generate.highres.errors import DifixContractError
    from mundus.progress import only_errors

    diffusers_logging.enable_propagation()
    DifixVAE(block_out_channels=(4, 8, 16, 16), norm_num_groups=4).save_config(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**config, **pipeline.PUBLISHED}))
    pipeline.check_autoencoder(tmp_path)
    with only_errors("diffusers.configuration_utils"):
        DifixVAE.from_config(DifixVAE.load_config(tmp_path))
    assert not caplog.records
    diffusers_logging.disable_propagation()

    (tmp_path / "config.json").write_text(json.dumps({**config, "gamma": 0.5}))
    with pytest.raises(DifixContractError, match="other settings: gamma"):
        pipeline.check_autoencoder(tmp_path)
