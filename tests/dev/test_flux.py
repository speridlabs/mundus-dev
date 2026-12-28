from pathlib import Path

import numpy as np
import pytest
import torch
from diffusers.pipelines.flux.pipeline_flux_fill import FluxFillPipeline
from diffusers.utils import logging as diffusers_logging
from PIL import Image
from torch import Tensor

from mundus import weights
from mundus.dev.generate import flux
from mundus.dev.generate.prompt import PromptEncoder
from mundus.dev.generate.vendor.flux_fill_cfg import encode_prompt
from mundus.dev.render.faces import CUBE_FACES, euler_rotation
from mundus.dev.render.frame import WalkFrame
from mundus.dev.render.types import RenderBundle, RenderedPanorama
from mundus.seat import Seat


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """The two folders of the fill model as they are published, with tiny random weights."""
    from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
    from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import AutoTokenizer, CLIPTextConfig, CLIPTextModel, CLIPTokenizer, T5Config, T5EncoderModel

    clip = CLIPTextConfig()
    clip.vocab_size, clip.hidden_size, clip.intermediate_size = 8, 8, 16
    clip.num_hidden_layers, clip.num_attention_heads, clip.eos_token_id = 1, 1, 1
    clip_vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1, "a</w>": 2, "b</w>": 3}
    clip_dir = tmp_path / "clip"
    clip_dir.mkdir()
    bpe = models.BPE(vocab=clip_vocab, merges=[])
    bpe.save(str(clip_dir), None)
    Tokenizer(bpe).save(str(clip_dir / "tokenizer.json"))

    t5 = T5Config()
    t5.vocab_size, t5.d_model, t5.d_kv, t5.d_ff = 8, 12, 4, 16
    t5.num_heads, t5.num_layers = 1, 1
    t5_vocab = [(token, 0.0) for token in ("<pad>", "</s>", "<unk>", "a", "b")]
    backend = Tokenizer(models.Unigram(t5_vocab, unk_id=2))
    backend.pre_tokenizer = pre_tokenizers.Metaspace()
    backend.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    t5_dir = tmp_path / "t5"
    t5_dir.mkdir()
    backend.save(str(t5_dir / "tokenizer.json"))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        whole = FluxFillPipeline(
            scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True),
            vae=AutoencoderKL(block_out_channels=(8,), norm_num_groups=4, latent_channels=4, shift_factor=0.1),
            text_encoder=CLIPTextModel(clip),
            tokenizer=CLIPTokenizer.from_pretrained(clip_dir, local_files_only=True, model_max_length=77),
            text_encoder_2=T5EncoderModel(t5),
            tokenizer_2=AutoTokenizer.from_pretrained(t5_dir, config=t5, local_files_only=True, extra_ids=0),
            transformer=FluxTransformer2DModel(
                in_channels=36,
                out_channels=16,
                num_layers=1,
                num_single_layers=1,
                attention_head_dim=8,
                num_attention_heads=1,
                joint_attention_dim=12,
                pooled_projection_dim=8,
                guidance_embeds=True,
                axes_dims_rope=(2, 2, 4),
            ),
        ).to(torch.bfloat16)
    root = tmp_path / "mundus-dev"
    whole.save_pretrained(root / weights.FILL)
    whole.transformer.save_pretrained(root / weights.FILL_TRANSFORMER)
    return root


@pytest.fixture(autouse=True)
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def inpainter(repository: Path) -> flux.FluxFillInpainter:
    return flux.FluxFillInpainter(repository)


@pytest.fixture
def encoder(repository: Path) -> PromptEncoder:
    return PromptEncoder(repository)


def test_the_parts_of_the_fill_model_are_read_apart(repository: Path, caplog):
    diffusers_logging.enable_propagation()
    state = torch.get_rng_state()
    paints, reads = flux.FluxFillInpainter(repository).pipe, PromptEncoder(repository).pipe
    diffusers_logging.disable_propagation()

    assert not caplog.records
    assert torch.equal(torch.get_rng_state(), state)  # reading them changes no result that follows
    assert {name for name, part in paints.components.items() if part is not None} == {"transformer", "vae", "scheduler"}
    assert (reads.transformer, reads.vae) == (None, None)


def test_apart_the_encoders_give_what_they_gave_in_the_whole_model(repository: Path, encoder: PromptEncoder):
    whole = FluxFillPipeline.from_pretrained(repository / weights.FILL, torch_dtype=torch.bfloat16)
    expected, found = encode_prompt(whole, "a b"), encoder("a b")
    assert found.prompt == expected.prompt
    for name in ("tokens", "pooled", "text_ids"):
        assert torch.equal(getattr(found, name), getattr(expected, name))
        assert getattr(found, name).dtype == torch.bfloat16


def test_encoders_that_are_dropped_free_their_weights_at_once(encoder: PromptEncoder):
    seat: Seat[PromptEncoder] = Seat(lambda model: model.pipe, immutable=("text_encoder", "text_encoder_2"))
    seat.activate(torch.device("cpu"), lambda: encoder)
    seat.discard(evict=True)
    parts = (encoder.pipe.text_encoder, encoder.pipe.text_encoder_2)
    assert all(weight.is_meta for part in parts for weight in part.parameters())


def test_true_cfg_steps_use_a_negative_positive_batch(inpainter: flux.FluxFillInpainter, encoder: PromptEncoder):
    image = Image.new("RGB", (16, 8), (20, 40, 60))
    mask = Image.new("RGB", image.size)
    mask.paste("white", (2, 2, 6, 6))
    pipe = inpainter.pipe
    predictions: list[Tensor] = []
    latents: list[Tensor] = []
    tokens: list[Tensor] = []
    pooled: list[Tensor] = []

    def capture(_module, _args, kwargs, output):
        latents.append(kwargs["hidden_states"][:, :, :16])
        tokens.append(kwargs["encoder_hidden_states"])
        pooled.append(kwargs["pooled_projections"])
        predictions.append(output[0])

    with pipe.transformer.register_forward_hook(capture, with_kwargs=True):
        result = inpainter.fill_working(image, mask, encoder("a"))

    assert result.shape == (3, 8, 16)
    assert not pipe.transformer.is_cache_enabled
    assert len(predictions) == 16
    with torch.no_grad():
        expected_tokens, expected_pooled, _ = encoder.pipe.encode_prompt("a", prompt_2="a")
    assert expected_tokens is not None
    assert expected_pooled is not None
    torch.testing.assert_close(tokens[0][1:], expected_tokens)
    torch.testing.assert_close(pooled[0][1:], expected_pooled)
    assert not torch.equal(tokens[0][0], tokens[0][1])
    assert not torch.equal(pooled[0][0], pooled[0][1])
    torch.testing.assert_close(latents[0][0], latents[0][1])
    negative, positive = predictions[0]
    delta = pipe.scheduler.sigmas[1] - pipe.scheduler.sigmas[0]
    torch.testing.assert_close(latents[1][0], latents[0][0] + delta * (negative + 4 * (positive - negative)))


def test_an_encoded_prompt_fills_the_same_twice(inpainter: flux.FluxFillInpainter, encoder: PromptEncoder):
    image = Image.new("RGB", (16, 8), "white")
    prompt = encoder("a")
    result = inpainter.fill_working(image, image, prompt)
    assert torch.equal(result, inpainter.fill_working(image, image, prompt))
    assert not torch.equal(result, inpainter.fill_working(image, image, encoder("b")))


def test_cache_removed_on_transformer_error(inpainter: flux.FluxFillInpainter, encoder: PromptEncoder):
    image = Image.new("RGB", (16, 8))

    prompt = encoder("a")

    def fail(_module, _args):
        raise RuntimeError("interrupted")

    with inpainter.pipe.transformer.register_forward_pre_hook(fail), pytest.raises(RuntimeError, match="interrupted"):
        inpainter.fill_working(image, image, prompt)
    assert not inpainter.pipe.transformer.is_cache_enabled


def test_panorama_composites_known_pixels_and_scales_reference_roll(
    inpainter: flux.FluxFillInpainter, encoder: PromptEncoder, monkeypatch
):
    monkeypatch.setattr(flux.constants, "FILL_WORK_WIDTH", 32)
    bundles = []
    for face in CUBE_FACES:
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = euler_rotation(face.pitch, face.yaw).numpy()
        intrinsics = np.array([[8, 0, 8], [0, 8, 8], [0, 0, 1]], dtype=np.float32)
        alpha = np.full((16, 16), float(face.name != "back"), dtype=np.float32)
        bundles.append(RenderBundle(np.zeros((16, 16, 3)), alpha, np.ones_like(alpha), pose, intrinsics))
    known = RenderedPanorama(torch.full((3, 32, 64), 0.125), torch.full((32, 64), 0.5))
    references: list[int] = []

    def refine(image: Tensor, roll: int) -> Tensor:
        references.append(roll)
        restored = image.roll(roll, dims=-1)
        torch.testing.assert_close(restored[:, 8, 16], torch.full((3,), 0.25))
        assert not torch.allclose(restored[:, 8, 0], torch.full((3,), 0.25))
        return torch.full_like(image, 0.625)

    result, masks, islands, roll = inpainter.inpaint_panorama(bundles, known, 32, refine, WalkFrame(45), encoder("a"))

    assert roll > 8
    assert references == [roll // 2]
    assert [mask.all() for mask in masks] == [False, False, True, False, False, False]
    assert not np.stack(islands).any()
    torch.testing.assert_close(result, torch.full((3, 32, 64), 0.625))


def test_a_prompt_too_long_for_the_walk_is_said(encoder: PromptEncoder, monkeypatch, caplog):
    monkeypatch.setattr(flux.constants, "FILL_PROMPT_TOKENS", 4)
    with caplog.at_level("INFO", logger="mundus"):
        encoder("a")
        encoder("a b a b a b")
    said = [record.message for record in caplog.records if record.name == "mundus"]
    assert len(said) == 1
    assert "the walk reads the first 4" in said[0]
