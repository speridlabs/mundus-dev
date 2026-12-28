"""Reading the prompt of a walk, once, with the two text encoders of the model that fills holes."""

from __future__ import annotations

from pathlib import Path

import torch
from diffusers.pipelines.flux.pipeline_flux_fill import FluxFillPipeline

from mundus import weights
from mundus.progress import LOG, only_errors

from . import constants
from .vendor.flux_fill_cfg import PromptEmbeds, encode_prompt


class PromptEncoder:
    """The text encoders of the fill model, apart from it.

    They take some 10 GB and are needed for a moment. Apart, a card needs room for them or for the model that fills,
    never for both at once.
    """

    def __init__(self, root: Path) -> None:
        self.pipe = _load_encoders(root)

    def __call__(self, prompt: str) -> PromptEmbeds:
        """Encode a prompt, with the negative prompt of the walk.

        Args:
            prompt: What the place is.

        Returns:
            What the fill model reads, in host memory.
        """
        _say_what_is_read(self.pipe, prompt)
        # The shorter text encoder reads 77 tokens of any prompt by design; the library warns with the whole prompt.
        with only_errors("diffusers.pipelines.flux.pipeline_flux_fill"):
            return encode_prompt(self.pipe, prompt).to(torch.device("cpu"))


def _say_what_is_read(pipe: FluxFillPipeline, prompt: str) -> None:
    """Log how much of a prompt is read when it is longer than the longer text encoder takes."""
    tokens = len(pipe.tokenizer_2(prompt, truncation=False, verbose=False).input_ids)
    if tokens > constants.FILL_PROMPT_TOKENS:
        LOG.info("the prompt has %d tokens and the walk reads the first %d", tokens, constants.FILL_PROMPT_TOKENS)


def _load_encoders(root: Path) -> FluxFillPipeline:
    """Read the encoders and their tokenizers as a pipeline without the parts that paint."""
    return FluxFillPipeline.from_pretrained(
        (root / weights.FILL).resolve(strict=True),
        transformer=None,
        vae=None,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
