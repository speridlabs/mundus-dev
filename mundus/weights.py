"""Where the weights are: one repository with the files of every variant.

``fast`` reads one file, the depth model. ``dev`` reads that file and the four image models of the walk. Only the files
a variant reads are downloaded. A local copy of the repository in the same layout works in place of its id.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from mundus.errors import WeightsError
from mundus.names import REPOSITORY
from mundus.progress import LOG

DEPTH: Final = "moge-3-vitl/model.pt"
"""The depth model, the only file ``fast`` reads."""

FILL: Final = "flux-fill"
"""The text encoders, autoencoder and scheduler of the model that fills holes."""

FILL_TRANSFORMER: Final = "onereward/flux.1-fill-dev-OneRewardDynamic-transformer"
"""The transformer of the model that fills holes."""

REFINER: Final = "difix"
"""The refiner that sharpens a view on its own."""

GUIDED_REFINER: Final = "difix-ref"
"""The refiner that sharpens a view with the first panorama as its reference."""

_PIPELINE: Final = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)
_REFINER: Final = (*_PIPELINE, "unet/config.json", "unet/diffusion_pytorch_model.safetensors")
_FILL: Final = (
    *_PIPELINE,
    "text_encoder_2/config.json",
    "text_encoder_2/model.safetensors.index.json",
    "text_encoder_2/model-00001-of-00002.safetensors",
    "text_encoder_2/model-00002-of-00002.safetensors",
    "tokenizer_2/special_tokens_map.json",
    "tokenizer_2/spiece.model",
    "tokenizer_2/tokenizer.json",
    "tokenizer_2/tokenizer_config.json",
)
_TRANSFORMER: Final = (
    "config.json",
    "diffusion_pytorch_model.safetensors.index.json",
    "diffusion_pytorch_model-00001-of-00003.safetensors",
    "diffusion_pytorch_model-00002-of-00003.safetensors",
    "diffusion_pytorch_model-00003-of-00003.safetensors",
)

FILES: Final[dict[str, tuple[str, ...]]] = {
    "fast": (DEPTH,),
    "dev": (
        DEPTH,
        *(f"{FILL}/{name}" for name in _FILL),
        *(f"{FILL_TRANSFORMER}/{name}" for name in _TRANSFORMER),
        *(f"{GUIDED_REFINER}/{name}" for name in _REFINER),
        *(f"{REFINER}/{name}" for name in _REFINER),
    ),
}
"""The files each variant reads, as paths inside the repository."""

REVISION: Final[str | None] = "8198a1735ba31d3a8c12bdaf97c16f699cd8f68f"
"""The commit of `REPOSITORY` this version was tested with, loaded by default; None loads the latest."""

SHOWN: Final = 3
"""Missing files named in an error; the rest are counted."""


def locate(weights: str | Path, variant: str, revision: str | None = None) -> Path:
    """Find the files of a variant on this machine, downloading only those when given a repository id.

    Args:
        weights: A local copy of the model repository, or its id on Hugging Face.
        variant: The variant's name, a key of `FILES`.
        revision: Commit, branch or tag; None uses `REVISION`, or the latest of another repository. Ignored for a
            local copy.

    Returns:
        The folder that holds the files of `FILES`.

    Raises:
        WeightsError: A file is missing, or the repository could not be read; the message says what to do.
    """
    path = Path(weights).expanduser()
    if path.is_dir():
        return checked(path.resolve(), variant, source=str(path))
    name = str(weights)
    if name.count("/") != 1 or path.exists():
        msg = f"{name} is neither a folder nor a Hugging Face repository id"
        raise WeightsError(msg)
    revision = revision or (REVISION if name == REPOSITORY else None)
    return checked(download(name, variant, revision), variant, source=f"{name} at {revision or 'main'}")


def checked(root: Path, variant: str, *, source: str) -> Path:
    """Refuse a copy that lacks a file the variant reads, or holds it empty.

    Args:
        root: The folder of the copy.
        variant: The variant's name.
        source: How to name the copy in the message.

    Returns:
        The same folder.

    Raises:
        WeightsError: At least one file is missing or empty.
    """
    missing = [name for name in FILES[variant] if not (root / name).is_file() or not (root / name).stat().st_size]
    if missing:
        more = f" and {len(missing) - SHOWN} more" if len(missing) > SHOWN else ""
        msg = (
            f"{source} lacks {', '.join(missing[:SHOWN])}{more}, which variant {variant!r} reads: download it again "
            f"with `hf download {REPOSITORY} --local-dir <folder>`"
        )
        raise WeightsError(msg)
    LOG.info("weights: %s (%s)", source, variant)
    return root


def download(repository: str, variant: str, revision: str | None) -> Path:
    """Download the files of a variant, or find them in the Hugging Face cache.

    Args:
        repository: The repository id.
        variant: The variant's name.
        revision: Commit, branch or tag; None for the default branch.

    Returns:
        The snapshot folder.

    Raises:
        WeightsError: The files could not be fetched: access refused, no such repository or revision, no connection.
    """
    import httpx  # noqa: PLC0415  only downloads need the Hub client and its transport
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    try:
        return Path(snapshot_download(repository, revision=revision, allow_patterns=list(FILES[variant])))
    except (OSError, ValueError, httpx.HTTPError) as error:
        where = f"{repository} at {revision or 'main'}"
        msg = f"could not download {where}: {reason(repository, error)}"
        raise WeightsError(msg) from error


def reason(repository: str, error: Exception) -> str:
    """Say why a download failed and what to do about it.

    Args:
        repository: The repository id.
        error: What the Hub client raised.

    Returns:
        The rest of the sentence that starts "could not download".
    """
    from huggingface_hub.errors import (  # noqa: PLC0415  only a failed download needs them
        GatedRepoError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    page = f"https://huggingface.co/{repository}"
    if isinstance(error, GatedRepoError):
        return f"access was refused. Open {page}, accept its terms, then log in with `hf auth login`"
    if isinstance(error, RepositoryNotFoundError):
        return "it does not exist, or it is private and you are not logged in. Log in with `hf auth login`"
    if isinstance(error, RevisionNotFoundError):
        return f"there is no such revision. The revisions are listed on {page}/commits/main"
    if isinstance(error, LocalEntryNotFoundError):
        return "Hugging Face could not be reached and the files are not in the local cache. Check the connection"
    return f"{type(error).__name__}: {error}"
