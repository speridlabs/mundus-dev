"""Make worlds from the command line: ``python -m mundus.sample --prompt "..." --variant fast --out lake/``.

Each seed writes a folder with ``panorama.png`` and ``world.sog`` (``--format`` adds or chooses ``world.ply``), and its
path is printed on stdout. What happens meanwhile goes to stderr; ``--quiet`` keeps only warnings and errors.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mundus.names import DEFAULT_VARIANT, IDENTIFIER, IRIS_REPOSITORY, REPOSITORY, VARIANTS

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

FORMATS: Final = {"sog": ("sog",), "ply": ("ply",), "both": ("sog", "ply")}
"""The files each choice of ``--format`` writes."""

INTERRUPTED: Final = 130
"""The exit status of a run stopped with Ctrl-C, as a shell reports one."""


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command.

    Args:
        argv: Command-line arguments without the program name; None reads ``sys.argv``.

    Returns:
        The exit status: 0 on success, 1 when the request, the weights or the card are refused, 130 when interrupted,
        with one line on stderr instead of a traceback.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.prompt.strip() and not args.image and args.panorama is None:
        parser.error("give --prompt, --image or --panorama")
    if len(set(args.seed)) < len(args.seed):
        parser.error("--seed: give each seed once")
    if args.panorama is not None and len(args.seed) > 1:
        parser.error("--seed is the seed of the panorama: with --panorama, more than one gives the same world again")
    from mundus.errors import MundusError  # noqa: PLC0415  after the arguments are valid
    from mundus.progress import show  # noqa: PLC0415

    show(quiet=args.quiet)
    try:
        for folder in run(args):
            print(folder)
    except MundusError as error:
        print(f"{IDENTIFIER}.sample: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(f"{IDENTIFIER}.sample: interrupted", file=sys.stderr)
        return INTERRUPTED
    return 0


def run(args: argparse.Namespace) -> Iterator[Path]:
    """Check the request, load the variant and write one world per seed.

    Everything that can be refused without weights is refused before they are downloaded. The panorama is written as
    soon as it is made, so it is there even if the world cannot be built.

    Args:
        args: Parsed arguments of `build_parser`.

    Yields:
        The folder of each world, once it is written.
    """
    from mundus.model import MODELS  # noqa: PLC0415  loads PyTorch
    from mundus.pipeline import MundusPipeline  # noqa: PLC0415
    from mundus.request import Request  # noqa: PLC0415
    from mundus.result import PANORAMA_FILE  # noqa: PLC0415

    options = {"resolution": args.resolution, "iterations": args.iterations}
    request = Request.of(args.prompt, args.image or None, args.panorama)
    request.check_for(MODELS[args.variant], **options)
    pipeline = MundusPipeline.from_pretrained(
        args.weights, variant=args.variant, device=args.device, iris_repository=args.iris_weights
    )
    enhance = False if args.no_enhance else None
    for seed in args.seed:
        folder = args.out / str(seed) if len(args.seed) > 1 else args.out
        panorama, prompt = request.panorama, request.prompt
        if panorama is None:
            panorama = pipeline.panorama(prompt, images=request.images, seed=seed, enhance=enhance)
            prompt = panorama.prompt
            for note in panorama.notes:
                print(f"note: {note}", file=sys.stderr)
            print(f"panorama: {panorama.save(folder / PANORAMA_FILE)}", file=sys.stderr)
        yield pipeline(prompt, panorama=panorama, **options).save(folder, formats=FORMATS[args.format])


def card(value: str) -> str:
    """Read ``--device``: ``auto``, ``cuda`` or ``cuda:N``."""
    if not re.fullmatch(r"auto|cuda(:\d+)?", value):
        msg = f"it is auto, cuda or cuda:N, not {value}"
        raise argparse.ArgumentTypeError(msg)
    return value


def width(value: str) -> str | int:
    """Read a working width: a number of pixels, or a name such as ``2k``."""
    return int(value) if value.isdigit() else value


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of the command."""
    parser = argparse.ArgumentParser(
        prog=f"python -m {IDENTIFIER}.sample",
        description="Turn a prompt, photographs of a place or a 360-degree panorama into a 3D world.",
    )
    parser.add_argument("--prompt", default="", help="what the place is: its things, their materials, its light")
    parser.add_argument(
        "--image", action="append", default=[], type=Path, help="a photograph of the place; repeat for up to 4"
    )
    parser.add_argument(
        "--panorama", type=Path, help="your own 2:1 panorama, at least 2048 x 1024, in place of the first step"
    )
    variants = "; ".join(f"{item.name}: {item.summary}" for item in VARIANTS.values())
    parser.add_argument("--variant", choices=list(VARIANTS), default=DEFAULT_VARIANT, help=variants)
    parser.add_argument("--seed", type=int, nargs="+", default=[0], help="seed of the panorama; one world per seed")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("world"),
        help="the folder to write (default: world/); with several seeds, a folder inside it for each: world/7/",
    )
    parser.add_argument(
        "--format",
        choices=list(FORMATS),
        default="sog",
        help="sog: the light file, for the web (default); ply: every splat uncompressed; both",
    )
    parser.add_argument(
        "--no-enhance", action="store_true", help="send the prompt to iris-360 as typed, without rewriting it first"
    )
    parser.add_argument(
        "--resolution", type=width, help="the most the panorama is worked at: 2k, 4k or a width; it is never enlarged"
    )
    parser.add_argument("--iterations", type=int, help="the most camera moves of the walk, dev only (default: 8)")
    parser.add_argument("--weights", default=REPOSITORY, help="a Hugging Face repository or a local copy of it")
    parser.add_argument("--iris-weights", default=IRIS_REPOSITORY, help="the same, for iris-360")
    parser.add_argument(
        "--device", type=card, default="auto", help="auto (default: each model when it is needed), cuda or cuda:N"
    )
    parser.add_argument("--quiet", action="store_true", help="print only warnings and errors on stderr")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
