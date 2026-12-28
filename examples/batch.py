"""A world for each line of a text file, with one load: ``python examples/batch.py prompts.txt worlds/``.

A folder that already holds a world is skipped, so an interrupted batch goes on where it stopped.
"""

import sys
from pathlib import Path

import mundus.progress
from mundus import MundusError, MundusPipeline

prompts, folder = Path(sys.argv[1]), Path(sys.argv[2])
mundus.progress.show()

pipeline = MundusPipeline.from_pretrained("speridlabs/mundus-dev", variant="fast")
for number, line in enumerate(prompts.read_text(encoding="utf-8").splitlines()):
    target = folder / f"{number:03d}"
    if not line.strip() or (target / "world.sog").exists():
        continue
    try:
        print(pipeline(line, seed=number).save(target))
    except MundusError as error:
        print(f"line {number}: {error}", file=sys.stderr)
