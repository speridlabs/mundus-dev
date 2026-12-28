"""One world from a prompt: ``python examples/simple.py "a quiet alpine lake at dawn, a wooden pier" lake/``."""

import sys

import mundus.progress
from mundus import MundusPipeline

prompt, folder = sys.argv[1:]
mundus.progress.show()

pipeline = MundusPipeline.from_pretrained("speridlabs/mundus-dev", variant="fast")  # or "dev"
result = pipeline(prompt, seed=7)
print(f"{len(result.world):,} splats in {result.save(folder)}")
