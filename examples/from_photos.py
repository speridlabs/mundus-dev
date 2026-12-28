"""One world from up to four photographs of a place: ``python examples/from_photos.py room/ front.jpg left.jpg``.

The first photograph goes straight ahead. What the photographs do not show is made up, so the world is not a record of
the real place. Words help: pass them with the photographs, as in the last lines.
"""

import sys

import mundus.progress
from mundus import MundusPipeline

folder, *photographs = sys.argv[1:]
mundus.progress.show()

pipeline = MundusPipeline.from_pretrained("speridlabs/mundus-dev", variant="dev")
pipeline(images=photographs, seed=7).save(folder)

words = "a living room with a wooden floor, white walls and a large window, in soft daylight"
pipeline(words, images=photographs, seed=7).save(f"{folder.rstrip('/')}-with-words")
