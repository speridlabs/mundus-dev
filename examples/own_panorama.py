"""A world from a panorama of your own: ``python examples/own_panorama.py room.png "a stone courtyard at dusk" room/``.

The panorama is a full 360-degree one, twice as wide as it is high and at least 2048 x 1024 pixels. It is worked at its
own size, up to 4096 x 2048, and iris-360 is not even downloaded.
"""

import sys

import mundus.progress
from mundus import MundusPipeline

panorama, prompt, folder = sys.argv[1:]
mundus.progress.show()

pipeline = MundusPipeline.from_pretrained("speridlabs/mundus-dev", variant="dev")
result = pipeline(panorama=panorama, prompt=prompt, iterations=4)  # at most 4 camera moves instead of 8
result.save(folder, formats=("sog", "ply"))
