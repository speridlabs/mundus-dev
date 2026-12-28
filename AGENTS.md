# AGENTS.md

Guidance for coding agents and developers that use this package in another project, or change it here. The README is the
short introduction; this file holds the whole API, the memory behaviour, the limits and the rules.

## What it is

`mundus` turns a prompt, up to four photographs or a 360-degree panorama into a 3D world of Gaussian splats: a cloud of
coloured, half-transparent ellipsoids that a viewer draws fast enough to walk through. It runs two steps, one after the
other, on one NVIDIA card:

1. **The panorama.** [iris-360](https://github.com/speridlabs/iris-360) makes a 3200 x 1600 panorama. A panorama of your
   own takes the place of this step.
2. **The world.** Orb, with the MoGe-3 depth model, reads how far everything is. Then the variants part:
   - `fast` lays the surfaces out as two million splats. It takes seconds and adds nothing: what the centre of the
     panorama does not see stays empty.
   - `dev` fits splats to the panorama and then walks. Each camera move shows places the panorama did not see; an image
     model (FLUX.1 Fill with the OneReward transformer) paints them from the prompt, a refiner (Difix) sharpens them, and
     the splats are fitted again. After the last move it adds refined views along the path and dim splats behind the
     edges of things, and drops the few splats that are too large for their distance: seen from the side, they are a
     haze. It takes minutes.

`dev` uses iris-360 `dev` and `fast` uses iris-360 `fast`. The terms are in `LICENSE.md`; the copyright notices of
third-party source code are in `mundus/dev/generate/NOTICE`, with the texts of their licences beside it.

## Adding it to another project

Install with [uv](https://docs.astral.sh/uv/). `pip install` does not work: iris-360 asks for PyTorch 2.13 and the
published fornax only runs on 2.11, so one of the two has to be overridden, and uv reads overrides only from the project
that is installed, not from its dependencies. This is a whole `pyproject.toml`; in a project that has one, copy the lines it lacks:

```toml
[project]
name = "my-project"
version = "0.1.0"
requires-python = ">=3.12,<3.13"
dependencies = ["mundus-dev", "torch", "torchvision"]

[tool.uv]
environments = ["sys_platform == 'linux' and platform_machine == 'x86_64'"]
override-dependencies = ["torch==2.11.0", "torchvision==0.26.0"]

[tool.uv.sources]
mundus-dev = { git = "https://github.com/speridlabs/mundus-dev.git" }  # add rev = "<commit>" to stay on one version
torch = { index = "pytorch-cu130" }
torchvision = { index = "pytorch-cu130" }

[[tool.uv.index]]
name = "pytorch-cu130"
url = "https://download.pytorch.org/whl/cu130"
explicit = true
```

It needs Linux on x86-64, Python 3.12, an NVIDIA card with a driver for CUDA 13, `git` for the install and a C compiler
(`gcc`) at run time: some kernels are compiled the first time they run.

## Using it

```python
from mundus import MundusPipeline

pipeline = MundusPipeline.from_pretrained("speridlabs/mundus-dev", variant="dev")  # or "fast"
result = pipeline("a quiet alpine lake at dawn, a wooden pier", seed=7)
result = pipeline(images=["front.jpg", "left.jpg"], seed=7)
result = pipeline(panorama="room.png", prompt="a stone courtyard with arched walkways")
result.save("lake/")  # panorama.png and world.sog
```

- **Give one thing to start from**: a prompt, photographs, a prompt with photographs, or a panorama. A panorama and
  photographs together are refused. Every request is checked before a model is read: photographs and panoramas are paths
  (`~` works), PIL images or arrays, and at most four photographs.
- **The prompt.** iris-360 rewrites a prompt that comes alone before it makes the panorama, and leaves a prompt with
  photographs as typed; `enhance=False` never rewrites, `enhance=True` always does. `dev` completes the scene from the
  same words iris-360 received (`result.panorama.prompt`). With photographs alone that is iris-360's own neutral text.
  With a panorama of your own, `dev` needs a prompt and `fast` does not read it.
- **Long prompts in `dev`.** The model that paints reads the first 512 tokens with one text encoder (T5) and the first 77
  with the other (CLIP), so what the place is should come first. A rewritten prompt has some 380 T5 tokens. When a prompt
  is longer than 512, a log line says so.
- **The steps can run one by one.** `panorama = pipeline.panorama("a lake", seed=7)`, then
  `pipeline(panorama=panorama, prompt=panorama.prompt)`. The panorama is held in 8 bits, so a saved one gives the same
  world as the one in memory.
- `seed` is the seed of the panorama. The same seed gives the same place on the same model of card; on another one a
  prompt may be rewritten in other words and give another place. To carry a place over, pass its panorama. The seeds of
  the world are fixed. Whether two runs of `dev` on the same panorama are
  equal bit by bit has not been measured.
- `resolution` (`"2k"`, `"4k"` or an even width) is the most the panorama is worked at. **Nothing is ever enlarged**: a
  panorama narrower than it is worked at its own size. Without it, the limit is 4096 x 2048. In `fast` it limits the
  shapes; the colours always come from the panorama at up to 4096 x 2048.
- `iterations` is the most camera moves of `dev`, 8 by default. The walk ends earlier when there is nowhere left to go.
  Fewer moves are faster and complete less.
- **Writing.** `result.save("lake/")` writes `panorama.png` and `world.sog`; `formats=("sog", "ply")` adds
  `world.ply`. `result.world.save("lake.sog")` or `.ply` writes the world alone. SOG is the light file, compressed for the
  web; PLY keeps every number as it is. `gaussians=1_000_000` merges splats down to that number while writing.
  A world of `dev` holds no splat larger than a fifth of its distance from the origin (`World.size_limit`), and a
  merge keeps it so.
  `result.world.save_lod("lake/")` writes levels of detail for viewers that stream them.
- **In a viewer**, start at the origin. +X is right, +Y down and +Z ahead, in metres; for a viewer where +Y is up, turn the
  world 180 degrees around X.
- Every refusal derives from `mundus.MundusError` and says what to change: `InvalidRequestError` (with
  `InvalidPanoramaError` and `PanoramaTooSmallError`), `WeightsError`, `CardError` and `ReconstructionError` (with
  `NoSurfaceError`). A service returns the first as a 400 instead of trying again.
- **A panorama is never lost.** When the second step fails, whatever the reason, the error carries the panorama that was
  already made: `error.panorama.save("lake.png")`, and later
  `pipeline(panorama=error.panorama, prompt=error.panorama.prompt)`.
- From a shell: `python -m mundus.sample --help`. It saves the panorama as soon as it is made, and several seeds write a
  folder each: `lake/7/`, `lake/8/`. `examples/` has a world from a prompt, from photographs, from your own
  panorama, and a batch.
- Each phase is a line of the `mundus` logger. A terminal shows them unless the application configured logging;
  `MUNDUS_QUIET=1` or `mundus.progress.show(quiet=True)` keeps both steps to warnings.

## Where the models live

| `device` | What it does |
|---|---|
| `"auto"` (default) | Reads each model when a request first needs it, and places iris-360 as it fits the card. Someone who only brings panoramas never downloads iris-360. |
| `"cuda"`, `"cuda:N"` | Reads everything onto that card now. |
| `"cpu"` | Reads everything into host memory, on a machine that has a card. No world is built there: move the pipeline once with `pipeline.to("cuda")`. With the automatic placement `to("cuda")` changes nothing. |

- **Turns.** The panorama and the world never run at the same time. Before each step the pipeline compares what the step
  takes at its peak with what the other models hold; only when they do not fit together, the ones that wait move to host
  memory. When host memory has no room they are dropped and read again. A log line says who leaves.
- **Inside `dev`** the image models follow the same rule. With 56 GiB free they all stay on the card. Below that they take
  turns: first the two text encoders of the model that fills holes, which read the prompt and are dropped, then the
  others, one at a time. The encoded prompt is kept until another one comes, so the same prompt again costs nothing.
- **`dev` needs 21 GiB free**, which a card of 24 GB has when little else uses it. The size of the card is checked before
  the download, and what is free on it before the panorama is made.
- **Below 29 GiB free** three things change, and none of them shows in the world:
  - 10 of the 22 GiB of the model that fills holes stay in host memory. Each of its single-stream blocks visits the card
    while it computes (`dev/runtime/visits.py`). The painted pixels are the same, bit by bit.
  - Panoramas between 2048 and 4096 pixels wide are refined in bands, as those of 4096 always are. The picture differs
    from the one refined whole by rounding: 0.0003 of the range on average.
  - PyTorch's `expandable_segments` is turned on for the whole process.
- **Two variants at once**: `dev = MundusPipeline.from_pretrained(..., variant="dev", share=fast)` holds one depth model
  for both, and one text encoder and autoencoder of iris-360. They know about each other's memory, and `to` moves both.
  Where the card cannot hold two variants of iris-360, one is read in place of the other. The second one takes `device`
  and the iris-360 options of the first; other values are refused.
- **Keep the pipeline loaded.** A service loads it once and runs one request at a time: requests to `dev` and `fast` in
  one process wait for each other.
- Host memory: `dev` keeps there the weights that step aside, up to 46 GiB at 4096 x 2048, and when there is no room it reads
  them from disk again. iris-360 gives way first: unless both fit in host memory it is dropped after the panorama, and
  read again at the next request, which takes seconds; a walk that reads from disk takes many minutes more. Told that the machine had 32 GiB, it took 23 GiB for a panorama of 2048 x 1024 and 29 GiB for one of
  4096 x 2048, files mapped from disk left out. It has not been run on a machine with that little.

## Measurements

Seconds of the second step alone, from a 4096 x 2048 panorama, with the weights loaded, on an H100 with 80 GB. Five scenes,
one run each, median and range; memory is the most PyTorch reserved. Measured before this package was made from the same
code.

| Variant | Seconds | Memory |
|---|---|---|
| `fast` | 4.9 (4.6 to 5.3) | 14.8 GiB |
| `dev` | 270 (159 to 337) | 65.4 GiB |

`dev` on an RTX 4090 with 24 GB (23.5 GiB, PCIe 4.0 x16) and 251 GB of host memory. From a panorama, reading the weights
from disk included; one run each. Memory is the most PyTorch reserved.

| Panorama | Camera moves | Time | Memory |
|---|---|---|---|
| 2048 x 1024, a room | 4 | 6 min 1 s | 19.0 GiB |
| 4096 x 2048, a courtyard | 6 | 10 min 0 s | 22.3 GiB |
| 3840 x 1920, a forest | 8 | 12 min 28 s | 20.3 GiB |

The two steps that did not fit before, alone, in GiB allocated at the peak:

| Step | Before | Now |
|---|---|---|
| Fill a hole, 2048 x 1024 | 27.7 | 17.7 |
| Refine a panorama, 4096 x 2048 | 22.6 | 16.8 |
| Refine a panorama, 3840 x 1920 | 27.1 | 15.5 |

A fill takes 29 s on the RTX 4090. On a B300 it takes 7 to 8 s with visiting blocks and 5 s with the whole model on the
card.

## Limits

- What `dev` paints is made up. It fits the picture and the prompt; it is not a record of a real place.
- A world holds near where the panorama was taken and along the walk. Far from it there are holes and stretched surfaces.
- The panorama must be a full 360 x 180 degree one, 2:1, at least 2048 x 1024 pixels and, as a file, at most
  16384 x 8192.
- A panorama with no surface in it, only sky, gives no world.

## Layout

```
mundus/
├── names.py          public names and the published variants (PUBLISHED)
├── weights.py        the files each variant reads, where they are found, and what a failed download says
├── pipeline.py       MundusPipeline: from_pretrained, the call, panorama(), to()
├── request.py        what a request gives, checked before any work
├── painter.py        step 1: iris-360, one or two variants with shared parts
├── turns.py          who is on the card, and who leaves for the next step
├── model/            step 2: WorldModel (base.py), FastModel, DevModel
├── geometry.py       Orb and the depth model, used by both variants
├── fast/             geometry to splats: a cube of samples, their discs, the sky
├── dev/              the walk (walk.py) and its parts:
│   ├── found/            the first panorama as cameras, points and a surface
│   ├── nav/              where the camera can go, and how far
│   ├── render/           splats to cube faces and panoramas
│   ├── mask/             what has to be filled
│   ├── generate/         the image models: filling, refining, resizing panoramas
│   ├── depth/, align/    the depth of a completed panorama, fitted to what is known
│   ├── train/            fitting the splats, extra views, backing behind the edges
│   └── runtime/          which image models are on the card, whole or block by block
├── memory.py         memory of the card and the machine; weights that step off the card and back
├── seat.py           one model's place on the card
├── resize.py         reducing a panorama; it is never enlarged
├── types/            Panorama, Resolution, Geometry, World and its files
├── result.py         MundusResult
├── progress.py       the log lines
├── errors.py         the errors
└── sample.py         python -m mundus.sample
examples/             runnable scripts
tests/                run on the processor with stand-ins and tiny modules; those marked for a card are skipped without one
```

## Checks

```bash
uv sync --group dev
uv run ruff format --check . && uv run ruff check .
uv run mypy mundus tests examples
uv run pytest                 # no network and no weights; on a machine with a CUDA card it runs more
```

All of them must pass before a change is merged. The rules live in `pyproject.toml`. A `# noqa` names its rule and says why
on the same line.

## Rules that keep the outputs right

1. **The numbers in `dev/` and `fast/` are measured, not chosen by taste.** Thresholds, seeds, steps and the order of
   operations decide what a world looks like. A change there needs worlds before and after, looked at from inside.
2. **Nothing is enlarged.** The fill works on a canvas at most 2048 pixels wide; for a wider panorama the painted canvas is
   interpolated to the panorama's width and refined there, and only the painted parts are used. The panorama itself is
   used at its own size.
3. **Ask before the work, not after.** A request that cannot be served is refused before a model is read, a card that is
   too small before the download, and one that is too full before the panorama. What was made is never thrown away.
4. **One place chooses PyTorch**: `override-dependencies` in `pyproject.toml`. The fornax binary fixes it. The lines
   above for other projects repeat it: change both.
5. **iris-360 is a dependency, not a copy.** What it refuses is raised again as an error of this package.
6. **Heavy imports stay inside functions**, so that `import mundus` and `--help` are instant.
7. **Weights do not change after they are read.** Their copies in host memory rely on it.

Style: Python 3.12, full type hints, Google-style docstrings, small modules, no dead code.
