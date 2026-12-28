<p align="center"><a href="https://speridlabs.com"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/speridlabs-dark.webp"><img src="assets/speridlabs.webp" width="160" alt="speridlabs"></picture></a></p>

# Mundus Dev

An open source model that turns a sentence, a few photos or a 360° panorama into a 3D world. Step inside, look around, and
take a few steps.

> **This is Mundus Dev, the open version.** [Mundus Pro](https://app.speridlabs.com/) is a better model with a different
> architecture. It is not in this repository and runs only on the Speridlabs platform.

<div align="center">

[![Try it free](https://img.shields.io/badge/Try%20it%20free-Speridlabs%20platform-111111)](https://app.speridlabs.com/)
[![Project page](https://img.shields.io/badge/%F0%9F%8C%90%20Project-Page-1f6feb)](https://speridlabs.com/research/mundus)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow)](https://huggingface.co/speridlabs/mundus-dev)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-yellow)](https://huggingface.co/spaces/speridlabs/mundus-dev)
[![License](https://img.shields.io/badge/License-Mundus%20Dev-lightgrey.svg)](LICENSE.md)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)

</div>

<p align="center"><a href="https://huggingface.co/speridlabs/mundus-dev/blob/main/assets/mundus-launch.mp4"><img src="assets/mundus-launch-teaser.webp" width="100%" alt="Worlds from the Mundus launch film; the link plays all of it"></a></p>

<table>
<tr>
<td width="50%" valign="top"><img src="assets/gallery/cloud.webp" width="100%" alt="A few steps inside a world: A spaceship cabin full of clouds"><br><sub>A spaceship cabin full of clouds</sub></td>
<td width="50%" valign="top"><img src="assets/gallery/cozy.webp" width="100%" alt="A few steps inside a world: A cartoon cottage room made of wood"><br><sub>A cartoon cottage room made of wood</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><img src="assets/gallery/lantern-street.webp" width="100%" alt="A few steps inside a world: “an old Japanese street at dusk, wooden houses close on both sides, paper lanterns and a pagoda at the end”"><br><sub>“an old Japanese street at dusk, wooden houses close on both sides, paper lanterns and a pagoda at the end”</sub></td>
<td width="50%" valign="top"><img src="assets/gallery/fantasy.webp" width="100%" alt="A few steps inside a world: A valley of red rocks and pink blossom"><br><sub>A valley of red rocks and pink blossom</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><img src="assets/gallery/snow.webp" width="100%" alt="A few steps inside a world: A snowy path beside a frozen lake"><br><sub>A snowy path beside a frozen lake</sub></td>
<td width="50%" valign="top"><img src="assets/gallery/from-photos-night-street.webp" width="100%" alt="A few steps inside a world: A street at night, from one photo"><br><sub>A street at night, from one photo</sub></td>
</tr>
</table>
<p align="center"><sub>Words in quotes are all that was typed. The others start from a 360° panorama, or from photos where it says so.</sub></p>

## What you can give it

| You have | You get |
|---|---|
| **A sentence** | The place it describes, all around you. |
| **Photos**, one to four | The place in them, with everything around them filled in. They can be taken from different spots. |
| **Photos and a sentence** | The same, and your words say what the photos don't show. |
| **A 360° panorama** | That place, rebuilt in 3D. Take one in the middle of your living room with a 360° camera, and step back into it. |

<p align="center"><img src="assets/figures/pictures.webp" width="70%" alt="Four pictures of a building site, taken in different directions"><br>
<img src="assets/figures/rebuilt.webp" width="70%" alt="A slow turn inside the world made from the four pictures and a sentence"></p>
<p align="center"><sub>Four pictures and a sentence in, the whole place out.</sub></p>

<p align="center"><img src="assets/figures/blocks.webp" width="60%" alt="Plain grey blocks turn into a flooded temple, a porcelain town, a toy castle, a city at night and a garden"></p>
<p align="center"><sub>The same blocks, five different worlds.</sub></p>

## Quick start

**Start with `fast`:** a world in about a minute on a 24 GB RTX 4090, to look around in from one spot. **Move to `dev`** when you want to take a few steps: about 6 minutes for a room and up to a quarter of an hour for a large place, on an RTX 4090 or an RTX 5090.

You need Linux (x86-64), an NVIDIA GPU with driver 580 or newer, [uv](https://docs.astral.sh/uv/) and a C compiler (`gcc`). No
such GPU? [Try `fast` in your browser](https://huggingface.co/spaces/speridlabs/mundus-dev).

```bash
git clone https://github.com/speridlabs/mundus-dev.git
cd mundus-dev
uv sync
uv run python -m mundus.sample --variant fast --out lake/ \
  --prompt "a quiet alpine lake at dawn, a wooden pier" --seed 7
```

Drop `lake/world.sog` into the [SuperSplat editor](https://superspl.at/editor) and look around in it. Then try a place
of yours, from a photo (repeat `--image` for up to four) or from a 360° panorama:

```bash
uv run python -m mundus.sample --variant fast --out street/ --image street.jpg
uv run python -m mundus.sample --variant fast --out home/ --panorama living-room.jpg
```

## `fast` or `dev`

| | `fast` | `dev` |
|---|---|---|
| What it builds | what you see from the starting point | that, and a guess at what is hidden from there |
| GPU memory | 24 GB | 24 GB, with 21 GiB of it free |
| Download, the first time | 20 GB | 64 GB |
| Time on an RTX 4090, 24 GB | about a minute | 6 to 13 minutes |
| Time on an RTX 5090, 32 GB | under a minute | 6 to 14 minutes |
| Time on an H100, 80 GB | 25 to 45 seconds | 4 to 7 minutes |

Times are from a prompt to a finished world, with the weights already loaded, measured on 3 to 5 worlds each. The one
of `dev` on an RTX 4090 is from a panorama instead, and includes reading the weights from disk.

For `dev`, 64 GB of system memory is recommended. With 32 GB it still fits, with little else open: the weights that have no
room are read from disk again, which is slower, so an SSD helps.

The worlds above were made with `dev`. When you like a place that `fast` made, give its panorama to `dev`, and you get the same place with the
gaps filled:

```bash
uv run python -m mundus.sample --variant dev --out lake-dev/ --panorama lake/panorama.png \
  --prompt "a quiet alpine lake at dawn, a wooden pier"
```

## What to expect

- **Stay near the start.** In most of the `dev` worlds we looked at, the picture holds for half a metre to a metre and a half
  around the starting point. Further out you find gaps and stretched surfaces.
- **Not a survey.** What stands behind a sofa is invented, so don't use a world to measure a real place.
- **A still moment.** Water, smoke and people are frozen, as in a photograph.

## Mundus Dev and Mundus Pro

[Mundus Pro](https://app.speridlabs.com/) makes worlds at higher resolution, with nothing to install. The 8K worlds and the
edits by text in the film are on the platform.

**[Try it for free on the Speridlabs platform](https://app.speridlabs.com/).**

## Python

Save this as `lake.py` and run `uv run python lake.py`:

```python
from mundus import MundusPipeline

pipeline = MundusPipeline.from_pretrained("speridlabs/mundus-dev", variant="fast")
pipeline("a quiet alpine lake at dawn, a wooden pier", seed=7).save("lake/")  # panorama.png and world.sog
```

From photos, or from a panorama:

```python
result = pipeline(images=["front.jpg", "left.jpg"])
result = pipeline(panorama="living-room.jpg")

result.world.save("home.sog")  # or home.ply
```

- **A sentence** on its own is first written out in more detail, on your GPU. `enhance=False` sends it as typed.
- **Photos:** the first one is what you see ahead when the world opens.
- **A panorama** must be twice as wide as it is tall, and at least 2048 pixels wide.
- **With `dev`,** add a few words that say what your photos or your panorama show: it paints the hidden parts from them.
- **Another version** of the same place: change `seed=7`.
- Load the pipeline once and keep it. It takes one request at a time.

## Open your world somewhere else

`world.sog` is the light file for the web (8 to 25 MB in the worlds above). `--format ply`, or
`result.save("lake/", formats="ply")`, writes `world.ply` instead, which keeps every splat uncompressed (50 to 180 MB).

- **On a web page:** embed either file with the [SuperSplat viewer](https://github.com/playcanvas/supersplat-viewer).
- **In Unreal, Unity or Blender:** import the PLY. Unreal 5.9 reads it with its own
  [Gaussian Splat plugin](https://dev.epicgames.com/documentation/unreal-engine/gaussian-splats-in-unreal-engine)
  (experimental, off by default), Unity with
  [UnityGaussianSplatting](https://github.com/aras-p/UnityGaussianSplatting), and
  [Blender 5.3](https://developer.blender.org/docs/release_notes/5.3/rendering/) on its own. A world has no collision:
  add simple shapes for the floor and the walls, or your player falls through.
- **In three.js:** load it with [Spark](https://sparkjs.dev). Rotate the mesh 180° around X and leave the camera alone.
- **In your own viewer:** turn off "fit to view". Put the camera at the origin, looking along +Z with -Y up and a
  vertical field of view of 90°. In the file +X is right, +Y is down, +Z is forward, and one unit is about a metre.

## License

The model and its code are under the [Mundus Dev Open Weights License Agreement](LICENSE.md). This is a
summary; the agreement is what counts.

- **Go ahead:** run it, study it and modify it for internal use, evaluation or research. You may share it, and what you
  derive from it, noncommercially, with a copy of the agreement.
- **Selling what you make with it:** allowed if you and your affiliates had less than $5 million of revenue in your
  last fiscal year, haven't reached it in this one, and run it on systems you control.
- **Ask first** (contact@speridlabs.com): any commercial use above that revenue. And whatever your revenue, hosting it as
  a service or API, embedding it in a product or service you give to others, or distributing it commercially. These need
  a commercial license.
- **Your worlds:** we claim no ownership, and ask for no fee and no credit. Before you show or distribute them
  commercially, review or filter them for unlawful or infringing content, and say they are AI-made where the law
  requires it.
- **The parts:** some components have licenses of their own. For any commercial use, checking them and contacting their
  providers is up to you.
- **Never:** military use, surveillance or biometric identification, unlawful content, or training a model that
  replaces this one or any other of ours.
