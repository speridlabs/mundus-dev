from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from fornax.training.save.compression.sog.decompress import decompress

from mundus.errors import InvalidRequestError
from mundus.result import MundusResult
from mundus.types import Geometry, Panorama, Splats, World
from mundus.types.splats import without_oversized
from mundus.types.world import squared


def world_of(geometry: Geometry, count: int) -> World:
    points = -geometry.normal[geometry.mask][:count]
    opacity = torch.full((count,), 2.0)
    opacity[:8] = -30
    splats = Splats(
        {
            "means": points,
            "scales": torch.full_like(points, -3.0) + torch.rand(count, 1) / 10,
            "quats": torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(count, 1),
            "opacities": opacity,
            "sh0": points[:, None] / 2,
            "shN": torch.empty(count, 0, 3),
        }
    )
    return World(Panorama(geometry.rgb), geometry, splats.requires_grad_(False))


@pytest.fixture
def world(geometry: Geometry, monkeypatch: pytest.MonkeyPatch) -> World:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return world_of(geometry, 256)


def sog_count(path: Path) -> int:
    with ZipFile(path) as archive:
        meta = json.loads(archive.read("meta.json"))
        assert all(archive.read(name) for name in meta["sh0"]["files"])
    return int(meta["count"])


def ply_count(path: Path) -> int:
    header = path.read_bytes().split(b"end_header")[0]
    return int(header.split(b"element vertex ")[1].split()[0])


def test_no_suffix_writes_sog(world: World, tmp_path: Path):
    assert world.save(tmp_path / "deep" / "lake") == tmp_path / "deep" / "lake.sog"
    assert sog_count(tmp_path / "deep" / "lake.sog") == 256
    assert [path.name for path in (tmp_path / "deep").iterdir()] == ["lake.sog"]


def test_ply_keeps_every_splat(geometry: Geometry, tmp_path: Path):
    world = world_of(geometry, 250)
    assert ply_count(world.save(tmp_path / "lake.PLY")) == 250


def test_a_sog_file_loses_no_splat_of_a_world_that_is_not_square(geometry: Geometry, tmp_path: Path):
    world = world_of(geometry, 250)
    path = world.save(tmp_path / "lake.sog")

    rows = decompress(str(path))

    assert sog_count(path) == 256
    visible = rows["opacities"].reshape(-1).sigmoid() > 0.5
    assert int(visible.sum()) == 242  # the eight faint ones aside
    written = rows["means"][visible].numpy()
    original = world.splats["means"][8:].numpy()
    distance = np.linalg.norm(written[:, None] - original[None], axis=-1)
    assert distance.min(axis=0).max() < 1e-3
    assert len(set(distance.argmin(axis=1).tolist())) == 242


def test_filling_up_adds_only_invisible_splats(geometry: Geometry):
    splats = world_of(geometry, 250).splats
    filled = squared(splats)
    assert len(filled["means"]) == 256
    for name, rows in splats.items():
        assert torch.equal(filled[name][:250], rows)
    assert float(filled["opacities"][250:].sigmoid().max()) * 255 < 0.5
    assert squared(filled) is filled


def test_a_limit_simplifies_a_copy(world: World, tmp_path: Path):
    before = {name: rows.clone() for name, rows in world.splats.items()}
    assert ply_count(world.save(tmp_path / "small.ply", gaussians=127)) == 127
    assert ply_count(world.save(tmp_path / "same.ply", gaussians=512)) == 256
    assert len(world) == 256
    for name, rows in before.items():
        assert torch.equal(world.splats[name], rows)


@pytest.mark.parametrize("gaussians", [0, -1, True, 1.5, "100"])
def test_other_limits_write_nothing(world: World, tmp_path: Path, gaussians):
    with pytest.raises(InvalidRequestError, match="positive number of splats"):
        world.save(tmp_path / "world.ply", gaussians=gaussians)
    with pytest.raises(InvalidRequestError, match="positive number of splats"):
        world.save_lod(tmp_path / "levels", gaussians=gaussians)
    assert not list(tmp_path.iterdir())


def test_other_file_types_are_refused(world: World, tmp_path: Path):
    with pytest.raises(InvalidRequestError, match="sog or ply, not splat"):
        world.save(tmp_path / "world.splat")
    assert not list(tmp_path.iterdir())


def test_a_failed_export_leaves_no_half_file(world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("fornax.training.save.export_splats", fail)
    with pytest.raises(OSError, match="disk full"):
        world.save(tmp_path / "world.sog")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("formats", "names"),
    [
        (None, ["panorama.png", "world.sog"]),
        ("ply", ["panorama.png", "world.ply"]),
        (("sog", "ply"), ["panorama.png", "world.ply", "world.sog"]),
    ],
)
def test_a_result_writes_its_folder(world: World, tmp_path: Path, formats, names: list[str]):
    result = MundusResult(world.panorama, world)
    folder = result.save(tmp_path / "lake", **({} if formats is None else {"formats": formats}))
    assert folder == tmp_path / "lake"
    assert sorted(path.name for path in folder.iterdir()) == names


@pytest.mark.parametrize("formats", [(), "splat", ("sog", "obj")])
def test_a_result_refuses_other_formats_before_writing(world: World, tmp_path: Path, formats):
    with pytest.raises(InvalidRequestError, match="sog and ply"):
        MundusResult(world.panorama, world).save(tmp_path / "lake", formats=formats)
    assert not list(tmp_path.iterdir())


def test_levels_of_detail_keep_the_full_level_whole(world: World, tmp_path: Path):
    manifest = world.save_lod(tmp_path / "levels", ratios=[1, 0.5])
    assert manifest == tmp_path / "levels" / "lod-meta.json"
    assert json.loads(manifest.read_text())["counts"] == [256, 128]


@pytest.fixture
def pairs(geometry: Geometry) -> World:
    """Seven pairs of small splats close together, and two sky splats that are over a quarter only once merged."""
    return pairs_with_sky(geometry, scale=0.8)


def pairs_with_sky(geometry: Geometry, scale: float) -> World:
    angle = torch.arange(7) / 7 * 2 * torch.pi
    ring = torch.stack([5 * angle.cos(), torch.ones(7), 5 * angle.sin()], -1)
    sky = torch.tensor([[-2.5, -10.0, 0.0], [2.5, -10.0, 0.0]])
    means = torch.cat([ring, ring + torch.tensor([0.0, 0.05, 0.0]), sky])
    scales = torch.cat([torch.full((14, 3), 0.1), torch.full((2, 3), scale)])
    splats = Splats(
        {
            "means": means,
            "scales": scales.log(),
            "quats": torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(16, 1),
            "opacities": torch.full((16,), 2.0),
            "sh0": torch.zeros(16, 1, 3),
            "shN": torch.empty(16, 0, 3),
        }
    )
    assert without_oversized(splats, 0.25) is splats
    return World(Panorama(geometry.rgb), geometry, splats.requires_grad_(False), size_limit=0.25)


def largest(splats: Splats) -> float:
    return float((splats["scales"].amax(-1).exp() / splats["means"].norm(dim=-1)).max().detach())


def test_a_merge_leaves_no_splat_over_the_limit_of_the_world(pairs: World, tmp_path: Path):
    unlimited = replace(pairs, size_limit=None)
    assert largest(unlimited.simplified(8)) > 0.25
    assert ply_count(unlimited.save(tmp_path / "fast.ply", gaussians=8)) == 8

    assert ply_count(pairs.save(tmp_path / "dev.ply", gaussians=8)) == 7
    written = Splats(decompress(str(pairs.save(tmp_path / "dev.sog", gaussians=8))))
    assert largest(written) < 0.05


def test_splats_that_are_already_large_sit_out_the_merge(geometry: Geometry):
    world = pairs_with_sky(geometry, scale=2.0)
    fewer = world.simplified(9)
    assert len(fewer["means"]) == 9
    for name, rows in world.splats.items():
        assert torch.equal(fewer[name][-2:].cpu(), rows[-2:])  # on a machine with a card the merge runs there


def test_every_level_of_detail_keeps_the_limit_of_the_world(pairs: World, tmp_path: Path):
    def counts(world: World, name: str, **options: int) -> list[int]:
        return json.loads(world.save_lod(tmp_path / name, ratios=[1, 0.5], **options).read_text())["counts"]

    before = pairs.splats["means"]
    assert counts(pairs, "dev") == [16, 7]
    assert counts(pairs, "light", gaussians=8)[0] == 7
    assert counts(replace(pairs, size_limit=None), "fast") == [16, 8]
    assert pairs.splats["means"] is before


def test_the_levels_of_a_world_without_a_limit_are_the_ones_of_the_library(world: World, tmp_path: Path):
    from fornax.training.save import export_lod

    ratios = [1.0, 0.5, 0.25]
    world.save_lod(tmp_path / "ours", ratios)
    export_lod(world.splats, str(tmp_path / "theirs"), ratios=ratios)

    files = [path.relative_to(tmp_path / "ours") for path in (tmp_path / "ours").rglob("*") if path.is_file()]
    assert len(files) > len(ratios)
    for name in files:
        assert (tmp_path / "ours" / name).read_bytes() == (tmp_path / "theirs" / name).read_bytes()


def test_too_few_splats_for_a_world_are_refused(pairs: World, tmp_path: Path):
    with pytest.raises(InvalidRequestError, match="1 splats are too few"):
        pairs.save(tmp_path / "world.sog", gaussians=1)
    assert not list(tmp_path.iterdir())
