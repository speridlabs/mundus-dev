from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from mundus import CardError, Panorama, sample
from mundus.pipeline import MundusPipeline


class Pipeline:
    """A pipeline that only answers, and notes every call."""

    def __init__(self, calls: list[tuple]) -> None:
        self.calls = calls

    def panorama(self, prompt: str, **options) -> Panorama:
        self.calls.append(("panorama", prompt, options))
        return Panorama(torch.zeros(4, 8, 3), prompt="rewritten", notes=("a photograph was cropped",))

    def __call__(self, prompt: str, **options) -> SimpleNamespace:
        self.calls.append(("world", prompt, options))

        def save(folder: Path, *, formats) -> Path:
            self.calls.append(("save", folder, formats))
            return folder

        return SimpleNamespace(save=save)


@pytest.fixture
def made(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple]:
    """Every call the command makes, in a folder of its own."""
    calls: list[tuple] = []

    def load(repository, **options) -> Pipeline:
        calls.append(("load", repository, options))
        return Pipeline(calls)

    monkeypatch.setattr(MundusPipeline, "from_pretrained", load)
    monkeypatch.chdir(tmp_path)
    Image.new("RGB", (2048, 1024)).save("room.png")
    return calls


def test_a_prompt_writes_a_folder(made: list[tuple], capsys: pytest.CaptureFixture[str]):
    assert sample.main(["--prompt", "a quiet lake", "--variant", "fast", "--out", "lake/"]) == 0
    load, painted, world, save = made
    options = {"variant": "fast", "device": "auto", "iris_repository": "speridlabs/iris-360"}
    assert load == ("load", "speridlabs/mundus-dev", options)
    assert painted == ("panorama", "a quiet lake", {"images": (), "seed": 0, "enhance": None})
    assert world[1] == "rewritten"
    assert (world[2]["panorama"].prompt, world[2]["resolution"], world[2]["iterations"]) == ("rewritten", None, None)
    assert save == ("save", Path("lake"), ("sog",))
    printed = capsys.readouterr()
    assert printed.out == "lake\n"
    assert "note: a photograph was cropped\npanorama: lake/panorama.png\n" in printed.err


def test_every_option_reaches_the_pipeline(made: list[tuple]):
    line = "--panorama room.png --prompt room --out rooms --format both --iterations 4 --device cuda:1"
    assert sample.main([*line.split(), "--resolution", "3072", "--weights", "a", "--iris-weights", "b"]) == 0
    assert made == [
        ("load", "a", {"variant": "dev", "device": "cuda:1", "iris_repository": "b"}),
        ("world", "room", {"panorama": Path("room.png"), "resolution": 3072, "iterations": 4}),
        ("save", Path("rooms"), ("sog", "ply")),
    ]


@pytest.mark.parametrize("out", [".", "rooms", "a/.."])
def test_several_seeds_write_a_folder_each(made: list[tuple], out: str):
    assert sample.main(["--prompt", "room", "--no-enhance", "--seed", "1", "2", "--out", out]) == 0
    assert [call[1] for call in made if call[0] == "save"] == [Path(out) / "1", Path(out) / "2"]
    assert [call[2]["enhance"] for call in made if call[0] == "panorama"] == [False, False]


def test_the_panorama_is_written_before_the_world_is_built(made: list[tuple], monkeypatch: pytest.MonkeyPatch, capsys):
    def fail(self, prompt: str, **options):
        raise CardError("no memory left")

    monkeypatch.setattr(Pipeline, "__call__", fail)
    assert sample.main(["--prompt", "a lake", "--out", "lake"]) == 1
    assert Path("lake/panorama.png").is_file()
    assert "panorama: lake/panorama.png\nmundus.sample: no memory left\n" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("line", "says"),
    [
        ("--image nope.jpg", "there is no photograph nope.jpg"),
        ("--panorama nope.png --prompt room", "there is no file nope.png"),
        ("--panorama room.png", "'dev' needs a prompt with your panorama"),
        ("--prompt room --variant fast --iterations 3", "'fast' does not walk"),
        ("--prompt room --resolution 8k", "resolution is 'auto', '2k', '4k'"),
        ("--prompt room --iterations 0", "iterations is the most camera moves"),
    ],
)
def test_a_request_is_refused_before_anything_is_downloaded(made: list[tuple], capsys, line: str, says: str):
    assert sample.main(line.split()) == 1
    assert says in capsys.readouterr().err
    assert not made


@pytest.mark.parametrize(
    ("line", "says"),
    [
        ("--prompt room --device banana", "auto, cuda or cuda:N, not banana"),
        ("--prompt room --device cpu", "auto, cuda or cuda:N, not cpu"),
        ("--prompt room --seed 7 7", "give each seed once"),
        ("--panorama room.png --prompt room --seed 1 2", "gives the same world again"),
    ],
)
def test_wrong_options_are_explained(made: list[tuple], capsys, line: str, says: str):
    with pytest.raises(SystemExit) as stop:
        sample.main(line.split())
    assert stop.value.code == 2
    assert says in capsys.readouterr().err
    assert not made


def test_nothing_to_make_a_world_from(made: list[tuple], capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as stop:
        sample.main(["--variant", "fast"])
    assert stop.value.code == 2
    assert "give --prompt, --image or --panorama" in capsys.readouterr().err
    assert not made


def test_a_refusal_is_one_line(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    def refuse(*args, **kwargs):
        raise CardError("no card")

    monkeypatch.setattr(MundusPipeline, "from_pretrained", refuse)
    assert sample.main(["--prompt", "a lake"]) == 1
    assert capsys.readouterr().err == "mundus.sample: no card\n"


def test_ctrl_c_ends_quietly(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(MundusPipeline, "from_pretrained", stop)
    assert sample.main(["--prompt", "a lake"]) == 130
    assert capsys.readouterr().err == "mundus.sample: interrupted\n"
