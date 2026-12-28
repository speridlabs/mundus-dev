import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mundus import InvalidRequestError, MundusPipeline

EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.fixture
def made(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple]:
    """The requests of an example, answered with a world that writes one file."""
    calls: list[tuple] = []

    def pipeline(prompt="", **options):
        calls.append((prompt, options))
        if prompt == "refused":
            raise InvalidRequestError("no")

        def save(folder, **formats) -> Path:
            (tmp_path / folder).mkdir(parents=True, exist_ok=True)
            (tmp_path / folder / "world.sog").touch()
            return Path(folder)

        return SimpleNamespace(world=[0] * 1234, save=save)

    monkeypatch.setattr(MundusPipeline, "from_pretrained", lambda *args, **options: pipeline)
    monkeypatch.chdir(tmp_path)
    return calls


def run(monkeypatch: pytest.MonkeyPatch, name: str, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", [name, *args])
    runpy.run_path(str(EXAMPLES / name), run_name="__main__")


def test_simple(monkeypatch: pytest.MonkeyPatch, made: list[tuple], capsys: pytest.CaptureFixture[str]):
    run(monkeypatch, "simple.py", "a quiet lake", "lake/")
    assert made == [("a quiet lake", {"seed": 7})]
    assert capsys.readouterr().out == "1,234 splats in lake\n"


def test_from_photos(monkeypatch: pytest.MonkeyPatch, made: list[tuple], tmp_path: Path):
    run(monkeypatch, "from_photos.py", "room/", "front.jpg", "left.jpg")
    assert made[0] == ("", {"images": ["front.jpg", "left.jpg"], "seed": 7})
    assert (tmp_path / "room-with-words" / "world.sog").exists()


def test_own_panorama(monkeypatch: pytest.MonkeyPatch, made: list[tuple]):
    run(monkeypatch, "own_panorama.py", "room.png", "a room", "room/")
    assert made == [("a room", {"panorama": "room.png", "iterations": 4})]


def test_batch_goes_on_where_it_stopped(monkeypatch: pytest.MonkeyPatch, made: list[tuple], tmp_path: Path):
    (tmp_path / "prompts.txt").write_text("a lake\n\nrefused\na room\n")
    run(monkeypatch, "batch.py", "prompts.txt", "worlds")
    assert [call[0] for call in made] == ["a lake", "refused", "a room"]
    run(monkeypatch, "batch.py", "prompts.txt", "worlds")
    assert [call[0] for call in made[3:]] == ["refused"]
