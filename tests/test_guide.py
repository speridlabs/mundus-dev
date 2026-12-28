import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]


def printed_project() -> dict:
    """The `pyproject.toml` that AGENTS.md gives to a project of one's own."""
    block = re.search(r"```toml\n(.*?)```", (ROOT / "AGENTS.md").read_text(encoding="utf-8"), re.DOTALL)
    assert block is not None
    return tomllib.loads(block[1])


def test_the_printed_project_is_whole_and_pins_what_this_one_pins():
    printed = printed_project()
    own = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert {"name", "version", "requires-python", "dependencies"} <= printed["project"].keys()
    assert printed["project"]["requires-python"] == own["project"]["requires-python"]
    for key in ("environments", "override-dependencies", "index"):
        assert printed["tool"]["uv"][key] == own["tool"]["uv"][key]
    for name in ("torch", "torchvision"):
        assert printed["tool"]["uv"]["sources"][name] == own["tool"]["uv"]["sources"][name]
