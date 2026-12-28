from pathlib import Path
from unittest.mock import Mock

import httpx
import huggingface_hub
import pytest
from huggingface_hub import errors

from mundus import weights
from mundus.errors import WeightsError
from mundus.weights import DEPTH, FILES, locate


def test_fast_reads_one_file_and_dev_reads_it_too():
    assert FILES["fast"] == (DEPTH,)
    assert DEPTH in FILES["dev"]
    assert len(set(FILES["dev"])) == len(FILES["dev"]) == 48


def test_a_local_copy_is_used_as_it_is(repository: Path):
    assert locate(repository, "dev") == repository
    assert locate(str(repository), "fast") == repository


def test_a_missing_or_empty_file_is_named(repository: Path):
    (repository / "difix/unet/config.json").unlink()
    (repository / "flux-fill/vae/config.json").write_bytes(b"")
    with pytest.raises(WeightsError, match=r"flux-fill/vae/config\.json, difix/unet/config\.json.*'dev'.*hf download"):
        locate(repository, "dev")
    assert locate(repository, "fast") == repository


def test_many_missing_files_are_counted(tmp_path: Path):
    with pytest.raises(WeightsError, match="and 45 more"):
        locate(tmp_path, "dev")


@pytest.mark.parametrize("name", ["nothing", "/no/such/folder", "a/b/c"])
def test_a_name_that_is_neither_folder_nor_repository(name: str):
    with pytest.raises(WeightsError, match="neither a folder nor a Hugging Face repository id"):
        locate(name, "fast")


def test_only_the_files_of_the_variant_are_downloaded(repository: Path, monkeypatch: pytest.MonkeyPatch):
    snapshot = Mock(return_value=str(repository))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)

    assert locate("speridlabs/mundus-dev", "fast", "v1") == repository

    snapshot.assert_called_once_with("speridlabs/mundus-dev", revision="v1", allow_patterns=[DEPTH])


def refused(kind: type[errors.HfHubHTTPError], status: int) -> errors.HfHubHTTPError:
    request = httpx.Request("GET", "https://huggingface.co")
    return kind("refused", response=httpx.Response(status, request=request))


def test_the_pinned_commit_is_only_of_our_repository(repository: Path, monkeypatch: pytest.MonkeyPatch):
    download = Mock(return_value=repository)
    monkeypatch.setattr(weights, "REVISION", "c0")
    monkeypatch.setattr(weights, "download", download)
    for name, asked, used in (
        ("speridlabs/mundus-dev", None, "c0"),
        ("speridlabs/mundus-dev", "v2", "v2"),
        ("someone/mundus-copy", None, None),
    ):
        locate(name, "fast", asked)
        download.assert_called_with(name, "fast", used)


@pytest.mark.parametrize(
    ("error", "advice"),
    [
        (refused(errors.GatedRepoError, 403), "access was refused.*accept its terms.*hf auth login"),
        (refused(errors.RepositoryNotFoundError, 401), "does not exist, or it is private.*hf auth login"),
        (refused(errors.RevisionNotFoundError, 404), "no such revision"),
        (errors.LocalEntryNotFoundError("offline"), "could not be reached.*Check the connection"),
        (refused(errors.HfHubHTTPError, 500), "HfHubHTTPError"),
        (OSError(28, "No space left on device"), "No space left on device"),
    ],
)
def test_a_failed_download_says_what_to_do(monkeypatch: pytest.MonkeyPatch, error: Exception, advice: str):
    monkeypatch.setattr(huggingface_hub, "snapshot_download", Mock(side_effect=error))
    monkeypatch.setattr(weights, "REVISION", "c0")
    with pytest.raises(WeightsError, match=f"could not download speridlabs/mundus-dev at c0: .*{advice}"):
        locate("speridlabs/mundus-dev", "dev")
