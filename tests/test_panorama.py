from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from mundus.errors import InvalidPanoramaError, InvalidRequestError, PanoramaTooSmallError
from mundus.resize import reduce
from mundus.types import panorama as panorama_module
from mundus.types.panorama import K2, K4, Panorama, Resolution, check_size, file_size, parse_panorama
from mundus.types.resolution import working_resolution


def test_a_panorama_passes_through(panorama: Panorama):
    assert parse_panorama(panorama) is panorama


@pytest.mark.parametrize("shape", [(), (2,), (4, 8), (0, 0, 3), (4, 8, 4), (4, 4, 3), (1, 4, 8, 3)])
def test_only_two_to_one_images_are_panoramas(shape: tuple[int, ...]):
    with pytest.raises(InvalidPanoramaError):
        parse_panorama(torch.zeros(shape))


def test_a_photograph_given_as_a_panorama_is_told_where_it_belongs():
    with pytest.raises(InvalidPanoramaError, match=r"twice as wide.*640 x 480.*images="):
        parse_panorama(Image.new("RGB", (640, 480)))


@pytest.mark.parametrize("value", [-1.0, 256.0, torch.nan, torch.inf])
def test_colours_out_of_range_are_refused(value: float):
    with pytest.raises(InvalidPanoramaError, match="colours"):
        Panorama(torch.full((4, 8, 3), value))


def test_arrays_tensors_and_images_give_the_same_panorama():
    pixels = np.full((4, 8, 3), 128, dtype=np.uint8)
    pixels.flags.writeable = False
    expected = torch.full((4, 8, 3), 128 / 255)
    planes = torch.full((3, 4, 8), 128.0)
    for source in (pixels, torch.from_numpy(pixels.copy()), planes, Image.fromarray(pixels)):
        torch.testing.assert_close(parse_panorama(source).rgb, expected)
    assert torch.all(planes == 128)


def test_bytes_travel_as_bytes_and_floats_as_given(tmp_path: Path):
    pixels = np.random.default_rng(0).integers(0, 256, (4, 8, 3), dtype=np.uint8)
    path = tmp_path / "room.png"
    Image.fromarray(pixels).save(path)
    for source in (path, Image.fromarray(pixels), pixels, torch.from_numpy(pixels).permute(2, 0, 1)):
        panorama = parse_panorama(source)
        assert torch.equal(panorama.pixels, torch.from_numpy(pixels))
        there = panorama.to("meta")  # a device whose values cannot be read: only bytes need no check of theirs
        assert there.pixels is not None
        assert (there.pixels.dtype, there.rgb.dtype) == (torch.uint8, torch.float32)

    given = Panorama(torch.rand(4, 8, 3))
    assert given.pixels is None
    assert reduce(parse_panorama(pixels), Resolution(4)).pixels is None


@pytest.mark.gpu
def test_the_card_divides_the_bytes_of_a_file():
    pixels = torch.arange(256, dtype=torch.uint8).repeat(3).reshape(16, 16, 3).repeat(1, 2, 1)
    assert torch.equal(parse_panorama(pixels, torch.device("cuda")).rgb, pixels.cuda().float().div_(255))
    colours = torch.rand(4, 8, 3)
    assert torch.equal(parse_panorama(colours, torch.device("cuda")).rgb.cpu(), colours)


def test_a_panorama_of_iris_360_brings_its_prompt():
    from iris360 import EnhancedPrompt
    from iris360 import Panorama as Painted

    prompt = EnhancedPrompt("a long description", "a lake", rewritten=True, reason="rewritten")
    painted = Painted(torch.zeros(4, 8, 3), torch.zeros(1), prompt=prompt)
    assert parse_panorama(painted).prompt == prompt.text


@pytest.mark.filterwarnings("error:.*not writable.*")
def test_a_dark_file_is_read_as_bytes(tmp_path: Path):
    path = tmp_path / "dark.png"
    Image.new("RGB", (8, 4), (1, 1, 1)).save(path)
    torch.testing.assert_close(parse_panorama(path).rgb, torch.full((4, 8, 3), 1 / 255))
    assert file_size(path) == Resolution(8)


def test_unreadable_files_are_named(tmp_path: Path):
    text = tmp_path / "notes.png"
    text.write_text("not an image")
    for read in (parse_panorama, file_size):
        with pytest.raises(InvalidPanoramaError, match="there is no file"):
            read(tmp_path / "nothing.png")
        with pytest.raises(InvalidPanoramaError, match=r"notes\.png is not an image"):
            read(text)


def test_a_file_that_is_too_large_is_refused_in_plain_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recwarn):
    path = tmp_path / "wide.png"
    Image.new("L", (128, 64)).save(path)
    monkeypatch.setattr(panorama_module, "WIDEST_FILE", 64)
    for limit in (10_000, 100):  # Pillow refuses it too with the second
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", limit)
        for read in (parse_panorama, file_size):
            with pytest.raises(InvalidPanoramaError, match=r"wide\.png is too large.*at most 64 x 32 pixels"):
                read(path)
    monkeypatch.setattr(panorama_module, "WIDEST_FILE", 128)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 5_000)  # Pillow only warns here
    assert file_size(path) == Resolution(128)
    assert not recwarn.list


def test_a_saved_panorama_comes_back_equal_with_its_metadata(tmp_path: Path):
    panorama = Panorama(torch.randint(0, 256, (8, 16, 3), dtype=torch.uint8), prompt="a quiet lake")
    path = panorama.save(tmp_path / "deep" / "lake.png")
    assert torch.equal(parse_panorama(path).rgb, panorama.rgb)
    with Image.open(path) as image:
        assert image.text["Description"] == "a quiet lake"
        assert "equirectangular" in image.text["XML:com.adobe.xmp"]
    with pytest.raises(InvalidRequestError, match="PNG or JPEG"):
        panorama.save(tmp_path / "lake.tiff")


def test_the_smallest_panorama_is_2048_wide():
    check_size(K2)
    with pytest.raises(PanoramaTooSmallError, match=r"2046 x 1023.*2048 x 1024"):
        check_size(Resolution(2046))


@pytest.mark.parametrize("width", [-2, 0, 3])
def test_a_width_is_a_positive_even_number(width: int):
    with pytest.raises(InvalidRequestError):
        Resolution(width)


@pytest.mark.parametrize(
    ("asked", "source", "width"),
    [
        ("auto", 3200, 3200),
        ("auto", 8192, 4096),
        ("4k", 3200, 3200),
        ("2K", 3200, 2048),
        ("2k", 2048, 2048),
        (3072, 4096, 3072),
        (4096, 2048, 2048),
        (K4, 3200, 3200),
        (Resolution(2560), 3200, 2560),
    ],
)
def test_a_working_width_only_reduces(asked, source: int, width: int):
    assert working_resolution(asked, Resolution(source)).width == width


@pytest.mark.parametrize("value", [False, True, 0, 30, 33, 4098, 8192, 64.0, "1k", "2048", "8k", Resolution(16)])
def test_other_working_widths_are_refused(value):
    with pytest.raises(InvalidRequestError, match="even width from 32 to 4096"):
        working_resolution(value, Resolution(3200))


def test_a_panorama_is_never_enlarged(panorama: Panorama):
    assert reduce(panorama, K4) is panorama
    assert reduce(panorama, panorama.resolution) is panorama


def test_reducing_averages_every_pixel_or_reads_the_nearest():
    rgb = torch.zeros(3, 6, 3)
    rgb[1, 1::3] = 1
    source = Panorama(rgb, prompt="a room")
    nearest = reduce(source, Resolution(4), "bilinear")
    torch.testing.assert_close(nearest.rgb, torch.full((2, 4, 3), 0.25**2))
    torch.testing.assert_close(reduce(source, Resolution(2)).rgb, rgb.mean((0, 1)).expand(1, 2, 3))
    assert nearest.prompt == "a room"
