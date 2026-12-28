import torch
from torch import nn

from mundus.types.splats import without_oversized

LIMIT = 0.25


def splats_of(rows: list[tuple[tuple[float, float, float], tuple[float, float, float]]]) -> nn.ParameterDict:
    """Splats from pairs of centre and scales, in metres."""
    means, scales = (torch.tensor(part) for part in zip(*rows, strict=True))
    return nn.ParameterDict(
        {"means": means, "scales": scales.log(), "opacities": torch.arange(len(rows)).float()}
    ).requires_grad_(False)


def test_a_planted_oversized_splat_goes_and_the_rest_is_untouched():
    floor = ((0.3, 1.6, 0.2), (0.4, 0.4, 0.01))  # large, and right under the visitor
    wall = ((0.0, 0.0, 4.0), (0.05, 0.05, 0.001))
    haze = ((40.0, -30.0, 29.0), (134.0, 20.0, 0.5))
    splats = splats_of([floor, haze, wall])

    kept = without_oversized(splats, LIMIT)

    assert kept["opacities"].tolist() == [0, 2]
    for name, rows in splats.items():
        assert torch.equal(kept[name], rows[[0, 2]])
        assert not kept[name].requires_grad


def test_the_sky_shell_stays():
    directions = nn.functional.normalize(torch.randn(500, 3), dim=-1)
    sky = [(tuple(row.tolist()), (14.0, 14.0, 0.2)) for row in 60 * directions]
    splats = splats_of(sky)
    assert without_oversized(splats, LIMIT) is splats


def test_the_limit_is_a_share_of_the_distance():
    size = LIMIT * 10
    splats = splats_of([((0.0, 0.0, 10.0), (0.1, scale, 0.1)) for scale in (0.98 * size, 1.02 * size)])
    assert without_oversized(splats, LIMIT)["opacities"].tolist() == [0]
