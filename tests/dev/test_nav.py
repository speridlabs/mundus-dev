import numpy as np
import pytest
import torch

from mundus.dev.nav import constants, planner
from mundus.dev.nav.geom import InvalidNavigationError, nav_geometry
from mundus.dev.nav.opening import lateral_anchors, lateral_openings
from mundus.dev.nav.parallax import blocked_stretches, land, parallax_risks
from mundus.dev.nav.step import Probe
from mundus.dev.nav.uncertainty import max_sliding_yaw_deficit
from mundus.dev.render import batching
from mundus.dev.render.cubemap import CubemapRenderer, RasterMeta
from mundus.dev.render.frame import WalkDirection
from mundus.dev.render.types import RenderBundle


class _Room(CubemapRenderer):
    def __init__(self) -> None:
        super().__init__(
            torch.nn.ParameterDict(
                {
                    "means": torch.zeros(1, 3),
                    "sh0": torch.zeros(1, 1, 3),
                    "shN": torch.zeros(1, 0, 3),
                }
            )
        )

    def _rasterize(
        self,
        c2w: torch.Tensor,
        intrinsics: torch.Tensor,
        width: int,
        height: int,
        *,
        override_color: torch.Tensor | None = None,
        render_mode: str = "RGB+ED",
    ) -> tuple[torch.Tensor, torch.Tensor, RasterMeta]:
        rendered = torch.zeros((len(c2w), height, width, 4), device=self.device)
        alpha = torch.ones((len(c2w), height, width, 1), device=self.device)
        pole = int(width / 2 + 0.9 * width / 2)
        for index, forward in enumerate(c2w[:, :3, 2]):
            if forward[0] > 0.5:
                rendered[index, ..., 3] = 2.0
            elif forward[0] < -0.5:
                alpha[index] = 0.0
            else:
                rendered[index, ..., 3] = 3.0
                rendered[index, :, pole, 3] = 0.5
        return rendered, alpha, {}


def test_lateral_anchors_reach_half_of_each_walked_trunk() -> None:
    anchors = lateral_anchors({"POS_Z": 2.4, "NEG_Z": 0.9})
    assert anchors[0] == ("POS_Z", 0.0)
    assert max(tz for trunk, tz in anchors if trunk == "POS_Z") == pytest.approx(1.2)
    assert max(tz for trunk, tz in anchors if trunk == "NEG_Z") == pytest.approx(0.4)
    assert len(anchors) == 1 + 12 + 4


@pytest.mark.parametrize("depth", [np.ones((4, 7)), np.zeros((4, 8)), np.full((4, 8), np.inf)])
def test_invalid_radial_support_cannot_start_a_walk(depth: np.ndarray) -> None:
    with pytest.raises(InvalidNavigationError):
        nav_geometry(depth)


@pytest.fixture
def _fixed_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    def probe(step, limit):
        step(0, 1)
        return 2

    monkeypatch.setattr(batching, "_probe_batch_size", probe)


@pytest.mark.usefixtures("_fixed_batch")
def test_lateral_opening_is_the_nearest_surface_in_the_body_tube() -> None:
    body, margin = 0.15, 0.3
    openings = lateral_openings(_Room(), ["POS_X", "NEG_X", "POS_Z"], [[0.0, 0.0, 0.0]], body, margin, res=64)
    assert openings[0, 0] == pytest.approx(2.0 - margin)
    assert openings[1, 0] == constants.LATERAL_FAR
    assert openings[2, 0] == pytest.approx(3.0 - margin)


@pytest.mark.usefixtures("_fixed_batch")
def test_one_missing_face_has_parallax_proportional_to_step_length() -> None:
    principal, total, embedded = parallax_risks(_Room(), "POS_Z", 0.0, [0.1, 0.2], res=32)

    assert principal[0] > 0.0
    assert principal[1] == pytest.approx(2 * principal[0])
    assert total == principal
    assert embedded == [0.0, 0.0]


def _planner() -> planner.Planner:
    return planner.Planner(
        _Room(),
        torch.ones((8, 16)),
        dict.fromkeys(planner.TRUNKS, 10.0),
        list(planner.TRUNKS),
        reach=2.6,
    )


def _walk(
    monkeypatch: pytest.MonkeyPatch,
    iters: int,
    steps: dict[str, float],
    openings: dict[str, float],
) -> list[WalkDirection]:
    def distances(renderer, directions, centres, *body):
        return torch.tensor([[openings[direction]] * len(centres) for direction in directions])

    def advance(renderer, radial, direction, *args, **kwargs):
        return steps[direction]

    monkeypatch.setattr(planner, "adaptive_step", advance)
    monkeypatch.setattr(planner, "lateral_openings", distances)
    monkeypatch.setattr(planner.Planner, "_limit", lambda self, direction, start, step, anchor, probe: step)
    route = _planner()
    walked: list[WalkDirection] = []
    for index in range(1, iters + 1):
        decision = route.decide(lambda: None, iters - index + 1)
        if decision is None:
            break
        route.apply(decision)
        walked.append(decision["direction"])
    return walked


def test_short_steps_keep_an_iteration_for_the_back_trunk_and_each_open_side(monkeypatch: pytest.MonkeyPatch) -> None:
    steps = {"POS_Z": 0.1, "NEG_Z": 0.6, "POS_X": 0.6, "NEG_X": 0.6}
    walked = _walk(monkeypatch, 10, steps, {"NEG_Z": 4.0, "POS_X": 3.0, "NEG_X": 2.0})
    assert walked == ["POS_Z"] * 7 + ["NEG_Z", "POS_X", "NEG_X"]


def test_full_steps_walk_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    steps = {"POS_Z": 0.6, "NEG_Z": 0.6, "POS_X": 0.6, "NEG_X": 0.6}
    walked = _walk(monkeypatch, 10, steps, {"NEG_Z": 4.0, "POS_X": 3.0, "NEG_X": 3.0})
    assert walked == ["POS_Z"] * 4 + ["NEG_Z"] * 4 + ["POS_X", "NEG_X"]


def test_closed_sides_and_failing_directions_give_their_iteration_back(monkeypatch: pytest.MonkeyPatch) -> None:
    steps = {"POS_Z": 0.1, "NEG_Z": 0.6, "POS_X": 0.6, "NEG_X": 0.6}
    closed = _walk(monkeypatch, 10, steps, {"NEG_Z": 4.0, "POS_X": 0.5, "NEG_X": 0.5})
    assert closed == ["POS_Z"] * 9 + ["NEG_Z"]
    blocked = {"POS_Z": 0.1, "NEG_Z": 0.0, "POS_X": 0.0, "NEG_X": 0.6}
    blocked_back = _walk(monkeypatch, 10, blocked, {"NEG_Z": 4.0, "POS_X": 3.0, "NEG_X": 2.0})
    assert blocked_back == ["POS_Z"] * 9 + ["NEG_X"]


def test_a_tight_budget_goes_forward_first_then_to_the_most_open(monkeypatch: pytest.MonkeyPatch) -> None:
    steps = {"POS_Z": 0.1, "NEG_Z": 0.1, "POS_X": 0.1, "NEG_X": 0.1}
    assert _walk(monkeypatch, 2, steps, {"NEG_Z": 2.0, "POS_X": 5.0, "NEG_X": 1.5}) == ["POS_Z", "POS_X"]
    assert _walk(monkeypatch, 3, steps, {"NEG_Z": 3.0, "POS_X": 1.2, "NEG_X": 6.0}) == ["POS_Z", "NEG_X", "NEG_Z"]


def test_a_step_under_the_minimum_ends_its_direction(monkeypatch: pytest.MonkeyPatch) -> None:
    steps = {"POS_Z": 0.6, "NEG_Z": 0.046, "POS_X": 0.6, "NEG_X": 0.6}
    walked = _walk(monkeypatch, 10, steps, {"NEG_Z": 4.0, "POS_X": 3.0, "NEG_X": 2.0})
    assert walked == ["POS_Z"] * 4 + ["POS_X", "NEG_X"]


DELTAS = [round(0.05 * k, 2) for k in range(1, 13)]


def _embedded(*risks: float) -> list[float]:
    return [risk * constants.CLEARANCE_MAX_FRACTION for risk in risks]


def test_a_step_never_lands_inside_an_obstacle_it_may_cross() -> None:
    blocked = blocked_stretches(DELTAS, _embedded(2.1, 9.5, 29, 44, 51, 24, 7, 2.9, 0, 0, 0, 0))
    assert blocked == [(0.0, 0.5)]
    assert land(0.6, blocked) == 0.6
    assert land(0.19, blocked) == 0.0


def test_a_wall_stops_the_step_before_it() -> None:
    blocked = blocked_stretches(DELTAS, _embedded(0, 0, 0, 0, 0, 0.5, 4, 10, 20, 30, 40, 50))
    assert land(0.6, blocked) == 0.29


def test_a_graze_the_body_comes_out_of_blocks_nothing() -> None:
    assert blocked_stretches(DELTAS, _embedded(1.1, 1.05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)) == []


def test_a_pocket_narrower_than_the_minimum_step_belongs_to_the_obstacle() -> None:
    blocked = blocked_stretches(DELTAS, _embedded(5, 8, 10, 8, 0, 0.5, 4, 10, 20, 30, 40, 50))
    assert blocked == [(0.0, 0.65)]
    assert land(0.34, blocked) == 0.0


def test_worst_face_limit_avoids_blocked_landings(monkeypatch: pytest.MonkeyPatch) -> None:
    route = _planner()
    attempts: list[float] = []
    probe: Probe = {"clearance_blocked": [(0.3, 0.6)]}

    def render(faces, direction, tz, res, anchor):
        attempts.append(tz)
        alpha = np.ones((10, 10), dtype=np.float32)
        alpha[: 3 if tz > 1.3 else 2] = 0
        bundle = RenderBundle(np.zeros((10, 10, 3)), alpha, np.ones_like(alpha), np.eye(4), np.eye(3))
        return {face.name: bundle for face in faces}

    monkeypatch.setattr(route.renderer, "render_faces", render)
    step = route._limit("POS_Z", 1.0, 0.6, None, probe)

    assert step == 0.3
    assert attempts == [1.6, 1.3]
    assert probe.get("worst_mask") == 0.2


def test_yaw_deficit_window_wraps_around_the_seam() -> None:
    alpha = torch.ones(8, 16)
    alpha[:, :2] = alpha[:, -2:] = 0

    assert max_sliding_yaw_deficit(alpha) == 1.0


def test_branch_anchor_stays_on_the_walked_trunk_after_apply() -> None:
    route = _planner()
    trunk: planner.Decision = {"direction": "NEG_Z", "tz": 1.2, "step": 0.6, "probe": {}}
    branch: planner.Decision = {
        "direction": "POS_X",
        "tz": 0.4,
        "step": 0.4,
        "anchor_dir": "NEG_Z",
        "anchor_tz": 0.6,
        "opening": 1.1,
        "probe": {},
    }
    route.apply(trunk)

    route.apply(branch)

    assert route.anchor(trunk) is None
    assert route.anchor(branch) == pytest.approx([0.0, 0.0, -0.6])
    assert route.accumulated == {"POS_Z": 0.0, "NEG_Z": 1.2}
    assert route.branches_done == {"POS_X"}
