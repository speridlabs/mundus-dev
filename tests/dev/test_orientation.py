from dataclasses import replace

import numpy as np
import torch

from mundus.dev.nav import orientation as O
from mundus.dev.nav.directions import open_heading
from mundus.dev.nav.geom import NavGeometry
from mundus.dev.nav.planner import Planner


def _box(height: int, front: float, back: float, side: float, floor: float = 0.3, ceiling: float = 1.0) -> np.ndarray:
    rays = O.erp_rays(height, 2 * height)
    with np.errstate(divide="ignore", invalid="ignore"):
        hits = (
            np.where(rays[..., 2] > 0, front / rays[..., 2], np.inf),
            np.where(rays[..., 2] < 0, -back / rays[..., 2], np.inf),
            side / np.abs(rays[..., 0]),
            np.where(rays[..., 1] > 0, floor / rays[..., 1], np.inf),
            np.where(rays[..., 1] < 0, -ceiling / rays[..., 1], np.inf),
        )
    return np.minimum.reduce(hits).astype(np.float32)


def _candidate(yaw: float, support: float, reach: float, clearance: float) -> O.CandidateScore:
    score = O.HeadingScore(
        yaw % 360.0,
        support >= 0.86,
        support,
        0.0,
        1.0,
        clearance,
        reach,
        min(reach, clearance) * support,
        "ok",
    )
    return O.CandidateScore(yaw, (yaw + 180.0) % 360.0 - 180.0, score.score, score, score)


class _Ground:
    def __init__(self, walkable: bool) -> None:
        self.walkable = walkable

    def admissible(self, yaw_deg: float, terrain: bool = False) -> bool:
        return self.walkable


def test_one_doubtful_footprint_point_does_not_cut_the_floor() -> None:
    distance = O.normalize_distance(_box(512, 6.0, 6.0, 6.0))
    normals = O.radial_normals(distance)
    floor = O.estimate_floor(distance, normals)
    config = O.OrientationConfig()
    assert O._score_heading(distance, normals, floor, 0.0, config).admissible
    point = np.array([config.body_radius_floor_heights * floor, floor, config.path_start_floor_heights * floor])
    direction = point / np.linalg.norm(point)
    height, width = distance.shape
    row = int((np.arcsin(direction[1]) / np.pi + 0.5) * height)
    col = int((np.arctan2(direction[0], direction[2]) / (2 * np.pi) + 0.5) * width)
    doubtful = normals.copy()
    doubtful[row - 2 : row + 3, col - 2 : col + 3] = (1.0, 0.0, 0.0)
    tolerant = O._score_heading(distance, doubtful, floor, 0.0, config)
    strict_config = replace(config, step_support_min=config.support_fraction_min)
    strict = O._score_heading(distance, doubtful, floor, 0.0, strict_config)
    assert tolerant.admissible
    assert tolerant.supported_reach_floor_heights > 1.0
    assert not strict.admissible
    assert strict.supported_reach_floor_heights == 0.0


def test_the_opening_stage_keeps_the_strict_continuity() -> None:
    walkability = O.Walkability(_box(512, 6.0, 6.0, 6.0))
    assert walkability.config.step_support_min == walkability.config.support_fraction_min


def test_the_front_is_kept_unless_its_floor_is_clearly_bad() -> None:
    config = O.OrientationConfig()
    assert O._front_walkable(_candidate(6.0, 0.77, 1.14, 2.71), config)
    assert not O._front_walkable(_candidate(-39.0, 0.12, 0.55, 0.64), config)
    assert not O._front_walkable(_candidate(6.0, 0.77, 0.6, 2.71), config)


def test_the_forward_trunk_faces_the_sense_with_half_again_the_room() -> None:
    geo: NavGeometry = {"min_radius": 0.3, "search_radius": 10.0}
    corridor = torch.from_numpy(_box(256, 1.0, 3.0, 0.5))
    flipped = open_heading(corridor, geo, 0.0, False, _Ground(True))
    assert flipped["open_reason"] == "open_sense"
    assert abs(abs(flipped["open_yaw_deg"]) - 180.0) < 1e-6
    assert open_heading(corridor, geo, 0.0, False, _Ground(False))["open_reason"] == "structure_kept"
    close = open_heading(torch.from_numpy(_box(256, 1.0, 1.3, 0.5)), geo, 0.0, False, _Ground(True))
    assert close["open_reason"] == "structure_kept"
    assert close["open_yaw_deg"] == 0.0


def test_planner_keeps_the_scaled_room_and_turns_towards_the_long_corridor() -> None:
    radial = torch.from_numpy(_box(128, 1.0, 3.0, 0.5))
    world = torch.nn.ParameterDict({"means": torch.zeros(1, 3)})

    planner = Planner.create(radial, world)

    assert planner.renderer.splats is world
    torch.testing.assert_close(planner.radial, radial)
    assert planner.free["POS_Z"] > 2.5
    assert planner.free["NEG_Z"] < 1.0
    assert planner.reach == 2.0
