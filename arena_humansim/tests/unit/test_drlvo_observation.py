"""DRL-VO's scan as its training lidar gave it: the front 180 degrees, 0 where nothing returns."""

from __future__ import annotations

import math

import numpy as np
import pytest

from arena_humansim.local_planner.robot.drlvo.obs import ScanHistory, assemble_observation, synthesize_lidar
from arena_humansim.utils.types import AgentState, Pose2D

NO_WALLS = (np.empty((0, 2)), np.empty((0, 2)))


def _scan(yaw: float, people: list[tuple[float, float]]) -> np.ndarray:
    return synthesize_lidar(1.0, 2.0, yaw, *NO_WALLS, np.array(people, dtype=np.float64).reshape(-1, 2) + (1.0, 2.0), np.full(len(people), 0.35))


@pytest.mark.parametrize(("bearing", "beam"), [(-80.0, 40), (-45.0, 180), (0.0, 360), (80.0, 679)])
def test_a_person_returns_on_the_beams_of_its_bearing(bearing: float, beam: int) -> None:
    yaw = 0.7
    a = yaw + math.radians(bearing)
    scan = _scan(yaw, [(5.0 * math.cos(a), 5.0 * math.sin(a))])
    assert scan[beam] == pytest.approx(4.65, abs=0.01)
    assert np.count_nonzero(scan) == pytest.approx(2 * math.degrees(math.asin(0.35 / 5.0)) * 719 / 180, abs=1.5)


def test_a_person_behind_returns_nothing() -> None:
    assert not _scan(0.0, [(-2.0, 0.0)]).any()


@pytest.mark.parametrize(("bearing", "gated"), [(0.0, True), (40.0, True), (90.0, False), (180.0, False)])
def test_only_people_in_the_front_quarter_hold_the_robot(bearing: float, gated: bool) -> None:
    a = math.radians(bearing)
    near = AgentState(agent_id=2, pose=Pose2D(x=0.7 * math.cos(a), y=0.7 * math.sin(a), theta=0.0), velocity=(0.0, 0.0), desired_velocity=1.0)
    _, min_scan = assemble_observation(0.0, 0.0, 0.0, (5.0, 0.0), *NO_WALLS, [near], 0.35, ScanHistory(), 1)
    assert (min_scan <= 0.4) == gated


def test_a_person_returns_as_far_as_the_training_lidar_reached() -> None:
    assert _scan(0.0, [(25.0, 0.0)])[360] == pytest.approx(24.65, abs=0.01)
