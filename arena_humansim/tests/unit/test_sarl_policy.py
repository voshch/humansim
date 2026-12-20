"""SARL's choice of an action by the reward and the discounted value of its next state."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _planner(value: Callable[[object], object]) -> object:
    from arena_humansim.local_planner.robot.sarl.planner import SARLPlanner

    planner = SARLPlanner()
    planner._torch, planner._device, planner._model = torch, torch.device("cpu"), value
    return planner


def _flat(rows: object) -> object:
    return torch.zeros(rows.shape[0], 1)


def test_step_reward_is_crowdnavs() -> None:
    from arena_humansim.local_planner.robot.sarl.planner import _step_reward

    xs = [0.0, 1.0, 2.0, 3.0]
    states = np.array([[x, 0.0, 0.0, 0.0, 0.3, 3.1, 0.0, 1.0, 0.0] for x in xs])
    humans = np.array([[0.0, 0.5, 0.0, 0.0, 0.3], [1.0, 0.7, 0.0, 0.0, 0.3]])
    assert _step_reward(states, humans, 0.25) == pytest.approx([-0.25, (0.1 - 0.2) * 0.5 * 0.25, 0.0, 1.0])


def test_a_collision_loses_against_an_equal_value() -> None:
    planner = _planner(_flat)
    me = (0.0, 0.0, 0.0, 0.0, 0.3, 4.0, 0.0, 1.0, 0.0)
    ahead = [(0.82, 0.0, 0.0, 0.0, 0.3)]
    for action in planner._action_space_for(1.0):
        chosen = planner._best_action(me, np.array([(1.0, 0.0), action]), ahead)
        if math.hypot(0.82 - 0.25 * action[0], 0.25 * action[1]) - 0.6 > 0.2:
            assert chosen == pytest.approx(tuple(action))
