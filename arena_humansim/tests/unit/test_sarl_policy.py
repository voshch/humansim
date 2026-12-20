"""SARL's choice of an action by the reward and the discounted value of its next state."""

from __future__ import annotations

import math
from collections.abc import Callable

import attrs
import numpy as np
import pytest

from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.utils.types import Pose2D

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


def test_every_agent_chooses_from_its_own_speeds(agent_factory: Callable[..., BaseAgent]) -> None:
    planner = _planner(lambda rows: rows[:, 0, 4:5])
    agents = []
    for agent_id, speed in ((1, 0.6), (2, 1.4)):
        agent = agent_factory(agent_id=agent_id, x=0.0, y=10.0 * agent_id)
        agent.params = attrs.evolve(agent.params, desired_velocity=speed)
        agents.append(agent)
    chosen = planner.compute(agents, {a.state.agent_id: Pose2D(x=30.0, y=a.state.pose.y, theta=0.0) for a in agents})
    assert [math.hypot(*chosen[k]) for k in (1, 2)] == pytest.approx([0.6, 1.4], rel=1e-5)


def test_a_lone_robot_sees_an_absent_human_as_far_behind_as_the_training_knew(agent_factory: Callable[..., BaseAgent]) -> None:
    seen = []
    planner = _planner(lambda rows: (seen.append(rows), _flat(rows))[1])
    planner.compute([agent_factory(agent_id=1, x=0.0, y=0.0)], {1: Pose2D(x=0.0, y=9.0, theta=0.0)})
    ahead, beside = seen[0][0, 0, 6:8].tolist()
    assert (ahead, beside) == pytest.approx((-14.0, 0.0), abs=1e-4)


def test_unicycle_turns_by_at_most_an_eighth_of_a_circle_per_decision(agent_factory: Callable[..., BaseAgent]) -> None:
    planner = _planner(lambda rows: rows[:, 0, 4:5] - rows[:, 0, 2:3].abs())
    planner.apply_policy_params('{"action_space": "unicycle"}')
    agent = agent_factory(agent_id=1, x=0.0, y=0.0)
    agent.params = attrs.evolve(agent.params, desired_velocity=1.0)
    goals = {1: Pose2D(x=-9.0, y=0.0, theta=0.0)}
    headings = [math.atan2(*reversed(planner.compute([agent], goals, dt=0.05)[1])) for _ in range(25)]
    moving = [abs(h) for h in headings[15:]]
    assert planner._theta[1] == pytest.approx(math.pi, abs=1e-6) or planner._theta[1] == pytest.approx(-math.pi, abs=1e-6)
    assert moving == pytest.approx([math.pi] * 10, abs=1e-6)
