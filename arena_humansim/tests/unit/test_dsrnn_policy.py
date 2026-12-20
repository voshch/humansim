"""The slots DSRNN's recurrent states belong to."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.utils.types import AgentState, BeliefState, Pose2D

def _observe(agent: BaseAgent, people: dict[int, tuple[float, float]], velocity: tuple[float, float] = (0.0, 0.0)) -> None:
    agent.belief = BeliefState(agent_id=agent.state.agent_id)
    agent.belief.observed_agents = [AgentState(agent_id=k, pose=Pose2D(x=x, y=y, theta=0.0), velocity=velocity, desired_velocity=1.0) for k, (x, y) in people.items()]


def test_a_person_keeps_its_slot_when_another_comes_closer(agent_factory: Callable[..., BaseAgent]) -> None:
    from arena_humansim.local_planner.robot.dsrnn.obs import HumanSlots

    agent = agent_factory(agent_id=1, x=1.0, y=0.0)
    slots = HumanSlots(3)
    _observe(agent, {7: (2.0, 0.0), 8: (4.0, 0.0)})
    slots.update(agent, 0.1)
    assert slots.edges(agent) == pytest.approx(np.array([[1.0, 0.0], [3.0, 0.0], [15.0, 15.0]]))
    _observe(agent, {7: (5.0, 0.0), 8: (3.0, 0.0)})
    slots.update(agent, 0.1)
    assert slots.edges(agent) == pytest.approx(np.array([[4.0, 0.0], [2.0, 0.0], [15.0, 15.0]]))


def test_an_unseen_person_walks_on_until_its_slot_is_needed(agent_factory: Callable[..., BaseAgent]) -> None:
    from arena_humansim.local_planner.robot.dsrnn.obs import HumanSlots

    agent = agent_factory(agent_id=1, x=0.0, y=0.0)
    slots = HumanSlots(2)
    _observe(agent, {7: (2.0, 0.0)}, velocity=(1.0, 0.5))
    slots.update(agent, 0.1)
    _observe(agent, {})
    slots.update(agent, 0.1)
    assert slots.edges(agent)[0] == pytest.approx((2.1, 0.05))
    _observe(agent, {8: (3.0, 0.0), 9: (4.0, 0.0)})
    slots.update(agent, 0.1)
    assert slots.edges(agent)[:, 0] == pytest.approx([4.0, 3.0])
