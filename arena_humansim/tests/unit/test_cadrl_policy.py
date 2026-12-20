"""CADRL against its authors' order of the other agents."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.utils.types import AgentState, BeliefState, Pose2D

pytest.importorskip("torch")


def _observer(agent_factory: Callable[..., BaseAgent], others: list[tuple[float, float]]) -> BaseAgent:
    agent = agent_factory(agent_id=1, x=0.0, y=0.0)
    agent.belief = BeliefState(agent_id=1)
    agent.belief.observed_agents = [AgentState(agent_id=k + 2, pose=Pose2D(x=x, y=y, theta=0.0), velocity=(0.0, 0.0), desired_velocity=1.0) for k, (x, y) in enumerate(others)]
    return agent


def test_the_nearest_agents_come_last(agent_factory: Callable[..., BaseAgent]) -> None:
    from arena_humansim.local_planner.robot.cadrl.obs import OTHER_AVG, OTHER_STD, build_observation

    _, sequence, count = build_observation(_observer(agent_factory, [(2.0, 0.0), (5.0, 0.0), (3.0, 0.0)]), Pose2D(x=8.0, y=0.0, theta=0.0), 2)
    assert count == 2
    assert (sequence[:count] * OTHER_STD + OTHER_AVG)[:, 0] == pytest.approx([3.0, 2.0])
