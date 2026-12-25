"""A tick waits for the robot poses that belong to it."""

from __future__ import annotations

from collections.abc import Callable

import pytest

pytest.importorskip("rclpy")

from arena_humansim_msgs.msg import AgentState, AgentStates
from arena_humansim_msgs.msg import Pose2D
from rclpy.parameter import Parameter
from rosgraph_msgs.msg import Clock

from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.utils.scenario import ModuleConfig, ScenarioConfig, SimulationParams

NS = 1_000_000_000
STEP_NS = 33_300_000
EPOCH_NS = 7 * NS
ROBOT = 4242
DT = 0.05
ROBOT_SPEED = 0.1 / (STEP_NS / NS)


def _clock(step: int) -> Clock:
    msg = Clock()
    msg.clock.sec, msg.clock.nanosec = divmod(EPOCH_NS + step * STEP_NS, NS)
    return msg


def _feed(mgr: AgentManager, step: int) -> None:
    msg = AgentStates()
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(EPOCH_NS + step * STEP_NS, NS)
    msg.agents.append(AgentState(agent_id=ROBOT, pose=Pose2D(x=step / 10, y=0.0, theta=0.0), radius=0.3))
    mgr._world_state_callback(msg)


def _robot_x(mgr: AgentManager) -> float:
    return float(mgr._pool.pos[mgr._pool.idx(mgr._external_entities[ROBOT].agent_id), 0])


@pytest.fixture
def manager(manager_factory: Callable[..., AgentManager]) -> AgentManager:
    scenario = ScenarioConfig(simulation=SimulationParams(dt=DT), modules=ModuleConfig())
    mgr = manager_factory(scenario, node_name="world_state_hold", extra_params=[Parameter("mode", Parameter.Type.STRING, "subsystem")])
    for step in range(-4, 1):
        _feed(mgr, step)
    mgr._subsystem_timer_callback(_clock(0))
    assert mgr._tick_count == 1
    return mgr


def test_a_tick_waits_for_the_pose_before_it_and_uses_no_later_one(manager: AgentManager) -> None:
    manager._subsystem_timer_callback(_clock(1))
    manager._subsystem_timer_callback(_clock(2))
    assert manager._tick_count == 1
    _feed(manager, 1)
    assert manager._tick_count == 2
    assert _robot_x(manager) == pytest.approx(0.1 + ROBOT_SPEED * DT)


def test_the_crowd_does_not_depend_on_when_the_poses_arrive(manager: AgentManager) -> None:
    for step in (1, 2):
        _feed(manager, step)
    manager._subsystem_timer_callback(_clock(2))
    assert manager._tick_count == 2
    assert _robot_x(manager) == pytest.approx(0.1 + ROBOT_SPEED * DT)


def test_a_silent_feed_costs_one_wait(manager: AgentManager) -> None:
    manager._subsystem_timer_callback(_clock(2))
    assert manager._tick_count == 1
    manager._world_state_missing()
    assert (manager._tick_count, manager._world_states_missed) == (2, 1)
    manager._subsystem_timer_callback(_clock(4))
    assert manager._tick_count == 3


def test_a_reset_drops_the_held_tick(manager: AgentManager) -> None:
    manager._subsystem_timer_callback(_clock(2))
    manager._hold_clock()
    _feed(manager, 1)
    assert manager._tick_count == 1
