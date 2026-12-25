"""A follow step walks its path as one line: through its points without stopping, at each leg's speed, finishing at the last point."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rclpy")
pytest.importorskip("py_trees")

from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.core.agents.types import AgentType
from arena_humansim.utils.scenario import ModuleConfig, ScenarioConfig, SimulationParams
from arena_humansim.utils.scenario_loader import converter
from arena_humansim_msgs.msg import AgentState as AgentStateMsg
from arena_humansim_msgs.srv import SpawnAgents
from arena_humansim_msgs.msg import Pose2D

from tests.integration._helpers import build_manager

PATH = [{"x": 4.0, "y": 0.0}, {"x": 8.0, "y": 1.0}, {"x": 12.0, "y": 0.0, "speed": 0.6}]


def _follower(sequence: dict) -> AgentType:
    return converter.structure({"name": "follower", "mode": "behavior_tree", "initial_sequence": "walk", "sequences": {"walk": sequence}}, AgentType)


def _manager(name: str, sequence: dict) -> AgentManager:
    scenario = ScenarioConfig(name=name, simulation=SimulationParams(seed=2, dt=0.05, bt_tick_interval=1, max_ticks=2000), modules=ModuleConfig(local_planner="straight"), agent_types={"follower": _follower(sequence)})
    return build_manager(scenario, node_name=name)


def _spawn(mgr: AgentManager) -> int:
    msg = AgentStateMsg()
    msg.pose = Pose2D(x=0.0, y=0.0, theta=0.0)
    msg.desired_velocity = 1.2
    msg.agent_type = "follower"
    response = mgr._spawn_agents_callback(SpawnAgents.Request(agents=[msg]), SpawnAgents.Response())
    assert response.success
    return int(response.spawned_ids[0])


def _walk(mgr: AgentManager, aid: int, ticks: int) -> np.ndarray:
    track = []
    for _ in range(ticks):
        mgr.tick()
        if aid not in mgr._agents:
            break
        track.append(mgr._pool.pos[mgr._pool.idx(aid)].copy())
    return np.array(track)


def test_follow_passes_its_points_without_stopping_and_slows_on_a_slow_leg(rclpy_context: object) -> None:
    mgr = _manager("follow_passes_points", {"steps": {"follow": {"kind": "follow", "path": PATH, "lookahead": 0.5}}})
    aid = _spawn(mgr)
    track = _walk(mgr, aid, 600)
    track = track[: int(np.argmax(track[:, 0] > 11.8)) + 1]
    speed = np.hypot(*np.diff(track, axis=0).T) / mgr._dt
    cruising = speed[(track[1:, 0] > 2.0) & (track[1:, 0] < 7.5)]
    slow = speed[(track[1:, 0] > 9.0) & (track[1:, 0] < 11.0)]
    assert cruising.min() > 1.0
    assert slow.max() < 0.7
    assert np.hypot(*(track[-1] - [12.0, 0.0])) < 0.25
    mgr.destroy_node()


def test_unknown_follow_fields_and_negative_arrive_are_refused() -> None:
    with pytest.raises(ValueError, match="unknown follow step fields"):
        _follower({"steps": {"follow": {"kind": "follow", "path": PATH, "speed": 1.0}}})
    with pytest.raises(ValueError, match="arrive"):
        _follower({"steps": {"follow": {"kind": "follow", "path": PATH, "arrive": -1.0}}})
    with pytest.raises(ValueError, match="non-empty"):
        _follower({"steps": {"follow": {"kind": "follow", "path": []}}})


def test_then_leave_despawns_the_walker_at_its_path_end(rclpy_context: object) -> None:
    mgr = _manager("follow_then_leave", {"steps": {"follow": {"kind": "follow", "path": PATH, "arrive": 0.5}}, "then": "leave"})
    aid = _spawn(mgr)
    track = _walk(mgr, aid, 600)
    assert aid not in mgr._agents
    assert np.hypot(*(track[-1] - [12.0, 0.0])) < 0.6
    mgr.destroy_node()


def test_a_walker_without_leave_stays(rclpy_context: object) -> None:
    mgr = _manager("follow_stays", {"steps": {"follow": {"kind": "follow", "path": PATH, "arrive": 0.5}}})
    aid = _spawn(mgr)
    _walk(mgr, aid, 600)
    assert aid in mgr._agents
    mgr.destroy_node()


def test_a_types_own_leave_sequence_runs_instead_of_despawning(rclpy_context: object) -> None:
    sequences = {"walk": {"steps": {"follow": {"kind": "follow", "path": PATH, "arrive": 0.5}}, "then": "leave"}, "leave": {"steps": {"back": {"kind": "follow", "path": [{"x": 6.0, "y": 0.0}], "arrive": 0.5}}}}
    agent_type = converter.structure({"name": "follower", "mode": "behavior_tree", "initial_sequence": "walk", "sequences": sequences}, AgentType)
    scenario = ScenarioConfig(name="own_leave", simulation=SimulationParams(seed=2, dt=0.05, bt_tick_interval=1, max_ticks=2000), modules=ModuleConfig(local_planner="straight"), agent_types={"follower": agent_type})
    mgr = build_manager(scenario, node_name="follow_own_leave")
    aid = _spawn(mgr)
    track = _walk(mgr, aid, 600)
    assert aid in mgr._agents
    assert track[:, 0].max() > 11.0
    assert track[-1, 0] < 7.0
    mgr.destroy_node()


def test_end_after_ends_the_walk_on_time_wherever_the_walker_is(rclpy_context: object) -> None:
    mgr = _manager("follow_end_after", {"steps": {"follow": {"kind": "follow", "path": PATH, "end_after": 3.0}}, "then": "leave"})
    aid = _spawn(mgr)
    track = _walk(mgr, aid, 600)
    assert aid not in mgr._agents
    assert len(track) == round(3.0 / mgr._dt)
    assert track[-1, 0] < 5.0
    mgr.destroy_node()


def _robot(mgr: AgentManager, x: float, y: float) -> None:
    msg = AgentStateMsg()
    msg.kind = AgentStateMsg.KIND_ROBOT
    msg.pose = Pose2D(x=x, y=y, theta=0.0)
    msg.radius = 0.3
    msg.policy = "straight"
    msg.agent_type = "robot"
    assert mgr._spawn_agents_callback(SpawnAgents.Request(agents=[msg]), SpawnAgents.Response()).success


@pytest.mark.parametrize(("factor", "fastest"), [(0.5, 0.65), (1.0, 1.25)])
def test_yield_scales_the_leg_speed_while_a_robot_is_close_ahead(rclpy_context: object, factor: float, fastest: float) -> None:
    mgr = _manager(f"follow_yield_{int(factor * 10)}", {"steps": {"follow": {"kind": "follow", "path": [{"x": 8.0, "y": 0.0}], "yield": {"within": 2.0, "factor": factor}}}})
    _robot(mgr, 1.5, 1.0)
    aid = _spawn(mgr)
    track = _walk(mgr, aid, 20)
    speed = np.hypot(*np.diff(track, axis=0).T) / mgr._dt
    assert speed[-5:].max() < fastest
    assert speed[-5:].max() > fastest - 0.25
    mgr.destroy_node()


def test_negative_end_after_is_refused() -> None:
    with pytest.raises(ValueError, match="end_after"):
        _follower({"steps": {"follow": {"kind": "follow", "path": PATH, "end_after": -1.0}}})


def test_malformed_yield_is_refused() -> None:
    with pytest.raises(ValueError, match="yield"):
        _follower({"steps": {"follow": {"kind": "follow", "path": PATH, "yield": {"within": 0.0, "factor": 0.5}}}})
    with pytest.raises(ValueError, match="yield"):
        _follower({"steps": {"follow": {"kind": "follow", "path": PATH, "yield": {"within": 1.0}}}})
