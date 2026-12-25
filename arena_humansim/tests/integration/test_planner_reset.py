"""A walker of the next episode, or under a freed id, starts from nothing its local planner kept for an earlier one."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable

import numpy as np
import pytest

from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.utils.scenario import ScenarioConfig
from arena_humansim_msgs.msg import AgentState as AgentStateMsg
from arena_humansim_msgs.msg import Waypoint as WaypointMsg
from arena_humansim_msgs.msg import Waypoints as WaypointsMsg
from arena_humansim_msgs.srv import RemoveAgents, SpawnAgents
from arena_humansim_msgs.msg import Pose2D as RosPose2D
from rclpy.parameter import Parameter

Spec = tuple[int, float, float, float, float]

_FIRST: list[Spec] = [(1, 0.0, 0.0, 6.0, 0.5), (2, 6.0, 0.4, 0.0, 0.0), (3, 3.0, -3.0, 3.0, 3.0)]
_SECOND: list[Spec] = [(1, 0.0, 1.0, 6.0, 1.0), (2, 6.0, 1.2, 0.0, 0.8), (3, 3.0, 4.0, 3.0, -2.0)]
_TICKS = 60

_NEEDS = {"nsp": ("torch",), "socialgail": ("torch", "torch_geometric"), "sarl": ("torch",), "dsrnn": ("torch",), "drlvo": ("torch", "stable_baselines3")}
_PLANNERS = ["hsfm", "mppi", "nsp", "socialgail", "sarl", "dsrnn", "drlvo"]


def _available(planner: str) -> bool:
    return all(importlib.util.find_spec(module) is not None for module in _NEEDS.get(planner, ()))


def _spawn(mgr: AgentManager, specs: list[Spec]) -> None:
    req = SpawnAgents.Request()
    for aid, x, y, gx, gy in specs:
        msg = AgentStateMsg()
        msg.agent_id = aid
        msg.pose = RosPose2D(x=x, y=y, theta=0.0)
        msg.desired_velocity = 1.2
        msg.radius = 0.3
        msg.agent_type = "adult"
        wp = WaypointMsg()
        wp.pose = RosPose2D(x=gx, y=gy, theta=0.0)
        wp.radius = 0.3
        msg.waypoints = WaypointsMsg(points=[wp], mode=WaypointsMsg.MODE_ONCE)
        req.agents.append(msg)
    mgr._spawn_agents_callback(req, SpawnAgents.Response())


def _walk(mgr: AgentManager, ids: list[int]) -> np.ndarray:
    pool = mgr._pool
    rows = []
    for _ in range(_TICKS):
        mgr.tick()
        rows.append([[*pool.pos[pool.idx(aid)], pool.theta[pool.idx(aid)]] for aid in ids])
    return np.array(rows)


def _engines(planner: str, manager_factory: Callable[..., AgentManager], scenario: ScenarioConfig) -> tuple[AgentManager, AgentManager]:
    if not _available(planner):
        pytest.skip(f"{planner} needs {_NEEDS[planner]}")
    if planner == "socialgail":
        from arena_humansim.local_planner.socialgail.planner import _try_import_torch

        try:
            _try_import_torch()
        except ImportError as e:
            pytest.skip(str(e))
    params = [Parameter("local_planner", Parameter.Type.STRING, planner)]
    return manager_factory(scenario, node_name=f"chained_{planner}", extra_params=params), manager_factory(scenario, node_name=f"fresh_{planner}", extra_params=params)


@pytest.mark.parametrize("planner", _PLANNERS)
def test_the_next_episode_walks_as_in_a_fresh_engine(planner: str, manager_factory: Callable[..., AgentManager], minimal_scenario: ScenarioConfig) -> None:
    chained, fresh = _engines(planner, manager_factory, minimal_scenario)
    _spawn(chained, _FIRST)
    _walk(chained, [1, 2, 3])
    chained._remove_agents_callback(RemoveAgents.Request(), RemoveAgents.Response())
    _spawn(chained, _SECOND)
    _spawn(fresh, _SECOND)
    assert np.array_equal(_walk(chained, [1, 2, 3]), _walk(fresh, [1, 2, 3]))


@pytest.mark.parametrize("planner", [planner for planner in _PLANNERS if planner not in ("nsp", "socialgail")])
def test_a_walker_under_a_freed_id_walks_as_the_first_one_under_it(planner: str, manager_factory: Callable[..., AgentManager], minimal_scenario: ScenarioConfig) -> None:
    chained, fresh = _engines(planner, manager_factory, minimal_scenario)
    _spawn(chained, [(2, 0.0, 0.0, 6.0, 0.5)])
    _walk(chained, [2])
    chained._remove_agents_callback(RemoveAgents.Request(agent_ids=[2]), RemoveAgents.Response())
    for _ in range(_TICKS):
        fresh.tick()
    for mgr in (chained, fresh):
        _spawn(mgr, [(2, 1.0, -1.0, 5.0, 3.0)])
    assert np.array_equal(_walk(chained, [2]), _walk(fresh, [2]))
