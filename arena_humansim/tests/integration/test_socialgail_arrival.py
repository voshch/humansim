from __future__ import annotations

from collections.abc import Callable
from importlib.metadata import version

import numpy as np
import pytest
from packaging.version import Version

pytest.importorskip("torch")

from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.utils.scenario import ScenarioConfig
from arena_humansim_msgs.msg import AgentState as AgentStateMsg
from arena_humansim_msgs.msg import Waypoint as WaypointMsg
from arena_humansim_msgs.msg import Waypoints as WaypointsMsg
from arena_humansim_msgs.srv import SpawnAgents
from geometry_msgs.msg import Pose2D as RosPose2D
from rclpy.parameter import Parameter

try:
    _TORCH = Version(version("torch"))
    _PYG = Version(version("torch_geometric"))
except ModuleNotFoundError:
    pytest.skip("torch_geometric is not installed", allow_module_level=True)

pytestmark = pytest.mark.skipif(_TORCH >= Version("2.16") and _PYG <= Version("2.8.1"), reason=f"torch_geometric {_PYG} does not import on torch {_TORCH}")

_GOAL = (8.0, 0.0)


@pytest.mark.parametrize("tau_brake", [0.15, 2.0])
def test_released_model_latches_and_stands_on_a_goal_8_m_ahead(manager_factory: Callable[..., AgentManager], minimal_scenario: ScenarioConfig, tau_brake: float) -> None:
    params = [Parameter("local_planner", Parameter.Type.STRING, "socialgail"), Parameter("arrival_tau_brake", Parameter.Type.DOUBLE, tau_brake)]
    mgr = manager_factory(minimal_scenario, node_name=f"socialgail_arrival_{int(tau_brake * 100)}", extra_params=params)
    msg = AgentStateMsg(agent_type="adult", desired_velocity=1.3)
    msg.pose = RosPose2D(x=0.0, y=0.0, theta=0.0)
    msg.waypoints = WaypointsMsg(points=[WaypointMsg(pose=RosPose2D(x=_GOAL[0], y=_GOAL[1], theta=0.0))], mode=WaypointsMsg.MODE_ONCE)
    resp = SpawnAgents.Response()
    mgr._spawn_agents_callback(SpawnAgents.Request(agents=[msg]), resp)
    assert resp.success, resp.message

    pool = mgr._pool
    latched = False
    for _ in range(400):
        mgr.tick()
        latched |= bool(pool.latched[0])

    assert latched
    assert float(np.hypot(pool.pos[0, 0] - _GOAL[0], pool.pos[0, 1] - _GOAL[1])) < mgr._arrival_r_exit
    assert float(np.hypot(pool.vel[0, 0], pool.vel[0, 1])) == 0.0
