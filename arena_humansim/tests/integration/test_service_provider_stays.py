from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import pytest

from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.utils.scenario import load_scenario

SCENARIO = """
name: service_provider_stays
simulation: {{seed: 7, dt: 0.05, bt_tick_interval: 5, max_ticks: 400}}
agent_types:
  provider:
    extends: adult
    mode: behavior_tree
    initial_sequence: serve
    sequences:
      serve:
        steps:
          offer: {{interaction: SERVICE, target: info, offer: true, duration: 40.0, patience: 60.0{spec}}}
        then: serve
        on_failure: serve
  guest:
    extends: adult
    mode: behavior_tree
    initial_sequence: come
    sequences:
      come:
        steps:
          ask: {{interaction: SERVICE, target: info, wait_for_outcome: true, patience: 60.0}}
        then: come
        on_failure: come
agents:
  - {{agent_id: 1, agent_type: provider, spawn_pose: {{x: 0.0, y: 0.0, theta: 0.0}}}}
  - {{agent_id: 2, agent_type: guest, spawn_pose: {{x: -4.0, y: 0.0, theta: 0.0}}}}
"""


@pytest.mark.parametrize(
    ("spec", "turns"),
    [
        ("", True),
        (", formation_spec: {type: dyad, anchor_kind: provider}", True),
        (", formation_spec: {type: cluster, anchor_kind: provider}", False),
    ],
    ids=["default", "dyad", "cluster"],
)
def test_service_provider_stands_while_the_guest_comes(manager_factory: Callable[..., AgentManager], tmp_path: Path, spec: str, turns: bool) -> None:
    path = tmp_path / "scenario.yaml"
    path.write_text(SCENARIO.format(spec=spec))
    mgr = manager_factory(load_scenario(str(path)), node_name="service_provider_stays")
    for _ in range(300):
        mgr.tick()
    pool = mgr._pool
    provider, guest = pool.idx(1), pool.idx(2)
    assert math.hypot(*pool.pos[provider]) < 0.1
    gap = pool.pos[guest] - pool.pos[provider]
    assert math.hypot(*gap) < 1.5
    if turns:
        assert abs(math.remainder(math.atan2(gap[1], gap[0]) - pool.theta[provider], math.tau)) < 0.1
