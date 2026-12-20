from __future__ import annotations

from collections import deque

import numpy as np

from arena_humansim.core.agents import BaseAgent
from arena_humansim.utils.types import Pose2D

_ABSENT = 15.0


class _PerAgentHistory:
    def __init__(self, max_len: int):
        self.max_len = max_len
        self._buf: dict[int, deque[np.ndarray]] = {}

    def push(self, aid: int, pos: np.ndarray) -> None:
        d = self._buf.get(aid)
        if d is None:
            d = deque(maxlen=self.max_len)
            self._buf[aid] = d
        d.appendleft(pos.copy())

    def evict(self, alive: set[int]) -> None:
        for aid in list(self._buf.keys()):
            if aid not in alive:
                del self._buf[aid]


def build_robot_node(agent: BaseAgent, goal: Pose2D, theta: float) -> np.ndarray:
    # (px, py, radius, gx, gy, v_pref, theta) per upstream get_full_state_list_noV.
    return np.array(
        [
            agent.state.pose.x,
            agent.state.pose.y,
            agent.params.agent_radius,
            goal.x,
            goal.y,
            agent.params.desired_velocity,
            theta,
        ],
        dtype=np.float32,
    )


def build_temporal_edge(agent: BaseAgent) -> np.ndarray:
    vx, vy = agent.state.velocity
    return np.array([vx, vy], dtype=np.float32)


class HumanSlots:
    """The people one robot tracks, each in the slot it first took, unseen ones moved on at their last seen velocity."""

    def __init__(self, size: int) -> None:
        self._ids: list[int | None] = [None] * size
        self._states = np.tile(np.array([_ABSENT, _ABSENT, 0.0, 0.0]), (size, 1))

    def update(self, agent: BaseAgent, elapsed: float) -> None:
        """Take in the nearest people in view, elapsed seconds after the last update."""
        self._states[:, :2] += self._states[:, 2:] * elapsed
        observed = agent.belief.observed_agents if agent.belief is not None else []
        rx, ry = agent.state.pose.x, agent.state.pose.y
        people = [ob for ob in observed if ob.agent_id != agent.state.agent_id]
        nearest = sorted(people, key=lambda ob: (ob.pose.x - rx) ** 2 + (ob.pose.y - ry) ** 2)[: len(self._ids)]
        seen = {ob.agent_id for ob in nearest}
        free = sorted((slot for slot, held in enumerate(self._ids) if held not in seen), key=lambda slot: self._ids[slot] is not None)
        for ob in nearest:
            if ob.agent_id not in self._ids:
                self._ids[free.pop(0)] = ob.agent_id
            self._states[self._ids.index(ob.agent_id)] = (ob.pose.x, ob.pose.y, *ob.velocity)

    def edges(self, agent: BaseAgent) -> np.ndarray:
        """Vectors from the robot to each slot's person, (_ABSENT, _ABSENT) for a slot nobody took yet."""
        out = np.full((len(self._ids), 2), _ABSENT, dtype=np.float32)
        held = np.array([i is not None for i in self._ids])
        out[held] = self._states[held, :2] - (agent.state.pose.x, agent.state.pose.y)
        return out
