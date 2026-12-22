from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import py_trees

from arena_humansim.core.agents import BaseAgent
from arena_humansim.core.behavior.nodes.helpers import (
    _at_target,
    _bt_logger,
    _nav_command,
    _resolve_interaction_radius,
    _set_command,
)
from arena_humansim.core.behavior.step_context import StepContext
from arena_humansim.core.interaction_kinds import InteractionType
from arena_humansim.core.pool import KIND_ROBOT
from arena_humansim.core.world_knowledge import WorldKnowledge, WorldObject
from arena_humansim.utils import DISTANCE_TOLERANCE
from arena_humansim.utils.types import Pose2D, pose_distance

if TYPE_CHECKING:
    from arena_humansim.core.agents.types import FollowStepDef
    from arena_humansim.core.pool import AgentPool

FOLLOW_ARRIVE_M = 0.2
FOLLOW_STEP_M = 0.05
FOLLOW_STOP_TURN = math.radians(100.0)
FOLLOW_LEAD_TICKS = 2.0


def _approach_pose_for(obj: WorldObject, world: WorldKnowledge) -> Pose2D:
    spec = obj.formation
    if spec is None or spec.type != "line":
        return obj.pose
    params = spec.params or {}
    front_offset = float(params.get("front_offset", 0.0))
    base_step = float(params.get("base_step", 1.0))
    slot_index = world.participants_count_for_object(obj.object_id) + world.queue_length_for_object(obj.object_id)
    offset = front_offset + slot_index * base_step
    back = obj.pose.theta + math.pi
    return Pose2D(
        x=obj.pose.x + offset * math.cos(back),
        y=obj.pose.y + offset * math.sin(back),
        theta=obj.pose.theta,
    )


def _seat_aim(obj: WorldObject, ctx: StepContext, from_pose: Pose2D) -> Pose2D | None:
    """Standing point before the free seat nearest from_pose, None when the step does not aim at seats or none is free.

    Aiming reserves nothing: the seat is taken by whoever seeks first (ClusterFormation picks the same nearest free
    seat then), and a walker whose seat is taken meanwhile aims at the next free one on its next tick.
    """
    if not ctx.aim_seats or not obj.seats or ctx.im is None:
        return None
    free = [s for s in ctx.im.free_seats(obj.object_id) if s < len(obj.seats)]
    if not free:
        return None
    best = min(free, key=lambda s: pose_distance(obj.seats[s], from_pose))
    seat = obj.seats[best]
    approach = obj.seat_approach[best] if best < len(obj.seat_approach) else 0.0
    return Pose2D(x=seat.x + approach * math.cos(seat.theta), y=seat.y + approach * math.sin(seat.theta), theta=seat.theta)


def _walk_target(obj: WorldObject, world: WorldKnowledge, ctx: StepContext, from_pose: Pose2D) -> Pose2D:
    """Where an object-bound step walks: the nearest free seat's standing point for a sitter, else the approach pose."""
    aim = _seat_aim(obj, ctx, from_pose)
    return aim if aim is not None else _approach_pose_for(obj, world)


class ResolveObjectNode(py_trees.behaviour.Behaviour):
    def __init__(
        self,
        name: str,
        agent: BaseAgent,
        world: WorldKnowledge,
        target: str | None,
        ctx: StepContext,
        step_interaction_radius: float | None = None,
        interaction_name: str | None = None,
        exclude_full: bool = False,
    ) -> None:
        super().__init__(name)
        self._agent = agent
        self._world = world
        self._target = target
        self._ctx = ctx
        self._step_interaction_radius = step_interaction_radius
        self._interaction_name = interaction_name
        self._exclude_full = exclude_full
        self._resolved: bool = False

    def initialise(self) -> None:
        self._resolved = False
        obj: WorldObject | None = None
        if self._target:
            obj = self._world.resolve(self._target, self._agent.state.pose, exclude_full=self._exclude_full)
            if obj is None:
                _bt_logger.warning(f"Agent {self._agent.state.agent_id}: step {self.name} could not resolve target={self._target!r}")

        if obj is not None:
            self._ctx.aim_seats = self._interaction_name is not None and InteractionType[self._interaction_name].kind.posture == "seated"
            self._ctx.target_pose = _walk_target(obj, self._world, self._ctx, self._agent.state.pose)
            self._ctx.target_object_id = obj.object_id
            self._ctx.interaction_radius = _resolve_interaction_radius(obj, self._step_interaction_radius, self._interaction_name)
            self._resolved = True

    def update(self) -> py_trees.common.Status:
        if self._resolved:
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.FAILURE


class GoToNode(py_trees.behaviour.Behaviour):
    def __init__(
        self,
        name: str,
        agent: BaseAgent,
        target_pose: Pose2D | None = None,
        ctx: StepContext | None = None,
        world: WorldKnowledge | None = None,
        pool: AgentPool | None = None,
    ) -> None:
        super().__init__(name)
        if target_pose is None and ctx is None:
            raise ValueError("GoToNode requires either target_pose or ctx")
        self._agent = agent
        self._literal_pose = target_pose
        self._ctx = ctx
        self._world = world
        self._pool = pool

    def initialise(self) -> None:
        # Stale arrival latch from a previous step must not short-circuit this one.
        if self._pool is not None:
            idx = self._pool._id_to_idx.get(self._agent.state.agent_id)
            if idx is not None:
                self._pool.latched[idx] = False

    def _target(self) -> tuple[Pose2D | None, float]:
        if self._literal_pose is not None:
            return self._literal_pose, DISTANCE_TOLERANCE
        assert self._ctx is not None
        if self._world is not None and self._ctx.target_object_id is not None:
            obj = self._world.get(self._ctx.target_object_id)
            if obj is not None:
                self._ctx.target_pose = _walk_target(obj, self._world, self._ctx, self._agent.state.pose)
        return self._ctx.target_pose, self._ctx.interaction_radius

    def _arrived(self, target: Pose2D, tolerance: float) -> bool:
        # Literal go_to: couple to the physics-level arrival latch so "done" matches the stop condition.
        if self._literal_pose is not None and self._pool is not None:
            idx = self._pool._id_to_idx.get(self._agent.state.agent_id)
            if idx is not None:
                return bool(self._pool.latched[idx])
        return _at_target(self._agent, target, tolerance)

    def update(self) -> py_trees.common.Status:
        target, tolerance = self._target()
        if target is None:
            return py_trees.common.Status.FAILURE
        if self._arrived(target, tolerance):
            return py_trees.common.Status.SUCCESS
        _set_command(self._agent, _nav_command(agent=self._agent, target_pose=target))
        return py_trees.common.Status.RUNNING


class FollowNode(py_trees.behaviour.Behaviour):
    """Walk a path as one line: steer at a point lookahead ahead of the agent's progress, held where the path dwells or turns back sharply, each leg at its own speed."""

    def __init__(self, name: str, agent: BaseAgent, step: FollowStepDef, dt: float, pool: AgentPool | None = None) -> None:
        super().__init__(name)
        self._agent = agent
        self._step = step
        self._dt = dt
        self._pool = pool
        self._points = np.zeros((1, 2))
        self._along = np.zeros(1)
        self._halts: list[bool] = []
        self._s = 0.0
        self._leg = 0
        self._dwell: float | None = None
        self._target: tuple[float, float, float] | None = None
        self._ticks_left = 0
        self._held: float | None = None

    def initialise(self) -> None:
        if self._pool is not None:
            idx = self._pool._id_to_idx.get(self._agent.state.agent_id)
            if idx is not None:
                self._pool.latched[idx] = False
        path = self._step.path
        pose = self._agent.state.pose
        self._points = np.array([(pose.x, pose.y), *((p.x, p.y) for p in path)])
        chords = np.diff(self._points, axis=0)
        heading = np.arctan2(chords[:, 1], chords[:, 0])
        sharp = np.abs(np.angle(np.exp(1j * np.diff(heading)))) > FOLLOW_STOP_TURN
        self._halts = [p.dwell > 0.0 or (j < len(sharp) and bool(sharp[j])) for j, p in enumerate(path)]
        self._along = np.concatenate(([0.0], np.cumsum(np.hypot(chords[:, 0], chords[:, 1]))))
        self._s = 0.0
        self._leg = 0
        self._dwell = None
        self._target = None
        self._ticks_left = max(round(self._step.end_after / self._dt), 1) if self._step.end_after > 0.0 else -1
        self._held = None

    def _arrived(self, x: float, y: float) -> bool:
        if self._pool is not None:
            idx = self._pool._id_to_idx.get(self._agent.state.agent_id)
            if idx is not None:
                return bool(self._pool.latched[idx])
        return _at_target(self._agent, Pose2D(x=x, y=y, theta=0.0))

    def _speed(self, k: int) -> float:
        speed = self._step.path[k].speed
        if speed is not None:
            return speed
        return self._agent.state.desired_velocity if self._held is None else self._held

    def _give_way(self, pos: np.ndarray, goal: np.ndarray) -> float:
        give_way = self._step.give_way
        if give_way is None or self._pool is None:
            return 1.0
        n = self._pool.n
        robots = self._pool.pos[:n][self._pool.kind[:n] == KIND_ROBOT]
        if not len(robots):
            return 1.0
        robot = robots[int(np.argmin(np.hypot(robots[:, 0] - pos[0], robots[:, 1] - pos[1])))]
        return give_way.factor if math.hypot(*(pos - robot)) < give_way.within and float((robot - pos) @ (goal - pos)) > 0.0 else 1.0

    def update(self) -> py_trees.common.Status:
        status = self._walk()
        if self._ticks_left > 0:
            self._ticks_left -= 1
            if self._ticks_left == 0:
                return py_trees.common.Status.SUCCESS
        return status

    def _walk(self) -> py_trees.common.Status:
        path, points, along, halts = self._step.path, self._points, self._along, self._halts
        pose = self._agent.state.pose
        pos = np.array([pose.x, pose.y])
        k = self._leg
        lookahead = max(self._step.lookahead, FOLLOW_LEAD_TICKS * self._speed(k) * self._dt)
        best, reached = math.inf, self._s
        for j in (k, k + 1) if k + 1 < len(path) and not halts[k] and along[k + 1] - self._s <= lookahead else (k,):
            chord = points[j + 1] - points[j]
            length = along[j + 1] - along[j]
            u = float(np.clip((pos - points[j]) @ chord / length**2, 0.0, 1.0)) if length > 1e-9 else 0.0
            off = float(np.hypot(*(pos - points[j] - u * chord)))
            if off < best:
                best, reached = off, float(along[j] + u * length)
        self._s = max(self._s, reached)
        if self._dwell is None and self._s >= along[k + 1] - (max(FOLLOW_ARRIVE_M, self._step.arrive) if k + 1 >= len(path) else FOLLOW_ARRIVE_M):
            self._dwell = path[k].dwell
        if self._dwell is not None and self._dwell <= 0.0:
            if k + 1 >= len(path):
                if self._step.end_after <= 0.0 and (self._arrived(path[-1].x, path[-1].y) or math.hypot(pose.x - path[-1].x, pose.y - path[-1].y) <= self._step.arrive):
                    return py_trees.common.Status.SUCCESS
                return py_trees.common.Status.RUNNING
            k += 1
            self._leg, self._dwell, self._s = k, None, max(self._s, float(along[k]))
        if self._dwell is not None:
            self._dwell -= self._dt
            ahead = float(along[k + 1])
        else:
            stop = next((j for j in range(k, len(path)) if halts[j]), len(path) - 1)
            ahead = min(self._s + lookahead, float(along[stop + 1]))
        speed = self._speed(k)
        goal = np.array([np.interp(ahead, along, points[:, 0]), np.interp(ahead, along, points[:, 1])])
        factor = self._give_way(pos, goal)
        self._held = speed if factor != 1.0 and path[k].speed is None else None
        speed *= factor
        target = (float(goal[0]), float(goal[1]), speed)
        self._agent.state.desired_velocity = speed
        if self._target is not None and math.hypot(target[0] - self._target[0], target[1] - self._target[1]) < FOLLOW_STEP_M and abs(speed - self._target[2]) < FOLLOW_STEP_M:
            return py_trees.common.Status.RUNNING
        self._target = target
        _set_command(self._agent, _nav_command(self._agent, Pose2D(x=target[0], y=target[1], theta=0.0)))
        return py_trees.common.Status.RUNNING
