"""CADRL against its TensorFlow cell and its authors' order of the other agents."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.utils.types import AgentState, BeliefState, Pose2D

torch = pytest.importorskip("torch")

HIDDEN = 64


def _tf_lstm(state: dict, sequence: np.ndarray) -> np.ndarray:
    """Last output of tf.contrib.rnn.LSTMCell, forget_bias 1, on the weights as a TF checkpoint stores them."""
    w_x, w_h, bias = (state[f"lstm.{name}"].double().numpy() for name in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0"))
    h = c = np.zeros(HIDDEN)
    for row in sequence:
        i, f, j, o = np.split(w_x @ row + w_h @ h + bias, 4)
        c = c / (1.0 + np.exp(-(f + 1.0))) + np.tanh(j) / (1.0 + np.exp(-i))
        h = np.tanh(c) / (1.0 + np.exp(-o))
    return h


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


def test_the_loaded_network_runs_the_lstm_as_tensorflow_does(tmp_path: Path) -> None:
    from arena_humansim.local_planner.robot.cadrl.model import GA3CCADRLNet
    from arena_humansim.local_planner.robot.cadrl.planner import CADRLPlanner

    torch.manual_seed(4)
    stored = GA3CCADRLNet().state_dict()
    stored["lstm.bias_hh_l0"].zero_()
    path = tmp_path / "cadrl.pt"
    torch.save({"state_dict": stored}, path)
    planner = CADRLPlanner(checkpoint_path=str(path))
    planner._ensure_model()

    sequence = np.random.default_rng(2).normal(size=(6, 7))
    _, (last, _) = planner._model.lstm(torch.from_numpy(sequence[None]).float())
    assert last[0, 0].numpy() == pytest.approx(_tf_lstm(torch.load(path, weights_only=True)["state_dict"], sequence), abs=1e-5)
