from __future__ import annotations

from collections.abc import Callable
from importlib.metadata import version

import numpy as np
import pytest
from packaging.version import Version

pytest.importorskip("torch")

from arena_humansim.core.pool import AgentPool
from arena_humansim.local_planner.socialgail import SocialGAILPlanner

try:
    _TORCH = Version(version("torch"))
    _PYG = Version(version("torch_geometric"))
except ModuleNotFoundError:
    pytest.skip("torch_geometric is not installed", allow_module_level=True)

_INCOMPATIBLE = _TORCH >= Version("2.16") and _PYG <= Version("2.8.1")


def _walk_toward_goals(pool: AgentPool) -> None:
    pool.pos[:2] = [(0.0, 0.0), (0.0, 5.0)]
    pool.goal_pos[:2] = [(10.0, 0.0), (-10.0, 5.0)]
    pool.has_goal[:2] = True
    pool.max_velocity[:2] = 1.5
    pool.neighbor_indptr = np.array([0, 1, 2], dtype=np.int32)
    pool.neighbor_indices = np.array([1, 0], dtype=np.int32)
    SocialGAILPlanner().compute_pool(pool, dt=0.05)


@pytest.mark.skipif(_INCOMPATIBLE, reason=f"torch_geometric {_PYG} does not import on torch {_TORCH}")
def test_released_model_walks_agents_toward_their_goals(pool_with_agents: Callable[..., AgentPool]) -> None:
    pool = pool_with_agents(n=2)
    _walk_toward_goals(pool)

    assert np.all(np.hypot(pool.vel[:2, 0], pool.vel[:2, 1]) <= 1.5 + 1e-9)
    assert pool.vel[0, 0] > 0.0
    assert pool.vel[1, 0] < 0.0


@pytest.mark.skipif(not _INCOMPATIBLE, reason=f"torch_geometric {_PYG} imports on torch {_TORCH}")
def test_incompatible_torch_geometric_names_both_versions(pool_with_agents: Callable[..., AgentPool]) -> None:
    with pytest.raises(ImportError, match="torch_geometric .* does not support torch"):
        _walk_toward_goals(pool_with_agents(n=2))
