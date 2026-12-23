from pathlib import Path

import pytest
from arena_humansim.body import AgentBody, agent_body
from arena_humansim.core.agents import BUILTIN_AGENTS
from arena_humansim.core.agents.loader import _get_share_agent_types_dir

def test_body_matches_each_shipped_agent_type() -> None:
    share_dir = _get_share_agent_types_dir()
    assert share_dir is not None
    files = sorted(share_dir.glob("*.yaml"))
    assert files

    for path in files:
        agent = BUILTIN_AGENTS[path.stem]
        assert agent.head_height is not None
        assert agent_body(path.stem) == AgentBody(
            agent.head_height, agent.perception.vision_fov.mean
        )

    assert agent_body("child") == AgentBody(1.33, 160.0)
    assert agent_body("robot") == AgentBody(0.5, 360.0)
    assert agent_body("") == AgentBody(1.65, 180.0)
    assert agent_body("sidewalk_crossing") == agent_body("adult")


def test_scenario_file_inherits_height_and_overrides_fov(tmp_path: Path) -> None:
    path = tmp_path / "visitor.yaml"
    path.write_text(
        "extends: wheelchair_manual\nperception:\n  vision_fov: 110.0\n",
        encoding="utf-8",
    )

    assert agent_body(str(path)) == AgentBody(1.30, 110.0)
    assert agent_body("./visitor.yaml", [tmp_path]) == AgentBody(1.30, 110.0)


def test_missing_agent_file_names_the_type() -> None:
    with pytest.raises(ValueError, match="unknown_agent"):
        agent_body("unknown_agent")


def test_missing_head_height_names_the_type(tmp_path: Path) -> None:
    path = tmp_path / "without_height.yaml"
    path.write_text("perception: {vision_fov: 100.0}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"without_height.*head_height"):
        agent_body(str(path))