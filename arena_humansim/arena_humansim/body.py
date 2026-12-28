from collections.abc import Sequence
from functools import cache
from pathlib import Path

import attrs
import yaml

from arena_humansim.core.agents.loader import (
    _get_share_agent_types_dir,
    load_agent_type_raw_from_file,
    resolve_extends,
)
from arena_humansim.core.agents.types import PerceptionDist

_DEFAULT_VISION_FOV_DEG = PerceptionDist().vision_fov.mean


@attrs.frozen
class AgentBody:
    head_height_m: float
    vision_fov_deg: float


def _agent_type_path(agent_type: str, search_dirs: tuple[Path, ...]) -> Path:
    if "/" in agent_type or agent_type.endswith(".yaml"):
        path = Path(agent_type)
        candidates = (path, *(directory / path.name for directory in search_dirs))
    else:
        share_dir = _get_share_agent_types_dir()
        candidates = (share_dir / f"{agent_type}.yaml",) if share_dir is not None else ()

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise ValueError(f"No YAML file found for {agent_type!r}")


@cache
def _agent_body(agent_type: str, search_dirs: tuple[Path, ...]) -> AgentBody:
    try:
        path = _agent_type_path(agent_type, search_dirs)
        root = str(path)
        definitions: dict[str, dict[str, object]] = {}

        while str(path) not in definitions:
            _, raw, _ = load_agent_type_raw_from_file(path)
            definitions[str(path)] = raw
            parent = raw.get("extends")
            if parent is None:
                break
            if not isinstance(parent, str):
                raise ValueError("extends must name an agent type")
            path = _agent_type_path(parent, search_dirs)
            raw["extends"] = str(path)

        resolved = resolve_extends(definitions, {})[root]
        height = resolved.get("head_height")
        if height is None:
            raise ValueError("head_height is missing")

        perception = resolved.get("perception", {})
        fov = perception.get("vision_fov", _DEFAULT_VISION_FOV_DEG)
        if isinstance(fov, dict):
            fov = fov["mean"]
        return AgentBody(head_height_m=float(height), vision_fov_deg=float(fov))
    except (OSError, yaml.YAMLError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ValueError(f"Cannot resolve body for agent type {agent_type!r}: {exc}") from exc


# z.B agent_body["child"],...
def agent_body(agent_type: str, search_dirs: Sequence[Path] = ()) -> AgentBody:
    """Return the head height and mean field of view of an agent type."""
    return _agent_body(agent_type or "adult", tuple(search_dirs))
