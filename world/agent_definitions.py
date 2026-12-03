"""Store immutable agent definitions and resolve the members named by one snapshot."""

from collections.abc import Iterable
from typing import Any

from agent.definition import AgentDefinition
from core.interfaces.snapshot import SnapshotProvider, WorldSnapshot
from core.logging import get_logger
from core.validate import require_in_range

logger = get_logger(__name__)


async def store_runtime_agent_definition(
    provider: SnapshotProvider, world_id: str, definition: AgentDefinition, step: int,
) -> bool:
    """Called under the world's add-agent lock, before the agent becomes visible."""
    stored = await provider.load_runtime_agent_definitions(world_id)
    characters = list(stored["characters"]) if stored is not None else []
    if any(entry["agent_id"] == definition.agent_id for entry in characters):
        return False
    characters.append(definition.as_dict())
    try:
        await provider.save_runtime_agent_definitions(world_id, {"characters": characters})
    except Exception as exc:
        logger.error("runtime_agent_definitions_save_failed", extra={
            "world_id": world_id, "agent_id": definition.agent_id, "step": step, "error": str(exc),
        })
        return False
    return True


async def snapshot_definitions(
    snapshot: WorldSnapshot, opening: Iterable[AgentDefinition], provider: SnapshotProvider,
) -> dict[str, AgentDefinition]:
    """Resolve the committed members against their immutable creation definitions."""
    opening_by_id = {d.agent_id: d for d in opening}
    runtime_by_id: dict[str, dict[str, Any]] | None = None
    result: dict[str, AgentDefinition] = {}
    for aid, record in snapshot.state.agents.items():
        created_step = record.get("created_step", 0)
        context = f"agent {aid!r} at step {snapshot.step}"
        if type(created_step) is not int:
            raise ValueError(f"Invalid created_step for {context}")
        require_in_range(created_step, (0, snapshot.step), f"created_step for {context}")
        if created_step == 0:
            definition = opening_by_id.get(aid)
        else:
            if runtime_by_id is None:
                stored = await provider.load_runtime_agent_definitions(snapshot.world_id)
                runtime_by_id = {d["agent_id"]: d for d in stored["characters"]} if stored is not None else {}
            raw = runtime_by_id.get(aid)
            definition = AgentDefinition.from_dict(raw) if raw is not None else None
        if definition is None:
            raise ValueError(f"Missing definition for {context}")
        result[aid] = definition
    return result
