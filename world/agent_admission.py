"""Validate, persist and add an agent to an initialized world."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

from core.logging import get_logger
from world.agent_definitions import store_runtime_agent_definition
from world.agent_factory import instantiate_agent
from world.identity_color import free_identity_color
from world.models import name_key

if TYPE_CHECKING:
    from agent.definition import AgentDefinition
    from core.container import Container
    from world.models import World

logger = get_logger(__name__)


class AgentAdmission:
    """Serialize additions to the active world session."""

    def __init__(self, world: World, container: Container, *, limit: int) -> None:
        self._world = world
        self._container = container
        self._limit = limit
        self._lock = asyncio.Lock()

    async def add_agent(self, definition: AgentDefinition, step: int) -> str | None:
        """Place a prepared background agent and publish it to the world's single roster."""
        world = self._world
        try:
            async with self._lock:
                if (
                    step <= 0 or not world.remaining_agent_slots(self._limit) or definition.is_main_character
                    or definition.agent_id in world.agents or self._name_taken(definition.soul.name)
                    or not world.environment.space.has(definition.initial_location)
                ):
                    return None
                color = free_identity_color(a.personality.soul.color for a in world.agents.values())
                definition = replace(definition, soul=replace(definition.soul, color=color))
                agent = instantiate_agent(
                    self._container, world_id=world.world_id, definition=definition,
                    environment=world.environment, clock_config=world.clock_config, step=step,
                )
                await agent.memory_system.ensure_collections()
                if not await store_runtime_agent_definition(self._container.snapshot, world.world_id, definition, step):
                    return None
                # Body and roster become visible together, after all fallible preparation.
                world.environment.place_agent(agent_id=agent.agent_id, location_id=definition.initial_location)
                world.agents[agent.agent_id] = agent
                return agent.agent_id
        except Exception as exc:
            logger.warning("add_agent_failed", extra={"world_id": world.world_id, "step": step, "error": str(exc)})
            return None

    def _name_taken(self, name: str) -> bool:
        key = name_key(name)
        world = self._world
        return any(name_key(other) == key for other in (
            *world.directory.all_agent_names().values(),
            *(n.name for n in world.environment.all_npcs()),
            *(e.name for e in world.environment.all_live_entities()),
            *(p.name for p in world.setup.sub_places),
            *(p.name for p in world.environment.space.all_places()),
        ))
