"""Confirmed world identity caches and fresh draft reads."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

from core.interfaces.snapshot import WorldSnapshot, WorldState
from interaction.world_manager import WorldManager
from providers.snapshot.in_memory import InMemorySnapshotProvider
from tests.unit.world_setups import setup_dict, setup_of
from world import WorldCatalog
from world.models import AgentDefinition


def _snapshot(world_id: str, step: int, *characters: AgentDefinition) -> WorldSnapshot:
    setup = setup_dict({})
    setup["characters"] = [d.as_dict() for d in characters]
    return WorldSnapshot(
        world_id=world_id,
        step=step,
        timestamp=datetime.now(timezone.utc),
        setup=setup if step == 0 else {},
        state=WorldState(agents={d.agent_id: {"created_step": 0} for d in characters}),
    )


@pytest.mark.asyncio
async def test_confirmed_npc_identities_are_cached_and_profiles_are_world_scoped() -> None:
    snapshots = InMemorySnapshotProvider()
    original = setup_dict({"a": {"name": "甲"}})
    original["npc_seeds"] = [
        {"npc_id": "n", "name": "门房", "gender": "男", "age": 40,
         "description": "熟悉宅院", "location": "palace"},
    ]
    await snapshots.save_world_setup("left", original)
    await snapshots.save_world_setup("right", setup_dict({"a": {"name": "乙"}}))
    for world_id, name in (("left", "甲"), ("right", "乙")):
        await snapshots.save(world_id, 0, _snapshot(world_id, 0, *setup_of({"a": {"name": name}}).characters))
    catalog = WorldCatalog(None)
    for world_id in ("left", "right"):
        catalog.register(world_id)
        catalog.set_confirmed(world_id)
    manager = WorldManager(snapshot_provider=snapshots, catalog=catalog)
    read = AsyncMock(wraps=snapshots.load_world_setup)
    snapshots.load_world_setup = read

    identities = await manager.npc_identities("left")
    assert identities is not None and identities["n"].name == "门房"
    assert await manager.npc_identities("left") is identities
    assert read.await_count == 1
    assert await manager.npc_identities("right") == {}
    assert await manager.npc_identities("left") is identities
    left_profiles = await manager.character_profiles("left")
    right_profiles = await manager.character_profiles("right")
    assert left_profiles["a"].name == "甲"
    assert right_profiles["a"].name == "乙"
    reads = read.await_count
    assert await manager.character_profiles("left") == left_profiles
    assert await manager.character_profiles("right") == right_profiles
    assert await manager.npc_identities("left") is identities
    assert await manager.npc_identities("right") == {}
    assert read.await_count == reads


@pytest.mark.asyncio
async def test_missing_setup_does_not_cache_an_empty_npc_identity_table() -> None:
    snapshots = InMemorySnapshotProvider()
    manager = WorldManager(snapshot_provider=snapshots)
    assert await manager.npc_identities("pending") is None
    await snapshots.save_world_setup("pending", setup_dict({}))
    assert await manager.npc_identities("pending") == {}


@pytest.mark.asyncio
async def test_draft_npc_identities_are_read_fresh_and_only_frozen_at_confirmation() -> None:
    snapshots = InMemorySnapshotProvider()
    catalog = WorldCatalog(None)
    catalog.register("draft")
    manager = WorldManager(snapshot_provider=snapshots, catalog=catalog)
    setup = setup_dict({})
    setup["npc_seeds"] = [{
        "npc_id": "n", "name": "门房", "gender": "男", "age": 40,
        "description": "熟悉宅院", "location": "palace",
    }]
    await snapshots.save_world_setup("draft", setup)
    first = await manager.npc_identities("draft")
    assert first is not None and first["n"].name == "门房"

    setup["npc_seeds"][0]["name"] = "管事"
    await snapshots.save_world_setup("draft", setup)
    revised = await manager.npc_identities("draft")
    assert revised is not None and revised["n"].name == "管事"
    assert revised is not first

    catalog.set_confirmed("draft")
    frozen = await manager.npc_identities("draft")
    assert frozen is not None and frozen["n"].name == "管事"
    assert frozen is not revised
    assert await manager.npc_identities("draft") is frozen


@pytest.mark.asyncio
async def test_draft_character_profiles_follow_revisions_until_the_opening_is_committed() -> None:
    snapshots = InMemorySnapshotProvider()
    catalog = WorldCatalog(None)
    catalog.register("draft")
    manager = WorldManager(snapshot_provider=snapshots, catalog=catalog)
    await snapshots.save_world_setup("draft", setup_dict({"a": {"name": "甲", "secret": "旧密信"}}))
    first = await manager.character_profiles("draft")
    assert first["a"].secret == "旧密信"

    await snapshots.save_world_setup("draft", setup_dict({"a": {"name": "甲", "secret": "新密信"}}))
    revised = await manager.character_profiles("draft")
    assert revised["a"].secret == "新密信"
    assert revised is not first

    opening = setup_of({"a": {"name": "甲", "secret": "新密信"}})
    await snapshots.save("draft", 0, _snapshot("draft", 0, *opening.characters))
    catalog.set_confirmed("draft")
    frozen = await manager.character_profiles("draft")
    assert frozen["a"].secret == "新密信"
    assert frozen is not revised
    assert await manager.character_profiles("draft") == frozen


@pytest.mark.asyncio
async def test_character_profile_read_during_confirmation_does_not_cache_a_draft() -> None:
    snapshots = InMemorySnapshotProvider()
    catalog = WorldCatalog(None)
    catalog.register("draft")
    manager = WorldManager(snapshot_provider=snapshots, catalog=catalog)
    await snapshots.save_world_setup("draft", setup_dict({"a": {"name": "甲", "role": "初稿"}}))
    load = snapshots.load_world_setup

    async def confirm_during_load(world_id: str) -> dict:
        draft = await load(world_id)
        catalog.set_confirmed(world_id)
        return draft

    snapshots.load_world_setup = confirm_during_load
    assert (await manager.character_profiles("draft"))["a"].role == "初稿"
    snapshots.load_world_setup = load
    committed = setup_of({"a": {"name": "甲", "role": "定稿"}})
    await snapshots.save("draft", 0, _snapshot("draft", 0, *committed.characters))
    assert (await manager.character_profiles("draft"))["a"].role == "定稿"


@pytest.mark.asyncio
async def test_character_identities_switch_to_committed_definitions_and_places_freeze() -> None:
    snapshots = InMemorySnapshotProvider()
    await snapshots.save_world_setup("w", setup_dict({"a": {"name": "甲", "role": "皇子"}}))
    await snapshots.save_world_config("w", {"places": {
        "palace": {"place_id": "palace", "name": "太极宫", "description": "正殿"},
    }})
    catalog = WorldCatalog(None)
    catalog.register("w")
    manager = WorldManager(snapshot_provider=snapshots, catalog=catalog)

    draft = await manager.character_identities("w")
    assert draft["a"].name == "甲" and draft["a"].role == "皇子"
    assert await manager.character_identities("w") is not draft
    places = await manager.place_identities("w")
    assert places is not None and places["palace"].name == "太极宫"
    assert await manager.place_identities("w") is not places

    committed = setup_of({"a": {"name": "甲", "role": "新身份"}})
    await snapshots.save("w", 0, _snapshot("w", 0, *committed.characters))
    catalog.set_confirmed("w")
    frozen = await manager.character_identities("w")
    assert frozen["a"].role == "新身份"
    assert await manager.character_identities("w") == frozen
    frozen_places = await manager.place_identities("w")
    assert await manager.place_identities("w") is frozen_places
    assert await manager.character_identities("none") == {}
    assert await manager.place_identities("none") is None


@pytest.mark.asyncio
async def test_a_places_identity_names_its_sub_places() -> None:
    snapshots = InMemorySnapshotProvider()
    setup = setup_dict({"a": {"name": "甲"}})
    setup["sub_places"] = [{"location_id": "palace", "name": "显德殿"}]
    await snapshots.save_world_setup("w", setup)
    await snapshots.save_world_config("w", {"places": {
        "palace": {"place_id": "palace", "name": "太极宫"},
        "yard": {"place_id": "yard", "name": "内院"},
    }})
    catalog = WorldCatalog(None)
    catalog.register("w")
    places = await WorldManager(snapshot_provider=snapshots, catalog=catalog).place_identities("w")
    assert places is not None
    assert places["palace"].sub_places == ("显德殿",) and places["yard"].sub_places == ()


@pytest.mark.asyncio
async def test_character_tables_follow_committed_introductions_and_reset() -> None:
    snapshots = InMemorySnapshotProvider()
    catalog = WorldCatalog(None)
    catalog.register("w")
    catalog.set_confirmed("w")
    [opening] = setup_of({"a": {"name": "甲"}}).characters
    await snapshots.save("w", 0, _snapshot("w", 0, opening))
    manager = WorldManager(snapshot_provider=snapshots, catalog=catalog)
    assert set(await manager.character_identities("w")) == {"a"}
    assert set(await manager.character_profiles("w")) == {"a"}

    newcomer = setup_of({"b": {"name": "乙", "secret": "看见过证物"}}).characters[0]
    joined = _snapshot("w", 1, opening, newcomer)
    joined.state.agents["b"]["created_step"] = 1
    await snapshots.save_runtime_agent_definitions("w", {"characters": [newcomer.as_dict()]})
    await snapshots.save("w", 1, joined)
    identities = await manager.character_identities("w")
    assert set(identities) == {"a", "b"}
    assert identities["b"].name == "乙"
    profiles = await manager.character_profiles("w")
    assert profiles["b"].secret == "看见过证物"
    assert profiles["b"].is_main_character is False

    await snapshots.delete_steps_after("w", 0)
    assert set(await manager.character_identities("w")) == {"a"}
    assert set(await manager.character_profiles("w")) == {"a"}


@pytest.mark.asyncio
async def test_snapshot_without_embedded_definitions_resolves_only_its_own_members() -> None:
    snapshots = InMemorySnapshotProvider()
    catalog = WorldCatalog(None)
    catalog.register("w")
    catalog.set_confirmed("w")
    setup = setup_of({"a": {"name": "甲"}, "b": {"name": "乙"}})
    opening = _snapshot("w", 0, *setup.characters)
    opening.setup = setup.as_dict()
    await snapshots.save("w", 0, opening)
    older_format = _snapshot("w", 1)
    older_format.state.agents = {"a": {"agent_id": "a"}}
    await snapshots.save("w", 1, older_format)
    manager = WorldManager(snapshot_provider=snapshots, catalog=catalog)
    assert set(await manager.character_identities("w")) == {"a"}
    assert (await manager.character_profiles("w"))["a"].name == "甲"


@pytest.mark.asyncio
@pytest.mark.parametrize("created_step", [None, True, -1, 2, "1"])
async def test_invalid_creation_step_identifies_member(created_step) -> None:
    snapshots = InMemorySnapshotProvider()
    catalog = WorldCatalog(None)
    catalog.register("w")
    catalog.set_confirmed("w")
    opening = setup_of({"a": {"name": "甲"}}).characters[0]
    await snapshots.save("w", 0, _snapshot("w", 0, opening))
    latest = _snapshot("w", 1, opening)
    latest.state.agents["a"]["created_step"] = created_step
    await snapshots.save("w", 1, latest)
    with pytest.raises(ValueError, match="agent 'a' at step 1"):
        await WorldManager(snapshot_provider=snapshots, catalog=catalog).character_identities("w")
