"""An editor-introduced character shares the cast's cognition and committed timeline."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from agent.definition import AgentTier
from config.models import Config
from core.container import Container
from core.interfaces.llm import LLMRouter, LLMScene
from engine.environment import UNPLACED
from interaction.application import NarrativeApplication
from interaction.world_manager import WorldManager
from providers.llm.mock import MockLLMProvider
from world import WorldCatalog
from world.agent_admission import AgentAdmission
from world.character_introduction import CharacterGenerator


def _request_character(editor: MockLLMProvider, persona: MockLLMProvider, name: str) -> None:
    editor.fixed_response = json.dumps({
        "reason": "查账的人反复寻找亲历者。",
        "decision": "introduce_character",
        "name": name,
        "premise": "保管旧账的书吏仍想追回失散的账册。",
    }, ensure_ascii=False)
    persona.fixed_response = json.dumps({
        "role": "书吏", "age": 39, "gender": "男",
        "core_traits": ["细心"], "core_values": ["诚信"],
        "self_image": "我熟悉每册账本。", "background": "多年保管旧账。",
        "appearance": "灰布长衫，袖上有墨痕。", "signature_color": "靛蓝",
        "life_goal": "保住账册。", "long_term_goals": ["寻回流散的旧账。"],
        "initial_emotion": {"primary": "neutral", "intensity": 0.25, "valence": 0},
        "initial_needs": [{"type": "safety", "label": "保住旧账", "weight": 0.7, "intensity": 0.6}],
        "location_index": 1,
    }, ensure_ascii=False)


@pytest.mark.asyncio
async def test_introduced_agent_lives_on_the_committed_timeline(
    mock_build_container: Container, test_config: Config,
) -> None:
    container = mock_build_container
    test_config.engine.max_introduced_characters = 1
    test_config.engine.injection_check_interval = 1
    test_config.engine.injection_quota_window = 1
    gate = MockLLMProvider()
    persona = MockLLMProvider(fixed_response="{}")
    providers = {scene: container.llm_router.get(scene) for scene in LLMScene}
    providers.update({LLMScene.NARRATIVE_EDITOR: gate, LLMScene.PERSONA_GENERATION: persona})
    container.llm_router = LLMRouter(providers)
    catalog = WorldCatalog(None)
    application = NarrativeApplication(container, test_config, catalog=catalog)
    manager = WorldManager(snapshot_provider=container.snapshot, catalog=catalog)
    world_id = await application.build_world("玄武门之变", template="changan_iso")
    world = await application.confirm_world(world_id)
    initial_ids = set(world.agents)
    opening = await container.snapshot.load(world_id, 0)
    assert opening is not None
    assert {record["agent_id"] for record in opening.setup["characters"]} == initial_ids
    assert all(record["created_step"] == 0 and "definition" not in record for record in opening.state.agents.values())
    assert set(await manager.character_identities(world_id)) == initial_ids
    assert set(await manager.character_profiles(world_id)) == initial_ids

    _request_character(gate, persona, "沈砚")
    build_calls = len(persona.call_history)
    steps = await application.run_world(world_id, steps=4)
    [introduced_id] = set(world.agents) - initial_ids
    live = world.agents[introduced_id]
    assert not live.is_main_character
    assert live.is_active and world.directory.agent_name(introduced_id) == "沈砚"
    assert len(persona.call_history) == build_calls + 1
    assert (await manager.character_identities(world_id))[introduced_id].name == "沈砚"
    assert (await manager.character_profiles(world_id))[introduced_id].name == "沈砚"
    latest = await container.snapshot.load_latest(world_id)
    assert latest is not None
    snapshots = [await container.snapshot.load(world_id, step.step) for step in steps]
    [entry] = [
        snapshot for snapshot in snapshots if snapshot is not None and any(
            event.get("added_agent_id") == introduced_id for event in snapshot.events_of("injection")
        )
    ]
    joined_step = entry.step
    assert 1 < joined_step <= 4
    assert introduced_id in steps[joined_step - 1].scheduled_agent_ids
    assert entry.state.agents[introduced_id]["created_step"] == joined_step
    definitions = await container.snapshot.load_runtime_agent_definitions(world_id)
    assert definitions is not None
    [definition] = definitions["characters"]
    assert definition["soul_data"]["name"] == "沈砚"
    assert definition["agent_id"] == introduced_id
    assert definition["tier"] == "background"
    assert latest.state.agents[introduced_id]["created_step"] == joined_step
    assert all("definition" not in record for record in latest.state.agents.values())
    assert any(
        event["initiator_id"] == introduced_id and not event["not_executed"]
        for event in entry.events_of("action")
    )
    for step in range(5):
        view = await manager.create_replayer(world_id).get_step(step)
        scopes = [*view.locations.values(), view.transit]
        assert {a.agent_id for scope in scopes for a in scope.agents} == (
            initial_ids | {introduced_id} if step >= joined_step else initial_ids
        )
    assert await container.snapshot.load(world_id, 0) == opening
    assert latest.state.agents[introduced_id]["last_decision_step"] >= joined_step
    await application.shutdown()

    resumed_application = NarrativeApplication(container, test_config, catalog=catalog)
    restored = await resumed_application.restore_session(world_id)
    restored_agent = restored.agents[introduced_id]
    assert restored_agent.personality.soul == live.personality.soul
    assert restored.directory.agent_name(introduced_id) == "沈砚"
    text = "沈砚突然病逝。"
    menu = resumed_application.directive_prompt(world_id, text).menus["cast"]
    person = next(int(index) for index, name in menu.items() if name == "沈砚")
    container.llm_router.get(LLMScene.DIRECTIVE).fixed_response = json.dumps({
        "feasible": True, "narrative_desc": text,
        "mutations": [{"kind": "vitality", "person": person, "effect": "kill", "observation": text}],
    }, ensure_ascii=False)
    assert (await resumed_application.submit_directive(world_id, text)).accepted
    death_step = resumed_application.get_session(world_id).task
    assert death_step is not None
    await death_step
    assert not restored_agent.is_active
    assert restored.environment.get_body_location(introduced_id) == UNPLACED
    _request_character(gate, persona, "许钧")
    later_steps = await resumed_application.run_world(world_id, steps=3)
    assert all(introduced_id not in step.scheduled_agent_ids for step in later_steps)
    assert set(restored.agents) == initial_ids | {introduced_id}
    after_death = await container.snapshot.load_latest(world_id)
    assert after_death is not None
    assert after_death.state.agents[introduced_id]["vitality"] == 0
    assert after_death.state.agents[introduced_id]["created_step"] == joined_step
    assert await container.snapshot.load_runtime_agent_definitions(world_id) == definitions
    assert len(persona.call_history) == build_calls + 1

    reset = await resumed_application.reset_session(world_id)
    assert set(reset.agents) == initial_ids
    assert set(await manager.character_identities(world_id)) == initial_ids
    assert set(await manager.character_profiles(world_id)) == initial_ids
    assert await container.snapshot.load(world_id, 0) == opening
    _request_character(gate, persona, "沈砚")
    await resumed_application.run_world(world_id, steps=3)
    [next_id] = set(reset.agents) - initial_ids
    assert next_id != introduced_id
    assert reset.directory.agent_name(next_id) == "沈砚"
    assert len(persona.call_history) == build_calls + 2
    assert await container.snapshot.load(world_id, 0) == opening
    await resumed_application.shutdown()


@pytest.mark.asyncio
async def test_invalid_or_unprepared_candidate_never_enters_world(
    mock_build_container: Container, test_config: Config, monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = mock_build_container
    application = NarrativeApplication(container, test_config, catalog=WorldCatalog(None))
    world_id = await application.build_world("玄武门之变", template="changan_iso")
    world = await application.confirm_world(world_id)
    persona = MockLLMProvider()
    container.llm_router = LLMRouter({scene: persona for scene in LLMScene})
    admission = AgentAdmission(world, container, limit=2)
    generator = CharacterGenerator(container.llm_router)
    existing = next(iter(world.agents.values()))
    location = existing.personality.state.current_location
    menu = [(location, world.directory.location_name(location))]
    name = "沈砚"
    premise = "旧账的保管人正在寻找散失的账册。"
    _request_character(MockLLMProvider(), persona, name)
    fields = json.loads(persona.fixed_response)

    for invalid in ({"location_index": 2}, {"long_term_goals": []}):
        persona.fixed_response = json.dumps({**fields, **invalid}, ensure_ascii=False)
        assert await generator.generate(name, premise, "", menu) is None

    persona.fixed_response = json.dumps({**fields, "name": "冒名者"}, ensure_ascii=False)
    duplicate = await generator.generate(existing.personality.soul.name, premise, "", menu)
    assert duplicate is not None
    assert await admission.add_agent(duplicate, step=1) is None
    definition = await generator.generate(name, premise, "", menu)
    assert definition is not None
    assert definition.soul.name == name
    assert await admission.add_agent(definition, step=0) is None
    assert await admission.add_agent(replace(definition, tier=AgentTier.MAIN), step=1) is None
    assert await AgentAdmission(world, container, limit=0).add_agent(definition, step=1) is None
    for store, method in (
        (container.vector_store, "create_collection"),
        (container.snapshot, "save_runtime_agent_definitions"),
    ):
        with monkeypatch.context() as failure:
            write = AsyncMock(side_effect=OSError("offline"))
            failure.setattr(store, method, write)
            assert await admission.add_agent(definition, step=1) is None
            write.assert_awaited()
        assert world.remaining_agent_slots(2) == 2
        assert definition.agent_id not in world.agents
        assert world.directory.describe(definition.agent_id) is None
        assert definition.agent_id not in world.environment.body_locations([definition.agent_id])
    await application.shutdown()
