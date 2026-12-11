"""Unit tests for the narrative editor (a pure narrative channel adapter).

Contract (see the engine/narrative_editor.py module docstring):
- Scope: only pacing control + channel adaptation; never mutates agents / world
- No agent mutation (no personality.* / need_engine.* / memory_system.* calls)
- Data-driven: no EventCategory / AgentEventType / GlobalEventType enums
- The LLM picks the channels (broadcast / message fields in its JSON output)
- Multiple channels may be used together
- World mutations go through engine/world_mutation.py
- Agents react autonomously
- Communication goes only through BroadcastChannel / MessageSystem
"""

from __future__ import annotations

import asyncio
import gc
import json
from collections.abc import Sequence
from unittest.mock import AsyncMock

import pytest

from agent.agent import Agent
from agent.decision import DecisionEngine
from agent.memory import MemorySystem
from agent.need import NeedEngine
from agent.personality import PersonalityLayer, SoulLayer
from agent.relation import RelationSystem
from core.interfaces.condition import BodyCondition
from core.interfaces.llm import LLMMessage, LLMResponse, LLMScene
from core.interfaces.perception import Broadcast, BroadcastType
from core.prompts import PHENOMENON_DEFINITION
from engine.broadcast import BroadcastChannel
from engine.clock import GlobalClock, WorldTime, WorldTimeConfig
from engine.directory import LiveWorldDirectory
from engine.environment import EnvironmentSystem
from engine.space import SpaceManager
from engine.narrative_editor import InjectionDecision, NarrativeEditorSettings, NarrativeEditor, _Menu
from engine.execution_processor import ExecutionProcessor
from engine.executors.registry import ActionExecutorRegistry
from engine.injection import Author, InjectionDispatcher, InjectionRecord, serialize_injection
from engine.message_system import MessageSystem
from agent.definition import AgentDefinition
from tests.unit.world_setups import setup_of
from engine.world_mutation import AddAgent, AddAgentMutation, WorldMutationChannel
from providers.message.in_memory import InMemoryMessageProvider
from core.interfaces.urgency import Urgency

# A brief built outside a check has no menu, so every place and thing falls to 【此外还有的】.
_EMPTY_MENU = _Menu(places=[], entities=[], place_rows=[], entity_rows=[])


def _gate(inject: bool = True, reason: str = "节奏需要") -> str:
    """Stub response for the reason-first pacing gate."""
    return json.dumps({"reason": reason, "decision": "event" if inject else "none"})


def _joined(messages) -> str:
    """Join all messages of one LLM call into one string, for assertions that don't care whether a
    phrase sits in the system or the user part of the prefix-cache split.
    """
    return "\n".join(getattr(m, "content", "") for m in messages)


# ─────────────────────────────────────────────────────────────────────────────
# Test fixtures / helpers
# ─────────────────────────────────────────────────────────────────────────────


class _EventRouter:
    """LLM router stub. Returns responses in call order; once exhausted, returns a "don't inject" gate
    so nothing raises."""

    def __init__(self, responses: Sequence[str]) -> None:
        self._responses = iter(responses)
        self.calls: list[tuple[LLMScene, list[LLMMessage]]] = []

    async def complete(
        self,
        scene: LLMScene,
        messages: list[LLMMessage],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        **kwargs,
    ) -> LLMResponse:
        self.calls.append((scene, list(messages)))
        return LLMResponse(
            content=next(self._responses, _gate(False)),
            input_tokens=0,
            output_tokens=0,
            model="event-test",
        )


def _world_time(step: int = 1) -> WorldTime:
    return WorldTime.from_step(step, WorldTimeConfig(start_hour=6, seconds_per_step=60))


def _build_agent(
    container, *, world_id: str, agent_id: str, name: str, background: str = "", life_goal: str = "",
) -> Agent:
    return Agent(
        world_id=world_id,
        agent_id=agent_id,
        personality=PersonalityLayer(
            soul=SoulLayer(
                name=name,
                role="court_official",
                agent_id=agent_id,
                core_traits=["careful"],
                core_values=["order"],
                background=background,
                life_goal=life_goal,
            )
        ),
        decision_engine=DecisionEngine(container.llm_router),
        llm_router=container.llm_router,
        memory_system=MemorySystem(
            container.llm_router,
            container.embedding,
            container.vector_store,
            world_id=world_id,
            agent_id=agent_id,
        ),
        need_engine=NeedEngine(container.llm_router),
        relation_system=RelationSystem(world_id=world_id, agent_id=agent_id),
    )


def _narrative_editor(
    container,
    *,
    router: _EventRouter | None = None,
    world_id: str = "world-1",
    broadcast_channel: BroadcastChannel | None = None,
    directory: LiveWorldDirectory | None = None,
    agents: dict | None = None,
    environment: EnvironmentSystem | None = None,
    **kwargs,
) -> NarrativeEditor:
    """``environment`` is the world mutations land in; tests that check only dispatch use an empty one."""
    environment = environment or EnvironmentSystem()
    message_system = MessageSystem(container.message_provider, world_id=world_id)
    if directory is None:
        directory = LiveWorldDirectory.from_agents(agents or {}, environment)
    return NarrativeEditor(
        llm_router=router or _EventRouter([]),
        snapshot_provider=container.snapshot,
        dispatcher=InjectionDispatcher(
            broadcast_channel=broadcast_channel or BroadcastChannel(),
            message_system=message_system,
            mutation_channel=_mutation_channel(
                environment,
                add_agent=kwargs.get("add_agent"),
            ),
            environment=environment,
            directory=directory,
        ),
        directory=directory,
        generate_character=kwargs.get("generate_character"),
        remaining_agent_slots=kwargs.get("remaining_agent_slots"),
        settings=NarrativeEditorSettings(
            narrative_theme=kwargs.get("narrative_theme", "权力与亲情的撕扯"),
            enabled=kwargs.get("enabled", True),
            max_injections_per_window=kwargs.get("max_injections_per_window", 2),
            quota_window=kwargs.get("quota_window", 20),
            check_interval=kwargs.get("check_interval", 6),
        ),
    )


def _locations_of(agents: dict) -> dict[str, str]:
    """The ``agent_locations`` the runtime passes, here from each fixture agent's own record (the
    two agree in these fixtures; tests about them disagreeing pass the mapping explicitly)."""
    return {aid: a.personality.state.current_location for aid, a in agents.items()}


def _messages(system: NarrativeEditor) -> MessageSystem:
    """Where the editor's directed messages land: the dispatcher's MessageSystem."""
    return system._dispatcher._message_system


def _mutation_channel(
    environment: EnvironmentSystem | None = None, *,
    add_agent: AddAgent | None = None,
) -> WorldMutationChannel:
    environment = environment or EnvironmentSystem()
    return WorldMutationChannel(
        environment=environment,
        seconds_per_step=3600,
        add_agent=add_agent,
        processor=ExecutionProcessor(
            executor_registry=ActionExecutorRegistry(),
            environment=environment,
            message_system=MessageSystem(InMemoryMessageProvider(), world_id="world-1"),
            directory=LiveWorldDirectory.from_agents({}, environment),
        ),
    )


def _plan_json(
    *,
    narrative_desc: str = "测试事件",
    is_positive: bool | None = None,
    broadcast: dict | None = None,
    message: dict | None = None,
    **things: dict | None,
) -> str:
    return json.dumps(
        {
            "narrative_desc": narrative_desc,
            "is_positive": is_positive,
            **things,
            "broadcast": broadcast,
            "message": message,
        }
    )


async def _run_check(
    system: NarrativeEditor,
    *,
    current_step: int,
    world_time: WorldTime,
    world_id: str,
    all_agents: dict,
    clock: object | None = None,  # unused
    space: SpaceManager | None = None,
    entities: Sequence = (),
    agent_locations: dict | None = None,
) -> dict | None:
    """Drive one full event check synchronously (pacing gate -> gate + plan -> commit).

    Production exposes only the fire-and-forget poll_injection; these tests cover dispatch / parsing /
    fallback, not background scheduling, so this drives the internals directly.
    """
    if not system._passes_rule_check(current_step):
        return None
    plan = await system._generate_plan(
        current_step, world_time, world_id, all_agents,
        _locations_of(all_agents) if agent_locations is None else agent_locations,
        space if space is not None else SpaceManager(), entities, {}, guide=None,
    )
    if plan is None:
        return None
    committed = await system._commit_plan(plan, current_step, all_agents)
    return None if committed is None else serialize_injection(committed.record)


# ─────────────────────────────────────────────────────────────────────────────
# Constructor / rule gates
# ─────────────────────────────────────────────────────────────────────────────


def test_constructor_rejects_invalid_config(container) -> None:
    with pytest.raises(ValueError, match="check_interval"):
        _narrative_editor(container, check_interval=0)
    with pytest.raises(ValueError, match="max_injections_per_window"):
        _narrative_editor(container, max_injections_per_window=-1)
    with pytest.raises(ValueError, match="quota_window"):
        _narrative_editor(container, quota_window=0)


def test_rule_check_respects_check_interval(container) -> None:
    system = _narrative_editor(container, check_interval=6)
    assert system._passes_rule_check(current_step=7) is False
    assert system._passes_rule_check(current_step=12) is True


def test_rule_check_respects_window_quota(container) -> None:
    """Window filled -> gate closes; window slides past -> reopens (the quota is not a lifetime total)."""
    system = _narrative_editor(container, max_injections_per_window=2, quota_window=20,
                           check_interval=1)
    for event in (
        InjectionRecord(id="e1", triggered_step=1, narrative_desc="x", is_positive=None,
                   dispatched_to=["broadcast"]),
        InjectionRecord(id="e2", triggered_step=2, narrative_desc="y", is_positive=None,
                   dispatched_to=["message"]),
    ):
        system._ledger.record(event)
    assert system._passes_rule_check(current_step=20) is False   # both within window (0,20]
    assert system._passes_rule_check(current_step=21) is True    # e1 slides out of the window -> frees one slot
    assert system._passes_rule_check(current_step=50) is True    # window now empty


def test_disabled_narrative_editor_never_passes_rule_check(container) -> None:
    """enabled=False master switch: even with every other gate passing, rule check short-circuits to False."""
    system = _narrative_editor(container, enabled=False, check_interval=1)
    assert system._passes_rule_check(current_step=10) is False


@pytest.mark.asyncio
async def test_disabled_narrative_editor_skips_injection_and_llm(container) -> None:
    """enabled=False: the event check short-circuits: no injection, no LLM calls."""
    world_id = "world-1"
    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="不该出现",
        broadcast={"content": "...", "severity": "low", "location_scope": None},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            enabled=False, check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="X")}

    fired = await _run_check(system, 
        current_step=2, world_time=_world_time(2), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )

    assert fired is None
    assert system.list_injections() == []
    assert router.calls == []  # neither gate nor plan was called


# ─────────────────────────────────────────────────────────────────────────────
# fire-and-forget poll_injection (the only runtime entry: use a ready event, else generate in background)
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_poll_event_empty_returns_none_and_schedules(container) -> None:
    """First poll: nothing ready -> returns None and starts one background generation (non-blocking)."""
    world_id = "world-1"
    router = _EventRouter([_gate(True), _plan_json(
        broadcast={"content": "x", "severity": "low", "location_scope": None})])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")}

    fired = await system.poll_injection(current_step=1, world_time=_world_time(1),
                                    world_id=world_id, all_agents=agents, agent_locations=_locations_of(agents),
                                    space=SpaceManager(), entities=[], npc_locations={})
    assert fired is None
    assert system._inflight is not None          # background generation started
    await system.aclose()


@pytest.mark.asyncio
async def test_poll_event_roundtrip_generates_then_commits(container) -> None:
    """The poll on step N starts generation and returns None; once it finishes, a later poll commits:
    dispatch + return the event. deliver_step = commit step, so it is perceivable that same step
    (consume runs before collect)."""
    world_id = "world-1"
    bc = BroadcastChannel()
    router = _EventRouter([_gate(True), _plan_json(
        narrative_desc="暴雨袭击",
        is_positive=False,
        broadcast={"content": "天降暴雨,街道泥泞", "severity": "medium", "location_scope": None},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            broadcast_channel=bc, check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")}

    # Step 1: nothing ready -> start in background, non-blocking.
    assert await system.poll_injection(current_step=1, world_time=_world_time(1),
                                   world_id=world_id, all_agents=agents, agent_locations=_locations_of(agents),
                                    space=SpaceManager(), entities=[], npc_locations={}) is None
    await system._inflight  # let background generation finish (awaited explicitly in the test)

    # Step 2: ready -> commit. deliver_step=2, perceivable this step.
    fired = await system.poll_injection(current_step=2, world_time=_world_time(2),
                                    world_id=world_id, all_agents=agents, agent_locations=_locations_of(agents),
                                    space=SpaceManager(), entities=[], npc_locations={})
    assert fired is not None
    assert fired.record.dispatched_to == ["broadcast"]
    assert fired.record.triggered_step == 2       # commit step, not trigger step
    assert len(bc.peek_pending()) == 1
    assert bc.peek_pending()[0].deliver_step == 2
    assert len(system.list_injections()) == 1        # quota is counted at commit
    assert system._inflight is None              # ready was consumed; no new generation this step


@pytest.mark.asyncio
async def test_poll_event_single_in_flight(container) -> None:
    """One in flight: polling again while a task is pending doesn't start a second one."""
    world_id = "world-1"
    router = _EventRouter([_gate(True), _plan_json(
        broadcast={"content": "x", "severity": "low", "location_scope": None})])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")}

    await system.poll_injection(current_step=1, world_time=_world_time(1),
                            world_id=world_id, all_agents=agents, agent_locations=_locations_of(agents),
                                    space=SpaceManager(), entities=[], npc_locations={})
    first = system._inflight
    await system.poll_injection(current_step=1, world_time=_world_time(1),
                            world_id=world_id, all_agents=agents, agent_locations=_locations_of(agents),
                                    space=SpaceManager(), entities=[], npc_locations={})
    assert system._inflight is first  # not replaced
    await system.aclose()


@pytest.mark.asyncio
async def test_poll_event_gate_no_fires_nothing(container) -> None:
    """Gate says no -> background task ends with None; poll emits nothing and counts nothing."""
    world_id = "world-1"
    bc = BroadcastChannel()
    router = _EventRouter([_gate(False)])  # gate says don't inject, so plan is never called
    system = _narrative_editor(container, router=router, world_id=world_id,
                            broadcast_channel=bc, check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")}

    await system.poll_injection(current_step=1, world_time=_world_time(1),
                            world_id=world_id, all_agents=agents, agent_locations=_locations_of(agents),
                                    space=SpaceManager(), entities=[], npc_locations={})
    await system._inflight
    fired = await system.poll_injection(current_step=2, world_time=_world_time(2),
                                    world_id=world_id, all_agents=agents, agent_locations=_locations_of(agents),
                                    space=SpaceManager(), entities=[], npc_locations={})
    assert fired is None
    assert system.list_injections() == []            # not counted
    assert bc.peek_pending() == []
    await system.aclose()


@pytest.mark.asyncio
async def test_aclose_cancels_in_flight_generation(container) -> None:
    """aclose cancels the in-flight task and leaves nothing pending."""
    world_id = "world-1"
    router = _EventRouter([_gate(True), _plan_json(
        broadcast={"content": "x", "severity": "low", "location_scope": None})])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")}

    await system.poll_injection(current_step=1, world_time=_world_time(1),
                            world_id=world_id, all_agents=agents, agent_locations=_locations_of(agents),
                                    space=SpaceManager(), entities=[], npc_locations={})
    assert system._inflight is not None
    await system.aclose()
    assert system._inflight is None


@pytest.mark.asyncio
async def test_aclose_retrieves_the_exception_of_an_already_finished_generation() -> None:
    """A task that already finished with an exception must still have its result retrieved, or the
    exception surfaces only as a warning at GC. Skipping everything when ``done()`` misses this.

    Asserts the real symptom (the loop's exception handler on collection). Don't assert on
    ``task.exception()``: asking counts as retrieving, so the test would pass regardless.
    """
    system = NarrativeEditor.__new__(NarrativeEditor)   # only aclose is under test; skip the full dependency set

    loop = asyncio.get_running_loop()
    reported: list[dict] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    try:
        async def boom() -> None:
            raise RuntimeError("generation blew up after the last poll")

        task = asyncio.create_task(boom())
        await asyncio.sleep(0)                  # let it finish with nobody reading the exception
        assert task.done()
        system._inflight = task

        await system.aclose()
        assert system._inflight is None

        del task                                # drop the last reference
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)

    assert not reported, f"aclose 没取回异常,GC 时被报了出来: {reported}"


# ─────────────────────────────────────────────────────────────────────────────
# restore_state — throttle recovery on session restore
# ─────────────────────────────────────────────────────────────────────────────


def test_restore_state_rehydrates_window_quota(container) -> None:
    """A restored NarrativeEditor keeps counting prior injections inside its window."""
    system = _narrative_editor(container, max_injections_per_window=2, quota_window=40,
                           check_interval=6)
    # Two events already fired in the prior session — serialized as snapshots stored them.
    fired = [
        serialize_injection(
            InjectionRecord(id="e1", triggered_step=6, narrative_desc="alpha",
                       is_positive=True, dispatched_to=["broadcast"], metadata={"k": "v"})
        ),
        serialize_injection(
            InjectionRecord(id="e2", triggered_step=30, narrative_desc="beta",
                       is_positive=None, dispatched_to=["message"], metadata={})
        ),
    ]

    system.restore_state(fired)

    # Both prior events sit inside the 40-step window → quota full, gate closed.
    assert len(system.list_injections()) == 2
    assert system._passes_rule_check(current_step=42) is False
    # Window slid past both → quota free again (a restore must not freeze the world).
    assert system._passes_rule_check(current_step=72) is True
    # Rehydrated events round-trip through the public serializer.
    assert serialize_injection(system.list_injections()[0])["narrative_desc"] == "alpha"


def test_restore_state_counts_director_free_history(container) -> None:
    """Without restore the window would start empty; restore re-arms it."""
    system = _narrative_editor(container, max_injections_per_window=1, quota_window=24,
                           check_interval=6)
    fired = [
        serialize_injection(
            InjectionRecord(id="e1", triggered_step=30, narrative_desc="last",
                       is_positive=None, dispatched_to=["broadcast"], metadata={})
        ),
    ]

    system.restore_state(fired)

    # Next check_interval-aligned step is still inside the 24-step window → blocked.
    assert system._passes_rule_check(current_step=36) is False
    assert system._passes_rule_check(current_step=54) is True


def test_restore_state_ignores_empty_and_malformed_events(container) -> None:
    system = _narrative_editor(container, max_injections_per_window=2)
    system.restore_state([])
    assert system.list_injections() == []
    # Entries without a usable step are skipped, not crashed on.
    system.restore_state([{"id": "x"}, "not-a-mapping", {"step": "bad"}])
    assert system.list_injections() == []


# ─────────────────────────────────────────────────────────────────────────────
# Core channel contracts
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_pure_broadcast_plan_dispatches_only_broadcast(container) -> None:
    """Broadcast-only plan -> published only to BroadcastChannel, not the message queue."""
    world_id = "world-1"
    bc = BroadcastChannel()
    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="暴雨袭击",
        is_positive=False,
        broadcast={"content": "天降暴雨,街道泥泞", "severity": "medium", "location_scope": None},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            broadcast_channel=bc, check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")}

    fired = await _run_check(system, 
        current_step=1, world_time=_world_time(1), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )

    assert fired is not None
    assert fired["dispatched_to"] == ["broadcast"]
    assert fired["narrative_desc"] == "暴雨袭击"
    assert fired["is_positive"] is False
    assert len(bc.peek_pending()) == 1
    assert bc.peek_pending()[0].content == "天降暴雨,街道泥泞"
    assert bc.peek_pending()[0].severity == "medium"
    assert await _messages(system).peek_pending() == []


@pytest.mark.asyncio
async def test_pure_message_plan_dispatches_only_message(container) -> None:
    """Message-only plan -> published only to MessageSystem, not broadcast."""
    world_id = "world-1"
    bc = BroadcastChannel()
    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="李世民心头不安",
        is_positive=False,
        message={"content": "你心头突然涌起一阵莫名的不安", "recipients": [1], "urgency": "high"},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            broadcast_channel=bc, check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")}

    fired = await _run_check(system, 
        current_step=1, world_time=_world_time(1), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )

    assert fired is not None
    assert fired["dispatched_to"] == ["message"]
    assert bc.peek_pending() == []
    pending = await _messages(system).peek_pending()
    assert len(pending) == 1
    msg = pending[0]
    assert msg.sender_id == "narrator"
    assert msg.sender_name == "匿名"
    assert msg.anonymous
    assert msg.recipients == ["a1"]
    assert msg.urgency == Urgency.HIGH
    # Injection authors are not people in the story; anonymity also withholds their identity.
    assert msg.sender_is_agent is False
    assert msg.metadata == {"source": "system"}
    assert msg.metadata.get("source") == "system"


@pytest.mark.asyncio
async def test_dual_channel_plan_dispatches_both(container) -> None:
    """Broadcast + message both set -> each channel publishes once; dispatched_to order is fixed."""
    world_id = "world-1"
    bc = BroadcastChannel()
    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="皇帝驾崩",
        is_positive=False,
        broadcast={"content": "宫中传来噩耗,皇帝昨夜驾崩", "severity": "high", "location_scope": None},
        message={"content": "父皇驾崩,你心如刀绞", "recipients": [1, 2], "urgency": "high"},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            broadcast_channel=bc, check_interval=1)
    agents = {
        "a1": _build_agent(container, world_id=world_id, agent_id="a1", name="李世民"),
        "a2": _build_agent(container, world_id=world_id, agent_id="a2", name="李建成"),
    }

    fired = await _run_check(system, 
        current_step=1, world_time=_world_time(1), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )

    assert fired is not None
    assert fired["dispatched_to"] == ["broadcast", "message"]  # fixed order
    assert len(bc.peek_pending()) == 1
    pending = await _messages(system).peek_pending()
    assert len(pending) == 1
    assert pending[0].recipients == ["a1", "a2"]


# ─────────────────────────────────────────────────────────────────────────────
# Failure semantics (failures don't consume quota)
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_invalid_json_does_not_consume_event_quota(container) -> None:
    """LLM returns invalid JSON -> return None; the ledger doesn't grow (no window quota consumed)."""
    world_id = "world-1"
    router = _EventRouter([_gate(), "this is not valid json {{{"])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="X")}

    fired = await _run_check(system, 
        current_step=5, world_time=_world_time(5), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )

    assert fired is None
    assert system.list_injections() == []


@pytest.mark.asyncio
async def test_both_channels_null_drops_event(container) -> None:
    """LLM plan with both channels null -> dropped, no quota consumed."""
    world_id = "world-1"
    router = _EventRouter([_gate(), _plan_json(narrative_desc="空事件")])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="X")}

    fired = await _run_check(system, 
        current_step=3, world_time=_world_time(3), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )

    assert fired is None
    assert system.list_injections() == []


@pytest.mark.asyncio
async def test_invalid_recipients_degrades_message_channel(container) -> None:
    """All recipients invalid -> the message part falls away; if broadcast is null too, the whole
    event is dropped."""
    world_id = "world-1"
    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="无效定向",
        message={"content": "...", "recipients": [99, "x", -1], "urgency": "normal"},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="X")}

    fired = await _run_check(system, 
        current_step=2, world_time=_world_time(2), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )
    # broadcast also null -> whole event dropped
    assert fired is None
    assert system.list_injections() == []


@pytest.mark.asyncio
async def test_invalid_recipients_keeps_broadcast(container) -> None:
    """All recipients invalid but broadcast valid -> the event is kept and only broadcast is dispatched."""
    world_id = "world-1"
    bc = BroadcastChannel()
    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="只剩广播",
        broadcast={"content": "城内有动静", "severity": "low", "location_scope": None},
        message={"content": "...", "recipients": [99], "urgency": "normal"},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            broadcast_channel=bc, check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="X")}

    fired = await _run_check(system, 
        current_step=1, world_time=_world_time(1), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )

    assert fired is not None
    assert fired["dispatched_to"] == ["broadcast"]
    assert len(bc.peek_pending()) == 1
    assert await _messages(system).peek_pending() == []


# ─────────────────────────────────────────────────────────────────────────────
# IndexedRef + normalization
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_indexed_ref_resolves_recipients_correctly(container) -> None:
    """recipients: [1, 3] in a 3-agent world resolves to the agent_ids of #1 and #3."""
    world_id = "world-1"
    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="点名",
        message={"content": "...", "recipients": [1, 3], "urgency": "normal"},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            check_interval=1)
    # order matters: #1=a1, #2=a2, #3=a3
    agents = {
        "a1": _build_agent(container, world_id=world_id, agent_id="a1", name="一"),
        "a2": _build_agent(container, world_id=world_id, agent_id="a2", name="二"),
        "a3": _build_agent(container, world_id=world_id, agent_id="a3", name="三"),
    }

    await _run_check(system, 
        current_step=1, world_time=_world_time(1), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )

    pending = await _messages(system).peek_pending()
    assert len(pending) == 1
    assert pending[0].recipients == ["a1", "a3"]


@pytest.mark.asyncio
async def test_severity_urgency_normalization(container) -> None:
    """Invalid severity / urgency from the LLM -> falls back to 'low' / NORMAL."""
    world_id = "world-1"
    bc = BroadcastChannel()
    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="归一化测试",
        broadcast={"content": "...", "severity": "紧急", "location_scope": None},
        message={"content": "...", "recipients": [1], "urgency": "极高"},  # not an enum literal
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            broadcast_channel=bc, check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="X")}

    await _run_check(system, 
        current_step=1, world_time=_world_time(1), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )

    assert bc.peek_pending()[0].severity == "low"  # invalid severity -> low
    pending = await _messages(system).peek_pending()
    assert pending[0].urgency == Urgency.NORMAL   # invalid urgency -> NORMAL


@pytest.mark.asyncio
async def test_is_positive_chinese_aliases(container) -> None:
    """is_positive accepts the string aliases '正面' / '负面' / '中性'."""
    world_id = "world-1"
    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="测试",
        is_positive="正面",
        broadcast={"content": "...", "severity": "low", "location_scope": None},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="X")}

    fired = await _run_check(system, 
        current_step=1, world_time=_world_time(1), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )
    assert fired["is_positive"] is True


@pytest.mark.asyncio
async def test_unknown_location_scope_degrades_to_null(container) -> None:
    """Unknown location_id from the LLM -> location_scope falls back to null; the event still dispatches."""
    world_id = "world-1"
    bc = BroadcastChannel()
    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="未知地点",
        broadcast={"content": "...", "severity": "low", "location_scope": "不存在的地方"},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            broadcast_channel=bc, check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="X")}
    agents["a1"].personality.update_location(location="palace")

    fired = await _run_check(system, 
        current_step=1, world_time=_world_time(1), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )

    assert fired is not None
    assert bc.peek_pending()[0].location_scope is None


@pytest.mark.asyncio
async def test_location_scope_index_resolves_to_location_id(container) -> None:
    """location_scope uses an IndexedRef index: `1` -> the location_id of the first candidate place."""
    from core.interfaces.place import Place

    world_id = "world-1"
    bc = BroadcastChannel()
    env = EnvironmentSystem()
    env.space.register_place(Place(
        place_id="palace_throne", name="太极殿", ))
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")}
    agents["a1"].personality.update_location(location="palace_throne")
    directory = LiveWorldDirectory.from_agents(agents, env)

    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="殿内异动",
        broadcast={"content": "殿中烛火无风自灭", "severity": "high", "location_scope": 1},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            broadcast_channel=bc, directory=directory,
                            check_interval=1)

    fired = await _run_check(system, 
        current_step=1, world_time=_world_time(1), world_id=world_id,
        all_agents=agents, space=env.space, clock=GlobalClock(WorldTimeConfig()),
    )

    assert fired is not None
    # index 1 -> the real location_id of the (only) candidate place
    assert bc.peek_pending()[0].location_scope == "palace_throne"


@pytest.mark.asyncio
async def test_location_scope_true_is_not_read_as_the_first_place(container) -> None:
    """``true`` is not an index: it points at no place and must fall back to world-wide.

    ``int(True)`` is 1, so it would pass as "item 1" and silently confine a world-wide broadcast to
    the first place on the menu (``false`` gives 0, out of range, and already falls back).
    """
    from core.interfaces.place import Place

    world_id = "world-1"
    bc = BroadcastChannel()
    env = EnvironmentSystem()
    env.space.register_place(Place(place_id="palace_throne", name="太极殿"))
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")}
    agents["a1"].personality.update_location(location="palace_throne")
    directory = LiveWorldDirectory.from_agents(agents, env)

    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="殿内异动",
        broadcast={"content": "殿中烛火无风自灭", "severity": "high", "location_scope": True},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                           broadcast_channel=bc, directory=directory, check_interval=1)

    fired = await _run_check(system,
        current_step=1, world_time=_world_time(1), world_id=world_id,
        all_agents=agents, space=env.space, clock=GlobalClock(WorldTimeConfig()),
    )

    assert fired is not None
    assert bc.peek_pending()[0].location_scope is None   # world-wide, not "the first place"


@pytest.mark.asyncio
async def test_reason_first_gate_inject_false_skips(container) -> None:
    """Reason-first gate returns none -> no injection (even if a valid plan would follow)."""
    world_id = "world-1"
    router = _EventRouter([_gate(inject=False), _plan_json(
        narrative_desc="本不该出现",
        broadcast={"content": "...", "severity": "low", "location_scope": None},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="X")}

    fired = await _run_check(system, 
        current_step=1, world_time=_world_time(1), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )

    assert fired is None
    assert system.list_injections() == []
    # plan call never happened (gate blocked it); router called once (the gate)
    assert len(router.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("decision", "remaining", "name", "premise", "expected"),
    [
        ("event", 0, {}, [], "event"),
        ("none", 2, "证人", "正在寻找证人", "none"),
        ("introduce_character", 2, "证人", "此人的利益持续受到影响", "introduce_character"),
        ("introduce_character", 0, "证人", "此人的利益持续受到影响", "none"),
        ("introduce_character", 2, " ", "此人的利益持续受到影响", "none"),
        ("introduce_character", 2, "证人", [], "none"),
        ("unknown", 2, "证人", "此人的利益持续受到影响", "none"),
    ],
)
async def test_gate_only_parses_applicable_fields(
    container, decision: str, remaining: int, name: object, premise: object, expected: str,
) -> None:
    payload = {"decision": decision, "reason": "局势变化", "name": name, "premise": premise}
    router = _EventRouter([json.dumps(payload)])
    system = _narrative_editor(container, router=router)
    result = await system._decide_injection(_world_time(), "", _EMPTY_MENU, remaining)
    assert result.decision is InjectionDecision(expected)
    assert result.name == (name if expected == "introduce_character" else "")
    assert result.premise == (premise if expected == "introduce_character" else "")


@pytest.mark.asyncio
@pytest.mark.parametrize("admitted", [False, True])
async def test_character_is_prepared_off_step_and_only_recorded_on_admission(container, admitted: bool) -> None:
    env, agents, directory = _ground_world(container)
    agent_id, name = "newcomer", "沈砚"
    newcomer = _build_agent(container, world_id="world-1", agent_id=agent_id, name=name)
    [definition] = setup_of({agent_id: {"name": name}}).characters

    async def add(candidate: AgentDefinition, step: int) -> str | None:
        if not admitted:
            return None
        env.place_agent(agent_id=agent_id, location_id="market")
        agents[agent_id] = newcomer
        return agent_id
    generate = AsyncMock(return_value=definition)
    add_agent = AsyncMock(side_effect=add)
    payload = {"decision": "introduce_character", "name": name, "premise": "证人仍有自己的打算。"}
    router = _EventRouter([json.dumps(payload)])
    system = _narrative_editor(
        container, router=router, directory=directory, environment=env,
        generate_character=generate, add_agent=add_agent, remaining_agent_slots=lambda: 2,
    )
    plan = await system._generate_plan(
        1, _world_time(1), "world", agents, _locations_of(agents), env.space, (), {}, guide=None,
    )
    assert plan is not None
    assert len(router.calls) == 1
    assert plan.mutations == [AddAgentMutation(observation="沈砚出现了。", definition=definition)]
    assert plan.broadcast is None and plan.message is None
    assert generate.await_args.args[:2] == (name, payload["premise"])
    add_agent.assert_not_awaited()
    assert system.list_injections() == []
    assert agent_id not in agents
    committed = await system._commit_plan(plan, 3, agents)
    add_agent.assert_awaited_once_with(definition, 3)
    if admitted:
        assert committed is not None
        assert name in committed.record.affected_names
        assert committed.record.dispatched_to == ["mutation"]
        assert committed.record.location_label == "西市"
        assert committed.record.narrative_desc == plan.narrative_desc == "沈砚登场了。"
        assert serialize_injection(committed.record)["added_agent_id"] == agent_id
        assert committed.record.triggered_step == 3
        assert agent_id in committed.target_ids
        assert [(item.location_id, item.text) for item in committed.observations] == [
            ("market", "沈砚出现了。"),
        ]
        assert system.list_injections() == [committed.record]
    else:
        assert committed is None
        assert system.list_injections() == []


@pytest.mark.asyncio
async def test_malformed_gate_response_is_conservative(container) -> None:
    """Gate returns invalid JSON -> conservatively "don't inject", no raise."""
    world_id = "world-1"
    router = _EventRouter(["这不是 JSON {{{"])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="X")}

    fired = await _run_check(system, 
        current_step=1, world_time=_world_time(1), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )
    assert fired is None


@pytest.mark.asyncio
async def test_brief_carries_premise_and_dossier_no_step_or_id_leak(container) -> None:
    """The brief includes 【故事前提】 + main-character profiles; gate/plan prompts leak no step or raw
    location id."""
    from core.interfaces.place import Place

    world_id = "world-1"
    env = EnvironmentSystem()
    env.space.register_place(Place(
        place_id="palace_throne", name="太极殿", ))
    # main character with role / core_values / life_goal, placed in a named location
    main = _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")
    main.is_main_character = True
    main.personality.update_location(location="palace_throne")
    agents = {"a1": main}
    directory = LiveWorldDirectory.from_agents(agents, env)

    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="测试",
        broadcast={"content": "...", "severity": "low", "location_scope": None},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            directory=directory,
                            narrative_theme="亲情与抉择",
                            check_interval=1)

    await _run_check(system, 
        current_step=5, world_time=_world_time(5), world_id=world_id,
        all_agents=agents, space=env.space, clock=GlobalClock(WorldTimeConfig()),
    )

    # both gate (calls[0]) and plan (calls[1]) carry the brief
    gate_prompt = _joined(router.calls[0][1])
    plan_prompt = _joined(router.calls[1][1])
    # The rule that a sourced phenomenon needs a place of origin is one shared text for both
    # authors (core.prompts.PHENOMENON_DEFINITION). Both sides' broadcasts go through the same
    # parse_broadcast_spec, so separate wording would give fire to one side and not the other.
    assert PHENOMENON_DEFINITION in plan_prompt
    # How to read the relation lines is a static definition: it sits in the cached system part.
    for _, messages in router.calls[:2]:
        assert messages[0].content.count("「父子:父亲」表示对方是持有者的父亲") == 1
        assert "「父子:父亲」表示对方是持有者的父亲" not in messages[-1].content
    for prompt in (gate_prompt, plan_prompt):
        assert "【故事前提】" in prompt
        assert "亲情与抉择" in prompt
        assert "核心张力" not in prompt
        assert "李世民" in prompt
        assert "Step " not in prompt
        assert "palace_throne" not in prompt
    # plan candidate places are shown by name
    assert "太极殿" in plan_prompt


@pytest.mark.asyncio
async def test_characters_block_excludes_first_person_state(container) -> None:
    """Main-character profiles hold only externally observable identity, with no emotion / dominant_need
    / short_term_goal or other first-person state."""
    world_id = "world-1"
    main = _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")
    main.is_main_character = True
    # give some first-person state and confirm it does NOT reach the brief
    main.personality.state.dominant_need = "求生欲"
    main.personality.state.short_term_goals = ["夺取兵权"]
    agents = {"a1": main}
    system = _narrative_editor(container, world_id=world_id, agents=agents,
                            narrative_theme="忠义抉择")

    brief = await system._build_narrative_summary(world_id, 5, agents, _locations_of(agents), SpaceManager(), [], {}, _EMPTY_MENU)

    assert "【角色】" in brief
    assert "李世民" in brief
    assert "求生欲" not in brief
    assert "夺取兵权" not in brief
    assert "主导需求" not in brief
    assert "当前目标" not in brief
    assert "此刻" not in brief           # emotion summary wording excluded


@pytest.mark.asyncio
async def test_characters_block_marks_the_dead_and_drops_their_living_attrs(container) -> None:
    """The dead are marked "已死亡" in the brief, with no location/vitality/situation (a leftover
    "生命垂危" would contradict the death notice); dead background characters don't count toward the
    distribution."""

    world_id = "world-1"
    dead = _build_agent(container, world_id=world_id, agent_id="a1", name="李建成")
    dead.is_main_character = True
    dead.personality.state.current_location = "玄武门"
    dead.personality.set_condition(BodyCondition(description="生命垂危"))
    dead.is_active = False
    alive = _build_agent(container, world_id=world_id, agent_id="a2", name="李世民")
    alive.is_main_character = True
    dead_bg = _build_agent(container, world_id=world_id, agent_id="a3", name="侍卫")
    dead_bg.is_active = False
    agents = {"a1": dead, "a2": alive, "a3": dead_bg}
    system = _narrative_editor(container, world_id=world_id, agents=agents)

    brief = await system._build_narrative_summary(world_id, 5, agents, {**_locations_of(agents), "a2": "东宫"}, SpaceManager(), [], {}, _EMPTY_MENU)

    dead_line = next(line for line in brief.splitlines() if "李建成" in line)
    assert "已死亡" in dead_line
    assert "现位于" not in dead_line and "生命值" not in dead_line and "生命垂危" not in dead_line
    alive_line = next(line for line in brief.splitlines() if "李世民" in line)
    assert "已死亡" not in alive_line and "现位于" in alive_line
    assert "配角:侍卫（已死亡）" in brief


@pytest.mark.asyncio
async def test_an_unplaced_body_names_no_place(container) -> None:
    """A body not on the map has no place, so the brief and the injection roster leave the place
    out instead of naming a fallback. He is still listed."""
    world_id = "world-1"
    main = _build_agent(container, world_id=world_id, agent_id="a1", name="李建成")
    main.is_main_character = True
    background = _build_agent(container, world_id=world_id, agent_id="a2", name="侍卫")
    agents = {"a1": main, "a2": background}
    system = _narrative_editor(container, world_id=world_id, agents=agents)
    unplaced: dict[str, str] = {}   # as EnvironmentSystem.body_locations leaves them out

    brief = await system._build_narrative_summary(world_id, 5, agents, unplaced, SpaceManager(), [], {}, _EMPTY_MENU)  # noqa: SLF001

    line = next(line for line in brief.splitlines() if "李建成" in line)
    assert "现位于" not in line and "生命值" in line
    assert "某地" not in brief and "此处" not in brief
    assert "配角:侍卫" in brief
    roster_line = system._person_line(main, None)  # noqa: SLF001
    assert roster_line.startswith("李建成") and "在" not in roster_line


@pytest.mark.asyncio
async def test_characters_block_puts_where_and_how_they_are_before_the_profile(container) -> None:
    """Location, vitality and situation follow the identity header, ahead of background and other
    profile fields. Buried after a long background, they'd land in the middle, where attention is
    weakest."""

    world_id = "world-1"
    bound = _build_agent(container, world_id=world_id, agent_id="a1", name="李建成",
                         background="太子,长居东宫。", life_goal="守住东宫。")
    bound.is_main_character = True
    bound.personality.set_condition(BodyCondition(description="双手被反绑"))
    agents = {"a1": bound}
    system = _narrative_editor(container, world_id=world_id, agents=agents)

    brief = await system._build_narrative_summary(world_id, 5, agents, {"a1": "东宫"}, SpaceManager(), [], {}, _EMPTY_MENU)

    line = next(line for line in brief.splitlines() if "李建成" in line)
    for now in ("现位于", "生命值", "处境双手被反绑"):
        assert line.index(now) < line.index("背景"), line
    # When profile fields end with their own full stop (common in build-time prose), the joined
    # text must not contain "。；" or "。。".
    assert "。；" not in line and not line.endswith("。。"), line


@pytest.mark.asyncio
async def test_design_menus_list_only_the_living(container) -> None:
    """Recipient/place menus list only the living: indices number the living, so #2 is the second
    living agent, not a dead one."""
    world_id = "world-1"
    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="点名",
        message={"content": "...", "recipients": [2], "urgency": "normal"},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id, check_interval=1)
    agents = {
        "a1": _build_agent(container, world_id=world_id, agent_id="a1", name="一"),
        "a2": _build_agent(container, world_id=world_id, agent_id="a2", name="死者"),
        "a3": _build_agent(container, world_id=world_id, agent_id="a3", name="三"),
    }
    agents["a2"].personality.state.current_location = "墓地"
    agents["a2"].is_active = False

    await _run_check(system, current_step=1, world_time=_world_time(1), world_id=world_id,
                     all_agents=agents)

    plan_user = router.calls[-1][1][-1].content
    menu = [line for line in plan_user.splitlines() if line.startswith("#")]
    assert not any("死者" in line or "墓地" in line for line in menu)
    pending = await _messages(system).peek_pending()
    assert pending[0].recipients == ["a3"]


def test_relations_block_carries_labels_and_history_desc(container) -> None:
    """【当前关系】 injects labels + history_summary description; no trust/affection numbers."""
    from datetime import datetime
    from core.interfaces.snapshot import WorldSnapshot, WorldState

    world_id = "world-1"
    a1 = _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")
    a2 = _build_agent(container, world_id=world_id, agent_id="a2", name="李建成")
    a1.is_main_character = True
    agents = {"a1": a1, "a2": a2}
    system = _narrative_editor(container, world_id=world_id, agents=agents)

    snap = WorldSnapshot(
        world_id=world_id, step=4, timestamp=datetime.now(),
        world_time=_world_time(4).clock_payload(),
        state=WorldState(relations={
            "a1->a2": {
                "from_id": "a1", "to_id": "a2", "to_name": "李建成",
                "labels": ["兄长", "政敌"], "history_summary": "近日数次当庭争执",
                "trust_objective": 0.2, "affection_objective": -0.6,
            }
        }),
    )
    block = system._brief_relations(snap, {"a1"})

    assert "【当前关系】" in block
    assert "李世民 对 李建成" in block
    assert "兄长、政敌" in block
    assert "近日数次当庭争执" in block
    assert "0.2" not in block and "-0.6" not in block  # trust/affection numbers excluded


def test_brief_recent_excludes_not_executed_but_keeps_genuine_failure(container) -> None:
    """【近况】 is a deeds list: not_executed (precondition unmet, never touched the world) is
    excluded, or the editor designs events around something that didn't happen. A real in-world
    failure (not_executed=False) is a deed and stays. This channel reads action events, not memory,
    so it must filter here itself."""

    world_id = "world-1"
    a1 = _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")
    a1.is_main_character = True
    agents = {"a1": a1}
    system = _narrative_editor(container, world_id=world_id, agents=agents)

    snap = _recent_snapshot(world_id, 4, [
        # Real failure: adjudication happened and ruled against -> real deed, kept.
        {"agent_id": "a1", "agent_name": "李世民", "is_main_character": True,
         "phase": "completed", "outcome": "李世民强攻宫门却被禁军击退",
         "succeeded": False, "not_executed": False},
        # Non-event: the target wasn't present and the action never touched the world ->
        # non-deed, excluded.
        {"agent_id": "a1", "agent_name": "李世民", "is_main_character": True,
         "phase": "completed", "outcome": "李世民欲面见父皇却扑了个空",
         "succeeded": False, "not_executed": True},
    ])
    block = system._brief_recent([snap], {"a1"})

    assert "被禁军击退" in block          # real failure is a deed, kept
    assert "扑了个空" not in block         # not_executed is a non-deed, excluded


def _recent_snapshot(world_id: str, step: int, actions: list[dict]):
    """A step whose events are these per-participant records, folded as the step record folds
    them, with the doers' tier in the state."""
    from tests.unit.step_view import snapshot_of

    return snapshot_of(
        step=step,
        world_time=_world_time(step).clock_payload(),
        agents={
            r["agent_id"]: {"agent_id": r["agent_id"], "agent_name": r.get("agent_name", ""),
                            "is_main_character": r.get("is_main_character", False)}
            for r in actions
        },
        records=actions,
    )


def _joint_talk(execution_id: str, initiator: tuple[str, str], other: tuple[str, str],
                *, outcome: str, phase: str = "ongoing_complete") -> list[dict]:
    """Runtime shape of a joint TALK: one record per participant, sharing execution_id and the same dialogue."""
    return [
        {"agent_id": aid, "agent_name": name, "is_main_character": True,
         "phase": phase, "outcome": outcome, "not_executed": False,
         "execution_id": execution_id, "initiator_id": initiator[0]}
        for aid, name in (initiator, other)
    ]


def test_brief_recent_folds_joint_action_into_one_line(container) -> None:
    """A joint action yields one record per participant with the same dialogue as outcome; the step
    record folds them into one event told by its initiator. Unfolded, the same dialogue would
    appear twice in 【近况】 and the gate would see double the event density."""
    world_id = "world-1"
    system = _narrative_editor(container, world_id=world_id, agents={})

    dialogue = "在崇仁坊，李世民与房玄龄的交谈：李世民：明日的事，再推一遍。"
    snap = _recent_snapshot(world_id, 4, _joint_talk(
        "talk_a1_4_abc", ("a1", "李世民"), ("a2", "房玄龄"), outcome=dialogue,
    ))
    block = system._brief_recent([snap], {"a1", "a2"})

    assert block.count(dialogue) == 1          # folded into one
    assert block.count("李世民 在崇仁坊") == 1  # represented by the initiator's record
    assert "房玄龄 在崇仁坊" not in block


def test_brief_recent_keeps_a_deed_a_main_character_took_part_in(container) -> None:
    """When a background agent starts a conversation with a main character, the deed is the main
    character's business too: it stays, once, told by whoever started it."""
    world_id = "world-1"
    system = _narrative_editor(container, world_id=world_id, agents={})

    dialogue = "在东宫，魏徵与李建成的交谈：魏徵：殿下，事不宜迟。"
    records = _joint_talk("talk_bg_5_xyz", ("bg1", "魏徵"), ("a1", "李建成"), outcome=dialogue)
    records[0]["is_main_character"] = False     # the initiator is a background character
    block = system._brief_recent([_recent_snapshot(world_id, 5, records)], {"a1"})

    assert block.count(dialogue) == 1           # the deed is there, as a single entry
    assert "魏徵 在东宫，" in block               # told by the one who started it


def test_brief_recent_folds_within_step_only(container) -> None:
    """Fold only within a step. A multi-step execution has one entry on its start step and one on its
    end step ("开始聊了起来" / full dialogue); both belong. Folding across steps would swallow the
    closing dialogue. The ongoing_ticks in between are removed by the existing filter."""
    world_id = "world-1"
    system = _narrative_editor(container, world_id=world_id, agents={})

    eid = "talk_a1_4_abc"
    begin = _recent_snapshot(world_id, 4, _joint_talk(
        eid, ("a1", "李世民"), ("a2", "房玄龄"), outcome="李世民与房玄龄开始聊了起来。",
        phase="main",
    ))
    tick = _recent_snapshot(world_id, 5, [
        {"agent_id": "a1", "agent_name": "李世民", "is_main_character": True,
         "phase": "ongoing_tick", "outcome": "交谈仍在继续，已持续约6小时。",
         "not_executed": False, "execution_id": eid, "initiator_id": "a1"},
    ])
    done = _recent_snapshot(world_id, 6, _joint_talk(
        eid, ("a1", "李世民"), ("a2", "房玄龄"), outcome="李世民：明日的事，再推一遍。",
    ))
    block = system._brief_recent([begin, tick, done], {"a1", "a2"})

    assert "开始聊了起来" in block               # the start step
    assert "明日的事，再推一遍" in block          # the end step, not folded away across steps
    assert "已持续约6小时" not in block           # ongoing_tick still excluded


def test_brief_recent_keeps_records_without_execution_id_separate(container) -> None:
    """Records without an execution_id (step-0 placement records etc.) stay separate rows and are
    never merged because they share an empty value."""
    world_id = "world-1"
    system = _narrative_editor(container, world_id=world_id, agents={})

    snap = _recent_snapshot(world_id, 0, [
        {"agent_id": "a1", "agent_name": "李世民", "is_main_character": True,
         "phase": "main", "outcome": "在崇仁坊就位", "not_executed": False},
        {"agent_id": "a2", "agent_name": "房玄龄", "is_main_character": True,
         "phase": "main", "outcome": "在东宫就位", "not_executed": False},
    ])
    block = system._brief_recent([snap], {"a1", "a2"})

    assert "在崇仁坊就位" in block
    assert "在东宫就位" in block


@pytest.mark.asyncio
async def test_prior_injections_carry_affected_names_and_location(container) -> None:
    """【已注入事件】 must say who was affected and where; affected_names/location_label survive restore."""
    from core.interfaces.place import Place

    world_id = "world-1"
    env = EnvironmentSystem()
    env.space.register_place(Place(
        place_id="palace_throne", name="太极殿", ))
    a1 = _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")
    a2 = _build_agent(container, world_id=world_id, agent_id="a2", name="李建成")
    for a in (a1, a2):
        a.is_main_character = True
        a.personality.update_location(location="palace_throne")
    agents = {"a1": a1, "a2": a2}
    directory = LiveWorldDirectory.from_agents(agents, env)

    # First injection: broadcast lands in "太极殿" (index 1) + message to a1, a2 (indices 1, 2).
    # Second injection: capture its plan prompt and check 【已注入事件】 carries names + place name.
    router = _EventRouter([
        _gate(), _plan_json(
            narrative_desc="殿中惊变",
            broadcast={"content": "殿内灯烛尽灭", "severity": "high", "location_scope": 1},
            message={"content": "一阵寒意袭来", "recipients": [1, 2], "urgency": "high"},
        ),
        _gate(), _plan_json(narrative_desc="第二事件",
                            broadcast={"content": "...", "severity": "low", "location_scope": None}),
    ])
    system = _narrative_editor(container, router=router, world_id=world_id, directory=directory,
                            max_injections_per_window=5, check_interval=1)

    first = await _run_check(system, 
        current_step=1, world_time=_world_time(1), world_id=world_id,
        all_agents=agents, space=env.space, clock=GlobalClock(WorldTimeConfig()),
    )
    assert first is not None
    # the ledger entry holds narrative-layer referents
    ev = system.list_injections()[0]
    assert ev.affected_names == ["李世民", "李建成"]
    assert ev.location_label == "太极殿"

    await _run_check(system, 
        current_step=2, world_time=_world_time(2), world_id=world_id,
        all_agents=agents, space=env.space, clock=GlobalClock(WorldTimeConfig()),
    )
    second_plan_prompt = _joined(router.calls[3][1])
    assert "【已注入事件】" in second_plan_prompt
    assert "殿中惊变" in second_plan_prompt
    assert "李世民" in second_plan_prompt and "李建成" in second_plan_prompt
    assert "太极殿" in second_plan_prompt

    # names/place names survive restore (serialize -> restore round trip)
    serialized = [serialize_injection(ev) for ev in system.list_injections() if ev.triggered_step == 1]
    fresh = _narrative_editor(container, world_id=world_id, directory=directory)
    fresh.restore_state(serialized)
    restored = fresh.list_injections()[0]
    assert restored.affected_names == ["李世民", "李建成"]
    assert restored.location_label == "太极殿"


# ─────────────────────────────────────────────────────────────────────────────
# Serialize schema (one field, one meaning; no aliases + InjectionRecord ledger entry)
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_serialized_event_emits_one_key_per_meaning(container) -> None:
    """Serialized shape: one field, one meaning; no aliases and no always-empty dead fields.

    Putting the same string under description / narrative / narrative_desc, plus two always-empty
    affected_agent_ids / location_id, makes every downstream consumer guess which to read.
    This locks the current shape so aliases don't grow back.
    """
    world_id = "world-1"
    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="某事件",
        broadcast={"content": "...", "severity": "low", "location_scope": None},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            check_interval=1)
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="X")}

    await _run_check(system,
        current_step=1, world_time=_world_time(1), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )

    serialized = [serialize_injection(ev) for ev in system.list_injections()]
    assert len(serialized) == 1
    s = serialized[0]
    assert set(s) == {
        "id", "step", "narrative_desc", "is_positive", "dispatched_to",
        "affected_names", "location_label", "authored_by", "directive_text", "metadata",
    }
    # Neither seq nor receipt is here: they are step-level fields stamped by Runtime when it
    # assembles the snapshot. At commit time this step's emission order isn't settled and the three
    # phases haven't run.
    assert "seq" not in s and "receipt" not in s
    # directive_text is present (it records the injection's origin and exists at commit), but the
    # editor doesn't grow from a single sentence: it reads the narrative brief, so this is always
    # empty here. Only the director's entries have content.
    assert s["directive_text"] == ""
    assert s["narrative_desc"] == "某事件"
    assert s["step"] == 1
    assert s["dispatched_to"] == ["broadcast"]
    # Written by the narrative editor, not the director; observers use this to tell "the world
    # did it" from "you caused it".
    assert s["authored_by"] == "system"


def test_world_event_dataclass_minimal_shape() -> None:
    """InjectionRecord is a ledger entry, not a behavior carrier."""
    event = InjectionRecord(
        id="evt-1", triggered_step=5,
        narrative_desc="X", is_positive=False,
        dispatched_to=["broadcast", "message"],
    )
    assert event.id == "evt-1"
    assert event.triggered_step == 5
    assert event.dispatched_to == ["broadcast", "message"]
    assert event.authored_by is Author.SYSTEM   # default author is the narrative editor


# ─────────────────────────────────────────────────────────────────────────────
# No agent mutation
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_event_does_not_mutate_agent_state(container) -> None:
    """Even when the LLM describes events like "X is wounded", NarrativeEditor doesn't call
    personality.update_emotion and the like; it only publishes broadcast/message.
    """
    world_id = "world-1"
    bc = BroadcastChannel()
    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="李世民受伤",
        broadcast={"content": "李世民负伤", "severity": "high", "location_scope": None},
        message={"content": "你感到剧痛袭来", "recipients": [1], "urgency": "high"},
    )])
    system = _narrative_editor(container, router=router, world_id=world_id,
                            broadcast_channel=bc, check_interval=1)
    agent = _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")
    agents = {"a1": agent}

    original_emotion = agent.personality.state.emotion
    original_active = agent.is_active
    original_action_status = agent.personality.state.action_status
    original_long_term = list(agent.personality.state.long_term_goals)
    original_short_term = list(agent.personality.state.short_term_goals)

    await _run_check(system, 
        current_step=1, world_time=_world_time(1), world_id=world_id,
        all_agents=agents, clock=GlobalClock(WorldTimeConfig()),
    )

    # agent state was not mutated directly
    assert agent.personality.state.emotion == original_emotion
    assert agent.is_active == original_active
    assert agent.personality.state.action_status == original_action_status
    assert agent.personality.state.long_term_goals == original_long_term
    assert agent.personality.state.short_term_goals == original_short_term
    # but the event did dispatch
    assert len(bc.peek_pending()) == 1
    pending = await _messages(system).peek_pending()
    assert len(pending) == 1


# ─────────────────────────────────────────────────────────────────────────────
# BroadcastChannel: location-scoped filtering (independent of NarrativeEditor)
# ─────────────────────────────────────────────────────────────────────────────


def test_broadcast_channel_global_broadcast_visible_everywhere() -> None:
    channel = BroadcastChannel()
    channel.publish(Broadcast(content="rain begins", source="system",
                              broadcast_type=BroadcastType.WORLD_EVENT, deliver_step=1))
    due = channel.collect(step=1)
    assert len(BroadcastChannel.for_location(due, "tavern")) == 1
    assert len(BroadcastChannel.for_location(due, "market")) == 1


def test_broadcast_channel_scoped_broadcast_visible_only_at_target_location() -> None:
    channel = BroadcastChannel()
    channel.publish(Broadcast(
        content="fire in the tavern", source="system",
        broadcast_type=BroadcastType.WORLD_EVENT, deliver_step=1, location_scope="tavern",
    ))
    due = channel.collect(step=1)
    assert len(BroadcastChannel.for_location(due, "tavern")) == 1
    assert len(BroadcastChannel.for_location(due, "market")) == 0


def test_broadcast_channel_mixed_broadcasts_filtered_correctly() -> None:
    channel = BroadcastChannel()
    channel.publish(Broadcast(content="global news", source="system",
                              broadcast_type=BroadcastType.WORLD_EVENT, deliver_step=1))
    channel.publish(Broadcast(content="local event", source="system",
                              broadcast_type=BroadcastType.WORLD_EVENT, deliver_step=1,
                              location_scope="tavern"))
    due = channel.collect(step=1)
    assert len(BroadcastChannel.for_location(due, "tavern")) == 2
    assert len(BroadcastChannel.for_location(due, "market")) == 1


def test_broadcast_channel_collect_dequeues_due_and_defers_future() -> None:
    """collect takes and dequeues only broadcasts with deliver_step <= step; later ones wait (death
    notices arrive next step)."""
    channel = BroadcastChannel()
    channel.publish(Broadcast(content="event now", source="system",
                              broadcast_type=BroadcastType.WORLD_EVENT, deliver_step=5))
    channel.publish(Broadcast(content="death next step", source="system",
                              broadcast_type=BroadcastType.WORLD_EVENT, deliver_step=6))
    now = channel.collect(step=5)
    assert [b.content for b in now] == ["event now"]          # due ones taken
    assert [b.content for b in channel.peek_pending()] == ["death next step"]  # not yet due, kept
    later = channel.collect(step=6)
    assert [b.content for b in later] == ["death next step"]  # taken on the next step
    assert channel.peek_pending() == []                        # dequeued once consumed


# ─────────────────────────────────────────────────────────────────────────────
# Private effects: entity spawn / alter / destroy, only for unheld things on the ground
# ─────────────────────────────────────────────────────────────────────────────


def _ground_world(container, *, world_id: str = "world-1"):
    """Agent "李世民" stands in "太极殿", with a notice on the floor and a secret letter in his hand;
    in "西市" a knife lies on the ground with nobody there."""
    from core.interfaces.entity import EntityPresence, WorldEntity, WorldEntityType
    from core.interfaces.place import Place

    env = EnvironmentSystem()
    env.space.register_place(Place(place_id="palace", name="太极殿"))
    env.space.register_place(Place(place_id="market", name="西市"))
    env.place_agent(agent_id="a1", location_id="palace")
    env.register_entity(WorldEntity(
        entity_id="notice", name="告示", entity_type=WorldEntityType.LANDMARK,
        description="黄纸黑字", content="明日辰时开城门。",
        presence=EntityPresence.AT_LOCATION, presence_ref="palace",
    ))
    env.register_entity(WorldEntity(
        entity_id="letter", name="密信", entity_type=WorldEntityType.ITEM,
        presence=EntityPresence.HELD, presence_ref="a1",
    ))
    env.register_entity(WorldEntity(
        entity_id="knife", name="短刀", entity_type=WorldEntityType.ITEM,
        presence=EntityPresence.AT_LOCATION, presence_ref="market",
    ))
    agents = {"a1": _build_agent(container, world_id=world_id, agent_id="a1", name="李世民")}
    agents["a1"].personality.update_location(location="palace")
    return env, agents, LiveWorldDirectory.from_agents(agents, env)


def _ground_index(env: EnvironmentSystem, entity_id: str) -> int:
    """Menu index of a thing on the ground: the menu follows the order of entities, not names
    (every place in ``_ground_world`` makes the menu)."""
    grounded = [e.entity_id for e in env.all_live_entities() if e.location_id is not None]
    return grounded.index(entity_id) + 1


@pytest.mark.asyncio
async def test_entity_menu_lists_unheld_things_here_and_elsewhere(container) -> None:
    env, agents, directory = _ground_world(container)
    router = _EventRouter([_gate(), _plan_json(broadcast={"content": "x", "severity": "low"})])
    system = _narrative_editor(container, router=router, directory=directory, environment=env,
                           check_interval=1)

    await _run_check(system, current_step=1, world_time=_world_time(1), world_id="world-1",
                     all_agents=agents, space=env.space,
                     entities=env.all_live_entities())

    user = router.calls[-1][1][-1].content
    # The menu ends where the briefing begins; the briefing's inventory names held things too.
    menu = user.split("地上的东西")[1].split("【故事前提】")[0]
    assert "告示" in menu and "上面写着：明日辰时开城门。" in menu
    assert "密信" not in menu      # in someone's hand
    assert "现于西市" in menu.split("短刀")[1].split("\n")[0]      # nobody there, but the editor can reach it


@pytest.mark.asyncio
async def test_the_gate_reads_the_plans_map_and_aims(container) -> None:
    """Whether anything elsewhere could be pulled in bears on whether to act now: the gate reads the
    plan's places and unheld entities, as plain rows since it selects nothing. Both calls read one
    text of aims, so the gate can't wave through a stall the plan is told to break."""
    from engine.narrative_editor import _INJECTION_AIMS

    env, agents, directory = _ground_world(container)
    router = _EventRouter([_gate(), _plan_json(broadcast={"content": "x", "severity": "low"})])
    system = _narrative_editor(container, router=router, directory=directory, environment=env,
                           check_interval=1)

    await _run_check(system, current_step=1, world_time=_world_time(1), world_id="world-1",
                     all_agents=agents, space=env.space,
                     entities=env.all_live_entities())

    (_, gate), (_, plan) = router.calls
    gate_places, gate_entities = gate[-1].content.split("各地点:")[1].split("地上的东西:")
    gate_entities = gate_entities.split("【故事前提】")[0]
    plan_places = plan[-1].content.split("可选地点")[1].split("可选人物")[0]
    assert "- 太极殿（此刻1人）" in gate_places and "#" not in gate_places
    assert "#2 太极殿（此刻1人）" in plan_places      # same rows, numbered in map order
    assert "- 短刀（此刻状态：intact，现于西市）" in gate_entities and "密信" not in gate_entities
    assert "上面写着：明日辰时开城门。" in gate_entities
    assert "约定、答应、「到时候再说」本身不是推进" in _INJECTION_AIMS
    assert _INJECTION_AIMS in gate[0].content and _INJECTION_AIMS in plan[0].content
    assert "宁可不注入,也不要为了填空硬塞一件进来" in gate[0].content
    assert "东西或地点本身不是介入的理由" in gate[0].content
    assert (
        "只有【近况】有证据表明，近期注入事件之后，故事并没有实质性推进或者改变，才考虑引入配角"
        in gate[0].content
    )
    assert "仅有【已注入事件】的记录不足以作此判断" in gate[0].content


@pytest.mark.asyncio
async def test_the_plan_is_warned_off_a_needless_new_thing(container) -> None:
    """A thing already lying around can be used instead of making a look-alike."""
    env, agents, directory = _ground_world(container)
    router = _EventRouter([_gate(), _plan_json(broadcast={"content": "x", "severity": "low"})])
    system = _narrative_editor(container, router=router, directory=directory, environment=env,
                           check_interval=1)

    await _run_check(system, current_step=1, world_time=_world_time(1), world_id="world-1",
                     all_agents=agents, space=env.space,
                     entities=env.all_live_entities())

    avoid = router.calls[-1][1][0].content.split("【避免】")[1].split("【输出】")[0]
    assert "却另造一件相似的新东西" in avoid


@pytest.mark.asyncio
async def test_place_menu_shows_who_is_where(container) -> None:
    from core.interfaces.place import Place

    env, agents, directory = _ground_world(container)
    env.space.register_place(Place(place_id="gate", name="玄武门"))     # nobody, nothing: still drawn
    router = _EventRouter([_gate(), _plan_json(broadcast={"content": "x", "severity": "low"})])
    system = _narrative_editor(container, router=router, directory=directory, environment=env,
                           check_interval=1)

    await _run_check(system, current_step=1, world_time=_world_time(1), world_id="world-1",
                     all_agents=agents, space=env.space,
                     entities=env.all_live_entities())

    user = router.calls[-1][1][-1].content
    places = user.split("可选地点")[1].split("可选人物")[0]
    assert "太极殿（此刻1人）" in places
    assert "西市（此刻无人）" in places
    assert "玄武门（此刻无人）" in places
    assert "#1 李世民（在太极殿）" in user.split("可选人物")[1]


@pytest.mark.asyncio
async def test_place_menu_names_each_places_sub_places(container) -> None:
    """The editor's place menu renders as characters see a place, sub-places included, so a
    plan aimed at a sub-place can pick the place it belongs to."""
    from core.interfaces.place import SubPlace

    env, agents, directory = _ground_world(container)
    env.space.register_sub_places((SubPlace(location_id="palace", name="临湖殿"),))
    router = _EventRouter([_gate(), _plan_json(broadcast={"content": "x", "severity": "low"})])
    system = _narrative_editor(container, router=router, directory=directory, environment=env,
                           check_interval=1)

    await _run_check(system, current_step=1, world_time=_world_time(1), world_id="world-1",
                     all_agents=agents, space=env.space,
                     entities=env.all_live_entities())

    places = router.calls[-1][1][-1].content.split("可选地点")[1].split("可选人物")[0]
    palace_line = next(line for line in places.splitlines() if "太极殿" in line)
    assert "临湖殿都在此地" in palace_line


@pytest.mark.asyncio
async def test_place_menu_counts_bodies_where_the_environment_puts_them(container) -> None:
    """Headcount and the cast line follow where the body is (``agent_locations``, read from
    ``EnvironmentSystem``), not the agent's own record: a traveler still recorded at the palace
    doesn't make it an occupied place, since a broadcast there wouldn't reach him."""
    from engine.environment import IN_TRANSIT

    env, agents, directory = _ground_world(container)
    env.move_body(body_id="a1", location_id=IN_TRANSIT)     # his own record still says palace
    router = _EventRouter([_gate(), _plan_json(broadcast={"content": "x", "severity": "low"})])
    system = _narrative_editor(container, router=router, directory=directory, environment=env,
                           check_interval=1)

    await _run_check(system, current_step=1, world_time=_world_time(1), world_id="world-1",
                     all_agents=agents, space=env.space,
                     entities=env.all_live_entities(),
                     agent_locations={"a1": env.get_body_location("a1")})

    user = router.calls[-1][1][-1].content
    places = user.split("可选地点")[1].split("可选人物")[0]
    assert "太极殿（此刻无人）" in places
    assert "#1 李世民（在途中）" in user.split("可选人物")[1]


def test_menu_places_keeps_occupied_caps_stocked_and_draws_bare() -> None:
    import random
    from collections import Counter

    from engine.narrative_editor import _MAX_BARE_PLACES, _MAX_STOCKED_PLACES, _menu_places
    from core.interfaces.place import Place

    stocked_count = _MAX_STOCKED_PLACES + 2
    places = [Place(place_id=f"p{i}", name=f"地{i}") for i in range(1 + stocked_count + 10)]
    headcount = Counter({"p0": 2})
    # p0 is occupied with nothing on the ground; p1..p7 have i entities; the rest are bare.
    entity_counts = Counter({f"p{i}": i for i in range(1, 1 + stocked_count)})
    bare = {p.place_id for p in places[1 + stocked_count:]}

    chosen = [p.place_id for p in _menu_places(places, headcount, entity_counts, random.Random(0))]

    assert chosen[0] == "p0"                                    # occupied, kept regardless
    assert "p1" not in chosen and "p2" not in chosen           # fewest entities, cut first
    assert len([c for c in chosen if c in bare]) == _MAX_BARE_PLACES
    assert len(chosen) == 1 + _MAX_STOCKED_PLACES + _MAX_BARE_PLACES
    assert chosen == sorted(chosen, key=lambda pid: int(pid[1:]))   # input order kept


def test_menu_places_rotates_bare_places_across_steps() -> None:
    """No bare place is shut out for good: over enough steps every one gets drawn."""
    import random
    from collections import Counter

    from engine.narrative_editor import _menu_places
    from core.interfaces.place import Place

    places = [Place(place_id=f"p{i}", name=f"地{i}") for i in range(12)]
    seen: set[str] = set()
    for step in range(60):
        seen.update(p.place_id for p in _menu_places(
            places, Counter({"p0": 1}), Counter(), random.Random(step)))

    assert seen == {p.place_id for p in places}


@pytest.mark.asyncio
async def test_entity_menu_hides_what_a_takeable_thing_on_the_ground_says(container) -> None:
    """A portable letter on the ground: those present can't read it, and the editor shouldn't see
    its content either (same rule as readable_by)."""
    from core.interfaces.entity import EntityPresence, WorldEntity, WorldEntityType

    env, agents, directory = _ground_world(container)
    env.register_entity(WorldEntity(
        entity_id="dropped", name="遗信", entity_type=WorldEntityType.ITEM,
        content="今夜三更动手。", presence=EntityPresence.AT_LOCATION, presence_ref="palace",
    ))
    router = _EventRouter([_gate(), _plan_json(broadcast={"content": "x", "severity": "low"})])
    system = _narrative_editor(container, router=router, directory=directory, environment=env,
                           check_interval=1)

    await _run_check(system, current_step=1, world_time=_world_time(1), world_id="world-1",
                     all_agents=agents, space=env.space,
                     entities=env.all_live_entities())

    menu = router.calls[-1][1][-1].content.split("地上的东西")[1]
    assert "遗信" in menu
    assert "今夜三更动手" not in menu
    assert "明日辰时开城门" in menu      # the notice is fixed in place; those present can read it


@pytest.mark.asyncio
async def test_spawn_alter_destroy_land_in_the_world(container) -> None:
    env, agents, directory = _ground_world(container)
    router = _EventRouter([_gate(), _plan_json(
        narrative_desc="宫门换了告示",
        spawn={"location": [p.place_id for p in env.space.all_places()].index("palace") + 1,
               "entity_type": "item", "name": "血书", "description": "一方白绢",
               "content": "速救东宫", "observation": "殿门口落下一方白绢。"},
        alter={"entity": _ground_index(env, "notice"), "state": "撕破", "observation": "告示被撕去半边。"},
    )])
    system = _narrative_editor(container, router=router, directory=directory, environment=env,
                           check_interval=1)

    fired = await _run_check(system, current_step=1, world_time=_world_time(1), world_id="world-1",
                             all_agents=agents, space=env.space,
                     entities=env.all_live_entities())

    assert fired is not None and fired["dispatched_to"] == ["mutation"]
    assert env.get_entity("notice").state == "撕破"
    [made] = [e for e in env.get_items_at("palace") if e.name == "血书"]
    assert (made.content, made.is_takeable) == ("速救东宫", True)

    router2 = _EventRouter([_gate(), _plan_json(
        destroy={"entity": _ground_index(env, "notice"), "observation": "告示被一把火烧了。"},
    )])
    system2 = _narrative_editor(container, router=router2, directory=directory, environment=env,
                            check_interval=1)
    await _run_check(system2, current_step=2, world_time=_world_time(2), world_id="world-1",
                     all_agents=agents, space=env.space,
                     entities=env.all_live_entities())
    assert env.get_entity("notice").is_destroyed
    assert not made.is_destroyed


@pytest.mark.asyncio
@pytest.mark.parametrize("things", [
    {"destroy": {"entity": 9, "observation": "…"}},                            # out of range
    {"destroy": {"entity": 1}},                                                # missing observation
    {"alter": {"entity": 1, "observation": "告示动了。"}},                       # nothing changed
    {"spawn": {"location": 1, "entity_type": "item", "observation": "…"}},     # no name
], ids=["out-of-range", "no-observation", "no-change", "no-name"])
async def test_malformed_entity_slots_are_dropped(container, things) -> None:
    env, agents, directory = _ground_world(container)
    router = _EventRouter([_gate(), _plan_json(**things)])
    system = _narrative_editor(container, router=router, directory=directory, environment=env,
                           check_interval=1)

    fired = await _run_check(system, current_step=1, world_time=_world_time(1), world_id="world-1",
                             all_agents=agents, space=env.space,
                     entities=env.all_live_entities())

    assert fired is None                           # the only channel came up empty -> not recorded, no quota used
    assert system.list_injections() == []
    assert env.get_entity("notice").state == "intact" and not env.get_entity("notice").is_destroyed


@pytest.mark.asyncio
@pytest.mark.parametrize(("fields", "replacement", "confined"), [
    ({"condition": "指尖仍发麻", "confined": False}, "指尖仍发麻", False),
    ({"condition": "双腿仍发麻"}, "双腿仍发麻", True),
    ({"confined": False}, "浑身麻痹", False),
    ({"condition": None}, None, False),
])
async def test_editor_can_replace_or_clear_an_existing_condition(
    container, fields: dict, replacement: str | None, confined: bool,
) -> None:
    env, agents, directory = _ground_world(container)
    person = agents["a1"]
    person.personality.set_condition(BodyCondition(
        "浑身麻痹", source_agent_id="a2", since_step=1, until_step=4, confined=True,
    ))
    vitality = person.personality.state.vitality
    router = _EventRouter([_gate(), _plan_json(alter_agent={
        "person": 1, "vitality": 0, "location": "market", "observation": "肢体可以活动了。",
        **fields,
    })])
    system = _narrative_editor(container, router=router, directory=directory, environment=env)
    plan = await system._generate_plan(
        1, _world_time(), "world-1", agents, _locations_of(agents), env.space, (), {}, guide=None,
    )
    assert plan is not None
    assert "浑身麻痹" in router.calls[-1][1][-1].content
    committed = await system._commit_plan(plan, 2, agents)
    assert committed is not None and committed.record.dispatched_to == ["mutation"]
    assert committed.target_ids == ("a1",)
    assert any(o.text == "肢体可以活动了。" for o in committed.observations)
    assert person.personality.state.vitality == vitality
    assert env.get_body_location("a1") == "palace"
    condition = person.personality.state.condition
    if replacement:
        assert condition == BodyCondition(
            replacement, source_agent_id="a2", since_step=1, until_step=4, confined=confined,
        )
        assert not person.expire_condition(3)
        assert person.expire_condition(4)
        assert person.personality.state.condition is None
    else:
        assert condition is None


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["condition", "location"])
async def test_editor_discards_stale_condition_correction_before_announcing_it(container, change: str) -> None:
    env, agents, directory = _ground_world(container)
    person = agents["a1"]
    person.personality.set_condition(BodyCondition("双手被反绑", confined=True))
    router = _EventRouter([_gate(), _plan_json(
        alter_agent={"person": 1, "condition": None, "observation": "绳结松了。"},
        broadcast={"content": "绳结松了。", "severity": "low"},
        destroy={"entity": _ground_index(env, "notice"), "observation": "告示碎了。"},
    )])
    bc = BroadcastChannel()
    system = _narrative_editor(container, router=router, directory=directory, environment=env, broadcast_channel=bc)
    plan = await system._generate_plan(
        1, _world_time(), "world-1", agents, _locations_of(agents), env.space, env.all_live_entities(), {}, guide=None,
    )
    assert plan is not None and plan.destroy is not None
    if change == "condition":
        person.personality.set_condition(BodyCondition("脚踝扭伤", since_step=2))
    else:
        env.move_body(body_id="a1", location_id="market")
        person.personality.update_location(location="market")
    expected = person.personality.state.condition
    assert await system._commit_plan(plan, 2, agents) is None
    assert person.personality.state.condition == expected
    assert not bc.peek_pending()
    assert not env.get_entity("notice").is_destroyed
    assert not system.list_injections()


@pytest.mark.asyncio
@pytest.mark.parametrize(("slot", "reason"), [
    ({"person": 1, "vitality": 0, "observation": "绳结松了。"}, "missing_state_fields"),
    ({"person": 1, "condition": {}, "observation": "绳结松了。"}, "invalid_condition"),
    ({"person": 1, "condition": "  ", "confined": False, "observation": "绳结松了。"}, "invalid_condition"),
    ({"person": 1, "condition": None, "confined": True, "observation": "绳结松了。"}, "clear_while_confined"),
    ({"person": 9, "condition": None, "observation": "绳结松了。"}, "invalid_person_index"),
    ({"person": 1.9, "condition": None, "observation": "绳结松了。"}, "invalid_person_index"),
    ({"person": 1.0, "condition": None, "observation": "绳结松了。"}, "invalid_person_index"),
])
async def test_editor_drops_invalid_condition_corrections(
    container, slot: dict, reason: str, caplog: pytest.LogCaptureFixture,
) -> None:
    env, agents, directory = _ground_world(container)
    original = BodyCondition("双手被反绑", confined=True)
    agents["a1"].personality.set_condition(original)
    router = _EventRouter([_gate(), _plan_json(
        alter_agent=slot, broadcast={"content": "绳结松了。", "severity": "low"},
    )])
    broadcast_channel = BroadcastChannel()
    system = _narrative_editor(
        container, router=router, directory=directory, environment=env, check_interval=1,
        broadcast_channel=broadcast_channel,
    )
    assert await _run_check(
        system, current_step=1, world_time=_world_time(), world_id="world-1", all_agents=agents, space=env.space,
    ) is None
    assert agents["a1"].personality.state.condition == original
    assert not broadcast_channel.peek_pending()
    assert [
        record.__dict__["reason"]
        for record in caplog.records
        if record.levelname == "WARNING" and record.message == "alter_agent_rejected"
    ] == [reason]


@pytest.mark.asyncio
async def test_a_thing_picked_up_before_commit_is_spared_but_the_broadcast_still_goes(container) -> None:
    from core.interfaces.action import EntityStateChange
    from core.interfaces.entity import EntityPresence, WorldEntity, WorldEntityType

    env, agents, directory = _ground_world(container)
    env.register_entity(WorldEntity(
        entity_id="seal", name="兵符", entity_type=WorldEntityType.ITEM,
        presence=EntityPresence.AT_LOCATION, presence_ref="palace",
    ))
    bc = BroadcastChannel()
    router = _EventRouter([_gate(), _plan_json(
        destroy={"entity": _ground_index(env, "seal"), "observation": "兵符碎了。"},
        broadcast={"content": "殿中一声脆响", "severity": "medium", "location_scope": 1},
    )])
    system = _narrative_editor(container, router=router, directory=directory, environment=env,
                           broadcast_channel=bc, check_interval=1)

    plan = await system._generate_plan(
        1, _world_time(1), "world-1", agents, _locations_of(agents),
        env.space, env.all_live_entities(), {}, guide=None)
    env.change_entity_state(EntityStateChange(entity_id="seal", owner_id="a1"))
    fired = await system._commit_plan(plan, 1, agents)

    assert fired is not None and fired.record.dispatched_to == ["broadcast"]
    assert not env.get_entity("seal").is_destroyed
    assert len(bc.peek_pending()) == 1


# ─────────────────────────────────────────────────────────────────────────────
# Neglected places: the rule path that skips the gate and draws characters there
# ─────────────────────────────────────────────────────────────────────────────


def _watch(system: NarrativeEditor, agents: dict, steps: range, *, at: dict[int, str] | None = None) -> None:
    """One presence count per step; ``at`` moves the one agent somewhere else on the given steps."""
    for step in steps:
        locations = _locations_of(agents)
        if at and step in at:
            locations = {aid: at[step] for aid in locations}
        system._note_presence(step, agents, locations)


def test_a_place_with_something_there_is_cold_once_a_whole_window_is_watched(container) -> None:
    from engine.narrative_editor import _HEAT_WINDOW_STEPS

    env, agents, directory = _ground_world(container)
    system = _narrative_editor(container, directory=directory, environment=env)
    entities = env.all_live_entities()
    _watch(system, agents, range(1, _HEAT_WINDOW_STEPS))
    assert system._cold_places(_HEAT_WINDOW_STEPS - 1, env.space, entities) is None
    _watch(system, agents, range(_HEAT_WINDOW_STEPS, _HEAT_WINDOW_STEPS + 1))
    guide = system._cold_places(_HEAT_WINDOW_STEPS, env.space, entities)
    assert guide is not None and guide.place_ids == ("market",)   # the palace is where he stands


def test_a_place_visited_a_little_is_still_cold_but_not_one_visited_more(container) -> None:
    from engine.narrative_editor import _HEAT_WINDOW_STEPS, _MAX_COLD_HEAT

    env, agents, directory = _ground_world(container)
    entities = env.all_live_entities()
    for visits, cold in ((_MAX_COLD_HEAT, True), (_MAX_COLD_HEAT + 1, False)):
        system = _narrative_editor(container, directory=directory, environment=env)
        _watch(system, agents, range(1, _HEAT_WINDOW_STEPS + 1),
               at={step: "market" for step in range(1, visits + 1)})
        guide = system._cold_places(_HEAT_WINDOW_STEPS, env.space, entities)
        assert (guide is not None and "market" in guide.place_ids) is cold


def test_a_cold_place_someone_stands_in_right_now_is_not_guided_to(container) -> None:
    """He arrived last step, so the market is still cold; but he already sees what lies there."""
    from engine.narrative_editor import _HEAT_WINDOW_STEPS

    env, agents, directory = _ground_world(container)
    system = _narrative_editor(container, directory=directory, environment=env)
    _watch(system, agents, range(1, _HEAT_WINDOW_STEPS + 1), at={_HEAT_WINDOW_STEPS: "market"})
    assert system._cold_places(_HEAT_WINDOW_STEPS, env.space, env.all_live_entities()) is None


def test_a_place_with_nothing_on_the_ground_is_never_cold_enough_to_guide_to(container) -> None:
    from engine.narrative_editor import _HEAT_WINDOW_STEPS

    env, agents, directory = _ground_world(container)
    system = _narrative_editor(container, directory=directory, environment=env)
    _watch(system, agents, range(1, _HEAT_WINDOW_STEPS + 1))
    no_knife = [e for e in env.all_live_entities() if e.entity_id != "knife"]
    assert system._cold_places(_HEAT_WINDOW_STEPS, env.space, no_knife) is None


def test_cold_places_of_equal_worth_go_coldest_first(container) -> None:
    from core.interfaces.entity import EntityPresence, WorldEntity, WorldEntityType
    from core.interfaces.place import Place
    from engine.narrative_editor import _HEAT_WINDOW_STEPS

    env, agents, directory = _ground_world(container)
    env.space.register_place(Place(place_id="inn", name="客栈"))
    env.register_entity(WorldEntity(
        entity_id="lamp", name="油灯", entity_type=WorldEntityType.LANDMARK,
        presence=EntityPresence.AT_LOCATION, presence_ref="inn",
    ))
    system = _narrative_editor(container, directory=directory, environment=env)
    _watch(system, agents, range(1, _HEAT_WINDOW_STEPS + 1), at={1: "inn"})
    guide = system._cold_places(_HEAT_WINDOW_STEPS, env.space, env.all_live_entities())
    assert guide is not None and guide.place_ids == ("market", "inn")   # a fixed thing counts too


@pytest.mark.asyncio
async def test_a_guide_skips_the_gate_and_tells_the_plan_where_and_what(container) -> None:
    from engine.narrative_editor import _Guide

    env, agents, directory = _ground_world(container)
    router = _EventRouter([_plan_json(message={"recipients": [1], "content": "西市地上有把短刀，去看看。"})])
    system = _narrative_editor(container, router=router, directory=directory, environment=env)
    guide = _Guide(place_ids=("market",))

    plan = await system._generate_plan(
        1, _world_time(1), "world-1", agents, _locations_of(agents), env.space, env.all_live_entities(), {},
        guide=guide,
    )

    assert plan is not None and plan.guided_place_ids == ("market",)
    assert len(router.calls) == 1                      # the plan only: no gate call
    user = router.calls[0][1][1].content
    block = user[user.index("这一拍要引导人物前往的地方"):]
    assert "西市" in block and "短刀" in block
    assert "告示" not in block                          # the palace's notice belongs elsewhere
    fired = await system._commit_plan(plan, 1, agents)
    assert fired is not None and system._guided_at == {"market": 1}


@pytest.mark.asyncio
async def test_the_gate_path_names_no_place_to_draw_to(container) -> None:
    env, agents, directory = _ground_world(container)
    router = _EventRouter([_gate(), _plan_json(
        broadcast={"content": "殿外起风", "severity": "low", "location_scope": None})])
    system = _narrative_editor(container, router=router, directory=directory, environment=env)

    plan = await system._generate_plan(
        1, _world_time(1), "world-1", agents, _locations_of(agents), env.space, env.all_live_entities(), {},
        guide=None,
    )

    assert plan is not None and plan.guided_place_ids == ()
    assert "这一拍要引导人物前往的地方" not in router.calls[1][1][1].content


@pytest.mark.asyncio
async def test_a_guide_nobody_perceives_is_dropped(container) -> None:
    """A broadcast sited at the neglected place reaches no one: there's nobody there."""
    from engine.narrative_editor import _Guide

    env, agents, directory = _ground_world(container)
    router = _EventRouter([_plan_json(
        broadcast={"content": "西市地上有把短刀", "severity": "low", "location_scope": 1})])  # #1 西市
    system = _narrative_editor(container, router=router, directory=directory, environment=env)

    plan = await system._generate_plan(
        1, _world_time(1), "world-1", agents, _locations_of(agents), env.space, env.all_live_entities(), {},
        guide=_Guide(place_ids=("market",)),
    )

    assert plan is None


@pytest.mark.asyncio
async def test_a_guided_place_is_left_alone_for_a_while_through_poll(container) -> None:
    """End to end through the runtime entry: the first check with a whole window watched guides
    without a gate; once committed, the place is out of the pick until the repeat window passes."""
    from engine.narrative_editor import _GUIDE_REPEAT_STEPS, _HEAT_WINDOW_STEPS

    env, agents, directory = _ground_world(container)
    first_check = _HEAT_WINDOW_STEPS
    router = _EventRouter([_plan_json(message={"recipients": [1], "content": "西市地上有一把短刀。"})])
    system = _narrative_editor(container, router=router, directory=directory, environment=env,
                               check_interval=first_check, max_injections_per_window=10)

    async def poll(step: int):
        return await system.poll_injection(
            current_step=step, world_time=_world_time(step), world_id="world-1", all_agents=agents,
            agent_locations=_locations_of(agents), space=env.space, entities=env.all_live_entities(), npc_locations={},
        )

    for step in range(1, first_check + 1):
        assert await poll(step) is None
    await system._inflight
    fired = await poll(first_check + 1)
    assert fired is not None and len(router.calls) == 1
    entities = env.all_live_entities()
    last = first_check + 1 + _GUIDE_REPEAT_STEPS
    _watch(system, agents, range(first_check + 2, last + 1))
    assert system._cold_places(last - 1, env.space, entities) is None
    again = system._cold_places(last, env.space, entities)
    assert again is not None and again.place_ids == ("market",)


def test_a_guide_names_several_cold_places_most_worth_going_first(container) -> None:
    from core.interfaces.entity import EntityPresence, WorldEntity, WorldEntityType
    from core.interfaces.place import Place
    from engine.narrative_editor import _HEAT_WINDOW_STEPS, _MAX_GUIDED_PLACES

    env, agents, directory = _ground_world(container)
    extra = [f"p{i}" for i in range(_MAX_GUIDED_PLACES)]
    for place_id in extra:
        env.space.register_place(Place(place_id=place_id, name=place_id))
        for n in range(2):   # two things each: worth more than the market's one knife
            env.register_entity(WorldEntity(
                entity_id=f"{place_id}-{n}", name="木箱", entity_type=WorldEntityType.ITEM,
                presence=EntityPresence.AT_LOCATION, presence_ref=place_id,
            ))
    system = _narrative_editor(container, directory=directory, environment=env)
    _watch(system, agents, range(1, _HEAT_WINDOW_STEPS + 1))

    guide = system._cold_places(_HEAT_WINDOW_STEPS, env.space, env.all_live_entities())

    assert guide is not None and len(guide.place_ids) == _MAX_GUIDED_PLACES
    assert "market" not in guide.place_ids and set(guide.place_ids) == set(extra)


@pytest.mark.asyncio
async def test_a_guide_only_tells_so_world_changes_in_its_plan_are_ignored(container) -> None:
    """A guide reports what is there; a thing it would put down, change or destroy isn't part of
    that beat."""
    from engine.narrative_editor import _Guide

    env, agents, directory = _ground_world(container)
    agents["a1"].personality.set_condition(BodyCondition("双手被反绑", confined=True))
    router = _EventRouter([_plan_json(
        alter_agent={"person": 1, "condition": None, "observation": "绳结松了。"},
        message={"recipients": [1], "content": "西市地上有一把短刀。"},
        spawn={"location": 1, "entity_type": "item", "name": "血书", "description": "一封血书",
               "content": "", "observation": "地上多了一封血书"},
        destroy={"entity": _ground_index(env, "knife"), "observation": "短刀碎了"},
    )])
    system = _narrative_editor(container, router=router, directory=directory, environment=env)

    plan = await system._generate_plan(
        1, _world_time(1), "world-1", agents, _locations_of(agents), env.space, env.all_live_entities(), {},
        guide=_Guide(place_ids=("market",)),
    )

    assert plan is not None and plan.message is not None
    assert plan.mutations == []


@pytest.mark.asyncio
async def test_only_the_places_a_guide_actually_names_are_recorded_as_guided(container) -> None:
    """A place left out of what was said stays in the pick; a guide that names none is dropped."""
    from core.interfaces.entity import EntityPresence, WorldEntity, WorldEntityType
    from core.interfaces.place import Place
    from engine.narrative_editor import _Guide

    env, agents, directory = _ground_world(container)
    env.space.register_place(Place(place_id="inn", name="客栈"))
    env.register_entity(WorldEntity(
        entity_id="lamp", name="油灯", entity_type=WorldEntityType.LANDMARK,
        presence=EntityPresence.AT_LOCATION, presence_ref="inn",
    ))
    directory = LiveWorldDirectory.from_agents(agents, env)
    guide = _Guide(place_ids=("market", "inn"))

    async def plan_for(content: str):
        router = _EventRouter([_plan_json(message={"recipients": [1], "content": content})])
        system = _narrative_editor(container, router=router, directory=directory, environment=env)
        return await system._generate_plan(
            1, _world_time(1), "world-1", agents, _locations_of(agents), env.space,
            env.all_live_entities(), {}, guide=guide,
        )

    partly = await plan_for("西市地上有一把短刀。")
    assert partly is not None and partly.guided_place_ids == ("market",)
    assert await plan_for("城外有一把短刀。") is None


# ─────────────────────────────────────────────────────────────────────────────
# What the world has, and matters bound to come to nothing
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_briefing_names_every_person_place_and_thing_once(container) -> None:
    """Whether a matter someone keeps pursuing has anything to find turns on the whole world, so
    background characters, the dead, NPCs, places nobody stands in and things in someone's hand
    all count. 【角色】 holds every person; 【此外还有的】 holds only the places and things the
    menu leaves out, so nothing is listed twice."""
    from tests.unit.world_setups import make_npc

    env, agents, _ = _ground_world(container)
    gatekeeper = make_npc("王二", gender="男")
    env.spawn_npc(gatekeeper, location_id="market")
    dead = _build_agent(container, world_id="world-1", agent_id="a2", name="李元吉")
    dead.set_active(False)
    agents = {**agents, "a2": dead}
    directory = LiveWorldDirectory.from_agents(agents, env)
    system = _narrative_editor(container, directory=directory, environment=env, agents=agents)
    market = next(loc for loc in env.space.all_places() if loc.place_id == "market")
    knife = next(e for e in env.all_live_entities() if e.name == "短刀")
    menu = _Menu(places=[market], entities=[knife], place_rows=["西市"], entity_rows=["短刀"])

    brief = await system._build_narrative_summary(  # noqa: SLF001
        "world-1", 5, agents, {"a1": "palace"}, env.space, env.all_live_entities(),
        env.body_locations([gatekeeper.npc_id]), menu,
    )

    characters = brief.split("【角色】\n")[1].split("\n\n")[0]
    assert "配角:李世民（在太极殿）、李元吉（已死亡）" in characters
    assert "其他人:王二（男，在西市）" in characters
    beyond = brief.split("【此外还有的】\n")[1].split("\n\n")[0].splitlines()
    assert beyond == ["地方:太极殿", "东西:密信（在李世民手上）、告示（在太极殿）"]


@pytest.mark.asyncio
async def test_the_briefing_drops_the_beyond_block_when_the_menu_lists_everything(container) -> None:
    env, agents, directory = _ground_world(container)
    system = _narrative_editor(container, directory=directory, environment=env, agents=agents)
    menu = _Menu(places=list(env.space.all_places()), entities=list(env.all_live_entities()),
                 place_rows=[], entity_rows=[])

    brief = await system._build_narrative_summary(  # noqa: SLF001
        "world-1", 5, agents, {"a1": "palace"}, env.space, env.all_live_entities(), {}, menu,
    )
    assert "【此外还有的】" not in brief


@pytest.mark.asyncio
async def test_correcting_a_belief_at_odds_with_the_world_is_an_aim_with_its_bounds(container) -> None:
    """The aim is a principle with one example; the plan bounds it: judged only against the
    briefing, what exists elsewhere is located rather than denied, characters' own claims and
    secrets stand, and the character learns it in the world's own terms. Gate and plan both read
    the inventory's legend."""
    from engine.narrative_editor import _INJECTION_AIMS, _INVENTORY_LEGEND

    env, agents, directory = _ground_world(container)
    router = _EventRouter([_gate(), _plan_json(broadcast={"content": "x", "severity": "low"})])
    system = _narrative_editor(container, router=router, directory=directory, environment=env,
                               check_interval=1)
    await _run_check(system, current_step=1, world_time=_world_time(1), world_id="world-1",
                     all_agents=agents, space=env.space, entities=env.all_live_entities())

    (_, gate), (_, plan) = router.calls
    assert "校正与实情不符的认定" in _INJECTION_AIMS
    # A stale belief about one's own past deed is a mismatch too, not only a search for what
    # doesn't exist.
    assert "认定的事实出现前后矛盾" in _INJECTION_AIMS
    assert _INVENTORY_LEGEND in gate[0].content and _INVENTORY_LEGEND in plan[0].content
    section = plan[0].content.split("【校正与实情不符的认定】")[1].split("【引导前往】")[0]
    assert "名单中没有、近况里也推不出来的,才算世界里没有" in section
    assert "不要否认它" in section
    assert "不由你来揭穿" in section
    assert "人物自己说手上有、心里知道的东西,不由你来否认" in section
    assert "不出现「这个世界」「故事」「设定」这类跳出世界的说法" in section
