"""NarrativeEditor narrative event injection dry-run

kind=gate → _decide_injection (pacing gate: should an event be injected now; reason-first JSON)
kind=plan → _generate_injection_plan (event generation: world changes, broadcasts and messages)
Each is one NARRATIVE_EDITOR LLM call, captured by the traced router. The briefing
(_build_narrative_summary) is driven by seeded InMemory snapshots that follow the narrative;
the narrative theme comes from the restored world's setup. Zero
production intrusion: a standalone NarrativeEditor + InMemory snapshot; baseline ./data is never written."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from config.models import Config
from core.container import Container
from core.context import clear_log_context, set_log_context
from core.logging import get_logger
from core.interfaces.snapshot import EngineState, WorldSnapshot, WorldState
from providers.snapshot.in_memory import InMemorySnapshotProvider
from engine.broadcast import BroadcastChannel
from engine.clock import GlobalClock
from engine.narrative_editor import NarrativeEditorSettings, NarrativeEditor
from engine.execution_processor import ExecutionProcessor
from engine.executors.registry import ActionExecutorRegistry
from engine.injection import Author, InjectionDispatcher, InjectionRecord
from engine.message_system import MessageSystem
from engine.world_mutation import WorldMutationChannel

from tuning.phase_harness.common import restore_traced
from tuning.phase_harness.scenario import resolve_ref
from tuning.trace import InMemoryTraceSink, PhaseTrace

logger = get_logger(__name__)


def _editor_relations_block(
    scenario: dict, id_by_name: dict, valid_ids, name_by_id: dict
) -> dict[str, Any]:
    """scenario.relations → the latest snapshot frame's relations (dict form, matching the production snapshot schema)."""
    out: dict[str, Any] = {}
    for r in scenario.get("relations", []) or []:
        fid = resolve_ref(str(r.get("from", "")), id_by_name, valid_ids)
        tid = resolve_ref(str(r.get("to", "")), id_by_name, valid_ids)
        out[f"{fid}->{tid}"] = {
            "from_id": fid,
            "to_id": tid,
            "to_name": name_by_id.get(tid, tid),
            "labels": [str(x) for x in (r.get("labels") or [])],
            "history_summary": str(r.get("history_summary", "")),
            "trust_objective": float(r.get("trust", 0.5)),
            "affection_objective": float(r.get("affection", 0.0)),
        }
    return out


def _editor_seed_snapshots(
    world_id: str, current_step: int, scenario: dict, world,
    id_by_name: dict, valid_ids, name_by_id: dict,
) -> list[WorldSnapshot]:
    """scenario.recent (per step) → a list of WorldSnapshots placed some steps before current_step.

    The latest frame carries relations (for 【当前关系】); each frame holds action events (main
    character actions → recent outcomes), broadcast events (world broadcasts) and the engine's
    step_annotations (background/environment traces).
    """
    recent = scenario.get("recent", []) or []
    base = current_step - len(recent)
    snaps: list[WorldSnapshot] = []
    for i, entry in enumerate(recent):
        step = base + i
        events: list[dict[str, Any]] = []
        doers: dict[str, dict[str, Any]] = {}
        for a in entry.get("actions", []) or []:
            aid = resolve_ref(str(a.get("doer", "")), id_by_name, valid_ids)
            agent = world.agents.get(aid)
            doers[aid] = {
                "agent_name": name_by_id.get(aid, aid),
                "is_main_character": bool(agent.is_main_character) if agent else False,
            }
            events.append({
                "kind": "action",
                "initiator_id": aid,
                "participant_ids": [aid],
                "location_id": str(a.get("location", "")),
                "parts": [{"agent_id": aid, "outcome": str(a.get("outcome", ""))}],
            })
        events += [{
            "kind": "broadcast",
            "content": str(b.get("content", "")),
            "source": "system",
            "broadcast_type": "world_event",
            "location_scope": b.get("location"),
            "severity": str(b.get("severity", "medium")),
        } for b in entry.get("broadcasts", []) or []]
        annotations: dict[str, list[dict[str, Any]]] = {}
        for ann in entry.get("annotations", []) or []:
            scope = str(ann.get("location", ""))
            doer = ann.get("doer")
            annotations.setdefault(scope, []).append({
                "content": str(ann.get("content", "")),
                "doer_id": resolve_ref(str(doer), id_by_name, valid_ids) if doer else None,
            })
        agent_relations = (
            _editor_relations_block(scenario, id_by_name, valid_ids, name_by_id)
            if i == len(recent) - 1 else {}
        )
        snaps.append(WorldSnapshot(
            world_id=world_id, step=step, timestamp=datetime.now(),
            world_time=str(entry.get("time", "")),
            state=WorldState(agents=doers, relations=agent_relations),
            events=events,
            engine=EngineState(environment={"step_annotations": annotations}),
        ))
    return snaps


def _editor_prior_injections(
    scenario: dict, directory, id_by_name: dict, valid_ids,
) -> list[InjectionRecord]:
    """scenario.prior_injections → already-landed InjectionRecords (narrative references already resolved to names / place names)."""
    out: list[InjectionRecord] = []
    for ev in scenario.get("prior_injections", []) or []:
        affected_ids = [resolve_ref(str(n), id_by_name, valid_ids) for n in ev.get("affected", []) or []]
        loc = ev.get("location")
        out.append(InjectionRecord(
            id=f"prior-{ev.get('step', 0)}",
            triggered_step=int(ev.get("step", 0)),
            narrative_desc=str(ev.get("narrative_desc", "")),
            is_positive=ev.get("is_positive"),
            dispatched_to=list(ev.get("dispatched_to") or ["broadcast"]),
            affected_names=[directory.agent_name(aid) for aid in affected_ids],
            location_label=directory.location_name(str(loc)) if loc else None,
            authored_by=Author.SYSTEM,
        ))
    return out


def _injection_plan_view(plan, directory) -> dict[str, Any] | None:
    """Render an _InjectionPlan as readable outputs (recipients/location turned into names for the web view)."""
    if plan is None:
        return None
    view: dict[str, Any] = {
        "narrative_desc": plan.narrative_desc,
        "is_positive": plan.is_positive,
        "broadcast": None,
        "message": None,
    }
    if plan.broadcast is not None:
        view["broadcast"] = {
            "content": plan.broadcast.content,
            "severity": plan.broadcast.severity,
            "location_id": plan.broadcast.location_scope,
            "location_name": directory.location_name(plan.broadcast.location_scope) if plan.broadcast.location_scope else None,
        }
    if plan.message is not None:
        view["message"] = {
            "content": plan.message.content,
            "urgency": plan.message.urgency.value,
            "recipient_ids": list(plan.message.recipients),
            "recipient_names": [directory.agent_name(r) for r in plan.message.recipients],
        }
    view["spawn"] = None if plan.spawn is None else {
        "location_name": directory.location_name(plan.spawn.location_id),
        "entity_type": plan.spawn.entity_type,
        "name": plan.spawn.name,
        "description": plan.spawn.description,
        "content": plan.spawn.content,
        "observation": plan.spawn.observation,
    }
    view["alter"] = None if plan.alter is None else {
        "entity_name": directory.entity_name(plan.alter.entity_id),
        "state": plan.alter.new_state,
        "description": plan.alter.new_description,
        "content": plan.alter.new_content,
        "observation": plan.alter.observation,
    }
    change = plan.alter_agent
    if change is not None:
        view["alter_agent"] = {
            "person_name": directory.agent_name(change.body_id),
            "condition": change.description or None,
            "confined": change.confined,
            "observation": change.observation,
        }
    view["destroy"] = None if plan.destroy is None else {
        "entity_name": directory.entity_name(plan.destroy.entity_id),
        "observation": plan.destroy.observation,
    }
    return view


async def run_narrative_editor(
    container: Container,
    config: Config,
    world_id: str,
    *,
    scenario: dict | None = None,
    sink: InMemoryTraceSink | None = None,
    trace_dir: str = "./data/tuning_traces",
) -> int:
    """Isolated dry-run of the NarrativeEditor narrative-injection stage for a restored world.

    See the module docstring; the briefing is seeded from scenario.recent / relations / prior_injections.
    """
    trace_sink = sink if sink is not None else InMemoryTraceSink()
    traced_container, world, _, _ = await restore_traced(container, config, world_id, trace_sink)
    name_by_id = world.directory.all_agent_names()
    id_by_name = {v: k for k, v in name_by_id.items()}
    valid_ids = list(world.agents.keys())
    scenario = scenario or {}
    kind = scenario.get("kind", "plan")
    current_step = int(scenario.get("step", 60))

    # Main characters keep their real is_main_character; only position is overridden per scenario (to match its presence layout).
    for nm, loc in (scenario.get("locations", {}) or {}).items():
        aid = resolve_ref(str(nm), id_by_name, valid_ids)
        if aid in world.agents:
            world.agents[aid].personality.update_location(location=str(loc))

    snapshots = _editor_seed_snapshots(
        world_id, current_step, scenario, world, id_by_name, valid_ids, name_by_id)
    snapshot_provider = InMemorySnapshotProvider()
    for snap in snapshots:
        await snapshot_provider.save(world_id, snap.step, snap)

    # The dry-run only generates and never commits; the dispatcher is assembled in production shape just to satisfy the constructor contract.
    message_system = MessageSystem(traced_container.message_provider, world_id=world_id)
    narrative_editor = NarrativeEditor(
        llm_router=traced_container.llm_router,
        snapshot_provider=snapshot_provider,
        dispatcher=InjectionDispatcher(
            broadcast_channel=BroadcastChannel(),
            message_system=message_system,
            mutation_channel=WorldMutationChannel(
                environment=world.environment,
                processor=ExecutionProcessor(
                    executor_registry=ActionExecutorRegistry(),
                    environment=world.environment,
                    message_system=message_system,
                    directory=world.directory,
                ),
                seconds_per_step=world.clock_config.seconds_per_step,
            ),
            environment=world.environment,
            directory=world.directory,
        ),
        directory=world.directory,
        settings=NarrativeEditorSettings(
            narrative_theme=world.setup.lore.narrative_theme,
        ),
    )
    for prior in _editor_prior_injections(scenario, world.directory, id_by_name, valid_ids):
        narrative_editor._ledger.record(prior)  # noqa: SLF001 — dry-run seed

    world_time = GlobalClock(world.clock_config, start_step=current_step).current
    set_log_context(world_id=world_id, agent_id=None, step=str(current_step))
    agent_locations = world.environment.body_locations(world.agents)
    menu = narrative_editor._menu(  # noqa: SLF001
        current_step, world.agents, agent_locations,
        world.environment.space, world.environment.all_live_entities())
    brief = await narrative_editor._build_narrative_summary(  # noqa: SLF001
        world_id, current_step, world.agents, agent_locations,
        world.environment.space, world.environment.all_live_entities(),
        world.environment.body_locations(npc.npc_id for npc in world.environment.all_npcs()), menu)

    error = None
    decision = None
    plan_view = None
    try:
        if kind == "gate":
            remaining = world.remaining_agent_slots(config.engine.max_introduced_characters)
            gate = await narrative_editor._decide_injection(  # noqa: SLF001
                world_time, brief, menu, remaining if menu.places else 0,
            )
            decision = gate.decision.value
        else:
            plan = await narrative_editor._generate_injection_plan(  # noqa: SLF001
                current_step=current_step, world_time=world_time,
                narrative_summary=brief, all_agents=world.agents,
                agent_locations=agent_locations,
                menu=menu)
            plan_view = _injection_plan_view(plan, world.directory)
    except Exception as exc:  # noqa: BLE001 — capture, never abort the suite
        error = str(exc)
    clear_log_context()

    # The plan's candidate lists (for deterministic checks that recipients/location indices resolve, and for the web view).
    candidate_agents = [name_by_id.get(aid, aid) for aid in world.agents.keys()]
    candidate_location_names = [loc.name for loc in menu.places]

    outputs = {
        "kind": kind,
        "brief": brief,
        "decision": decision,
        "plan": plan_view,
        "candidate_agents": candidate_agents,
        "candidate_locations": candidate_location_names,
        "prior_injection_descs": [e.narrative_desc for e in narrative_editor.list_injections()],
        "error": error,
    }
    inputs = {
        "kind": kind, "step": current_step,
        "world_time": world_time.time_label,
        "narrative_theme": world.setup.lore.narrative_theme,
        "locations": scenario.get("locations", {}),
        "relations": scenario.get("relations", []),
        "recent": scenario.get("recent", []),
        "prior_injections": scenario.get("prior_injections", []),
    }
    trace_sink.record_phase(PhaseTrace(
        world_id=world_id, phase="stage.narrative_editor", step=current_step, agent_id=None,
        inputs=inputs, outputs=outputs, timestamp=datetime.now().isoformat()))
    logger.info("tuning_event_dry_run_complete",
                extra={"world_id": world_id, "step": current_step, "kind": kind})
    return current_step
