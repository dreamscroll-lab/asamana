"""Reconstruct a browsable audit view from a world's confirmed setup, committed snapshots and traces.

Auditing is post-hoc and offline: it reads the setup frozen into step 0 plus the ``LLMCallTrace``
records already persisted in ``data/traces/<world_id>/`` (prompt + response + stage + agent_id +
step) and never reruns the simulation. This module regroups the flat JSONL calls into the shapes the three-part audit needs:

- ``init``          — the opening world as confirmed: lore, characters, relations, history, things, NPCs (part one).
- ``per_agent``     — each agent's per-stage trajectory across all steps (part two: across / along).
- ``per_step``      — each agent's stage outputs within a step (part three: one step across agents).
- ``world_sequence``— the world skeleton across steps (time + injected events); each agent's cell goes through ``cells_at``.

The audit's basic unit is the step: everything that happened to one body in one step.
Occasionally two things land in one step (an interrupt tears down an in-flight execution and
settles it on the spot, then a new round of cognition runs; or a momentary act lands beside the
body-occupying act). Multi-valued slots are then stored as lists in arrival order; see
``summarize``.

Beats that land without an LLM call (``BeatTrace``: a decision or interrupt answer settled without
one, mind amendments, injections landing) are read alongside the calls and fold into the same
slots, so a step reads the same whoever settled it. The calls that only read an intent into such a
decision (scene ``actor_intent``) are left out: the decision beat is what the step decided.

Parsing always goes through ``extract_json_object`` (never raises; prose responses like
memory_summarization are kept as-is) and tolerates gaps: a missing field in the audit view is one
less piece of evidence and shouldn't crash the whole audit. Ids are allowed here (this is purely
code-layer offline analysis, and reading ``LLMCallTrace`` legitimately involves ids; see the
exception in CLAUDE.md's narrative/code layer boundary).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent.definition import AgentDefinition
from core.interfaces.llm import LLMScene, extract_json_object
from core.interfaces.trace import BeatKind, LLMCallTrace, stage_sort_key
from core.interfaces.world_config import WorldConfig
from interaction.models import WorldTimeView
from providers.trace.file import BufferedJsonlTraceSink
from world.setup import WorldSetup

# Every input/state field the audit reads is attached by the cognition path to that stage's LLM call
# through annotate_call into LLMCallTrace.extra (contract: core.context.annotate_call → LLMRouter →
# LLMCallTrace.extra). The audit reads structured values from extra only and never regexes the
# prompt: that would let prompt wording changes and the prefix-cache system/user split affect the
# audit. Producers of each extra key (renaming a key means changing both sides):
#   every call in the five cognition beats: given_facts (every fact put in front of this call,
#                     each with a channel prefix)
#                     ← agent/decision.py _build_decision_prompt (produced from the same source as the user prompt)
#                     ← agent/need.py motivation goal generation / goal progress verdict
#                     ← engine/executors/* adjudication points (via engine/executors/base.py declared_facts)
#                     ← agent/agent.py perception emotion / feedback self-assessment
#                     sass's "did the output add facts from nowhere" reads only this, without
#                     splitting the prompt or knowing any slot names or candidate lists. If a new
#                     input isn't declared, the audit will flag sourced statements as fabricated.
#   decision call:    dropped_indices (indices filled in but outside the list; silently dropped at runtime, invisible unless reported)
#                                                                      ← agent/decision.py _Slots
#   every cognition beat: location (where he was on this beat; time belongs to the step, not here)
#   perception call:  prior_mood / relations / perceived
#                                                                      ← agent/agent.py _assess_perception_emotion
#   interrupt call:   interrupt_doing / interrupt_trigger              ← agent/agent.py evaluate_interrupt
#   motivation call:  dominant_need / prior_goals                      ← agent/need.py motivation goal generation
#   decision call:    action_menu / person_candidates / destination_candidates /
#                     item_candidates / npc_candidates                 ← agent/decision.py _attempt_selection
#                     verdict (what arbitration did with this intent) / spans_steps (multi-step start, from the execution)
#                     joined_execution (the act his body was drawn into: execution_id / initiator / purpose / spans_steps)
#                                                                      ← engine/runtime.py commit point
#   action call:      action_owner / conscripted_input / talk_role / acted_upon ← engine/executors/*
#                     action_description / action_initiator / action_participants (which action
#                     landed this step, who started it, who was there)  ← engine/executors/base.py
#                                                                        execution_annotations, attached at adjudication
#   feedback call:    goal_texts / residue (goal progress) / feedback_action_* (appraisal)
#                                                                      ← agent/need.py; agent/agent.py _llm_emotion
#   relation evolution call: relation_targets (index → who the other party is) ← agent/relation_evolution.py
#   long-term goal review call: long_term_goals_new (the version the engine finally adopted; empty = direction unchanged) ← agent/agent.py revise_long_term_goals
#   every action-related call (action / feedback / memory): execution_id ← engine/execution_processor.py adjudication + landing,
#                                                                        engine/interrupt_coordinator.py interrupt settlement
#   a talk's first-person memory calls: dialogue (the transcript as [{speaker, line}], speakers by
#                     name)                                              ← engine/executors/social.py
#   every call in the step-start settlement phase: settles_prior_action (this segment settles the action
#                           already in hand, not this step's new round) ← engine/runtime.py, three places at step start
# ``execution_id`` is the engine's own key for joining action records; the audit groups a cell's results,
# reactions, goal progress and memories by it, and never parses it.
# "What happened to this intent" is stated outright by the verdict arbitration stamps, not reverse-
# engineered from whether there's an id, whether there's an action call, or what talk_role is.
# Candidate/target maps (action_menu / *_candidates / goal_texts) are keyed by stringified indices:
# JSON persistence turns int keys into str, so the parser always looks up str(idx).


def _menu_lookup(mapping: Any, idx: Any) -> str | None:
    """Look up a value by index in a {str(index): value} map; idx may be int/str; missing/invalid/out-of-range → None."""
    if idx is None or not isinstance(mapping, dict):
        return None
    return mapping.get(str(idx))


# Each target slot in the decision output → the candidate list it binds to. Listed per slot, not
# merged: the list is part of the field name (single source of truth: agent/decision.py's output
# schema and parse branches). Merging would render "pin someone down" as the entity with the same
# index in another list, wrong in both entity and kind. A missing channel means the action has no
# object in the audit and the judge can't tell whether it worked.
#   (slot name, list key, render prefix)
_TARGET_SLOTS: tuple[tuple[str, str, str], ...] = (
    ("person_indices",           "person_candidates",      ""),
    ("destination_index",        "destination_candidates", "→"),
    ("physical_person_index",    "person_candidates",      ""),
    ("physical_npc_index",       "npc_candidates",         ""),
    ("physical_entity_index",    "item_candidates",        "[物]"),
    ("physical_recipient_index", "person_candidates",      "交予:"),
    ("move_carry_indices",       "person_candidates",      "带走:"),
    ("errand_npc_index",         "npc_candidates",         "遣:"),
    ("errand_destination_index", "destination_candidates", "→"),
    ("errand_item_index",        "item_candidates",        "[物]"),
    ("errand_recipient_index",   "person_candidates",      "说与:"),
)


def _errand_task_indices(task: dict) -> tuple[tuple[str, str, str], ...]:
    """Only indices applicable to this task count as its targets."""
    kind = task.get("type")
    person = ("person_index", "person_candidates", "person")
    if kind == "deliver":
        return (("item_index", "item_candidates", "item"), person)
    if kind in ("look", "relay"):
        return (person,)
    return ()


def _named_errand_tasks(extra: dict[str, Any], raw: Any) -> list[dict[str, Any]]:
    tasks = []
    for task in raw if isinstance(raw, list) else []:
        if isinstance(task, dict):
            named = {key: task.get(key) for key in ("type", "fetch_item_name", "message", "announce")}
            for slot, menu, field_name in _errand_task_indices(task):
                if name := _menu_lookup(extra.get(menu), task.get(slot)):
                    named[field_name] = name
            tasks.append(named)
    return tasks


def _errand_messages(tasks: Any) -> str | None:
    if not isinstance(tasks, list):
        return None
    return "；".join(
        str(task["message"]) for task in tasks
        if isinstance(task, dict) and task.get("type") == "relay" and task.get("message")
    ) or None


def _resolve_targets(extra: dict[str, Any], out: dict) -> str | None:
    """Translate the decision output's index targets into names / locations / things / errand-runners using the candidate maps in extra.

    Index → name comes from the extra attached at the decision stage, not the prompt; index bases match
    what decision.py prints (people/locations/things/NPCs 1-based, action_menu 0-based). Lists are
    split per slot; see ``_TARGET_SLOTS``.
    """
    named: dict[str, list[str]] = {}
    for slot, menu_key, _prefix in _TARGET_SLOTS:
        raw = out.get(slot)
        idxs = raw if isinstance(raw, list) else ([] if raw is None else [raw])
        named[slot] = [nm for idx in idxs if (nm := _menu_lookup(extra.get(menu_key), idx))]
    action_type = _menu_lookup(extra.get("action_menu"), out.get("selected_index"))
    tasks = out.get("errand_tasks") if action_type in (None, "ERRAND") else None
    return _render_targets(named, _named_errand_tasks(extra, tasks))


def _render_targets(named: dict[str, Any], tasks: list[dict] | None = None) -> str | None:
    """Render {slot: [names]} with each slot's prefix; a decision beat's targets come already named."""
    parts: list[str] = []
    for slot, _menu_key, prefix in _TARGET_SLOTS:
        if tasks and slot in ("errand_item_index", "errand_recipient_index"):
            continue
        for nm in named.get(slot) or []:
            if f"{prefix}{nm}" not in parts:
                parts.append(f"{prefix}{nm}")
    for task in tasks or []:
        if not isinstance(task, dict):
            continue
        kind, person = task.get("type"), task.get("person")
        if kind == "look":
            parts.append(f"查看:{person}" if person else "察看现场")
        elif kind == "deliver":
            parts.append(f"送:{task.get('item') or '某物'}→{person or '目的地'}")
        elif kind == "fetch":
            parts.append(f"取回:{task.get('fetch_item_name') or '某物'}")
        elif kind == "relay":
            audience = person or ("当众" if task.get("announce") else "某人")
            parts.append(f"传话:{audience}")
    return "、".join(parts) or None


# ---------------------------------------------------------------------------
# View models
# ---------------------------------------------------------------------------

@dataclass
class StageCall:
    """One LLM call for a (agent, step) at a given cognition stage."""

    stage: str
    scene: str
    prompt: list[dict[str, str]]
    output: Any  # parsed dict, or raw prose string when the response is not JSON
    parse_ok: bool | None
    ok: bool
    # Did the engine actually use this output? False = a well-formed response the consumer
    # threw away, so the beat produced nothing — invisible to ok/parse_ok, and the judge
    # must not read the discarded output as if it had shaped the world. None = no verdict.
    adopted: bool | None = None
    reject_reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)  # code-layer diagnostics (annotate_call)


@dataclass
class StageBeat:
    """One beat of a (agent, step) that landed without an LLM call (``BeatTrace``)."""

    stage: str
    kind: str
    payload: dict[str, Any]
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentStepView:
    """Everything that happened to one body in one step; the step is the audit's basic unit.

    Occasionally two things land in one step (an interrupt tears down an in-flight execution and
    settles it on the spot, then a new round of cognition runs; or the agent is pulled into someone
    else's action in the step it settles; or a momentary act, such as a letter, lands beside his
    body-occupying act). ``summarize`` stores such multi-valued slots as lists in
    arrival order. Don't merge them (merging pairs A's result with B's inputs), and don't split them
    into numbered "beats" (that needs machinery whose only job is reassembling them).
    """

    step: int
    world_time: str
    calls: list[StageCall] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    beats: list[StageBeat] = field(default_factory=list)


@dataclass
class AgentTrajectory:
    agent_id: str
    name: str
    steps: list[AgentStepView] = field(default_factory=list)


@dataclass
class WorldAuditView:
    world_id: str
    init: dict[str, Any]
    per_agent: dict[str, AgentTrajectory]
    per_step: dict[int, dict[str, list[StageCall]]]
    world_sequence: list[dict[str, Any]]
    agent_names: dict[str, str]
    personas: dict[str, dict[str, Any]] = field(default_factory=dict)

    def cells_at(self, step: int) -> list[tuple[str, str, AgentStepView]]:
        """Members with recorded evidence this step → (agent_id, name, its cell).

        All three per-step scopes take their cells from here (mass per character, mams per step ×
        character, the world sequence) rather than each digging through ``per_agent``. With two ways to
        get the same cells, one drifts (keying on names silently collides characters with the same name,
        and dropping agent_id loses the link back to the persona).
        """
        out: list[tuple[str, str, AgentStepView]] = []
        for aid in self.per_step.get(step, {}):
            traj = self.per_agent.get(aid)
            if traj is None:
                continue
            sv = next((x for x in traj.steps if x.step == step), None)
            if sv is not None:
                out.append((aid, traj.name, sv))
        return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse(call: LLMCallTrace) -> Any:
    """Parsed dict for JSON responses; raw string for prose (parse_ok is None)."""
    obj = extract_json_object(call.response_content)
    return obj if obj is not None else call.response_content


# Calls that read an intent into a decision the step then takes from a decision beat: reading them
# as decisions would count previews nobody confirmed. Their fidelity is tuning's concern, not review's.
_INTENT_SCENE = LLMScene.ACTOR_INTENT.value

# Output of the step-end maintenance phase: runs after every execution has settled, at most once per step, and belongs to no action.
_STEP_LEVEL_STAGES = {"relation_evolution", "long_term_goals", "reflection"}

# When an action is discarded, the agent's motivation output and decision for this step are void and
# shouldn't be injected. Injecting an intent that never executed would only make the judge compare
# it with someone else's action result below and flag "decision inconsistent with action".
_DISCARDED_VERDICTS = {"conscripted", "stood_down"}


def summarize(
    calls: list[StageCall], agent_name: str = "", beats: list[StageBeat] | None = None,
) -> dict[str, Any]:
    """One block per step: everything that happened to this body this step.

    The unit is the step, not the "beat". But inside a step there is a real order: the engine first
    settles the action in hand (an interrupt tears it down on the spot, feedback lands), then runs a
    new round of cognition. Mixing the two in one set of slots would pair the new decision with the
    interrupted action's result and have two emotions share one "before".

    Which segment a call belongs to is stated by the engine (``extra.settles_prior_action``, stamped
    by engine/runtime at three places at step start). The audit doesn't guess from arrival order or
    stage name: memory writes go through an async queue, so the settled action's memory prose arrives
    late, after the new round's calls, while this step's perception memory arrives before the
    interrupt. Any order-based rule breaks in both places, and would silently misalign everything the
    moment the engine reorders its phases.

    ``agent_name`` lets the action stage drop the other party's first-person memory (a two-party TALK
    traces both sides' facts under the initiator's agent_id).
    """
    beats = beats or []

    def _carried(x: StageCall | StageBeat) -> bool:
        return bool(x.extra.get("settles_prior_action"))

    carried = [c for c in calls if _carried(c)]
    fresh = [c for c in calls if not _carried(c)]
    carried_beats = [b for b in beats if _carried(b)]
    fresh_beats = [b for b in beats if not _carried(b)]
    # nothing carried over, or the whole step is settlement — neither needs splitting
    if not (carried or carried_beats) or not (fresh or fresh_beats):
        return _fold(calls, agent_name, beats)
    summary = _fold(fresh, agent_name, fresh_beats)
    summary["carried"] = _fold(carried, agent_name, carried_beats)
    return summary


def _fold_decision(s: dict[str, Any], extra: dict[str, Any], decision: dict[str, Any]) -> None:
    """File a decision under the arbitration verdict, a call's or a beat's alike.

    Arbitration verdict (extra.verdict, stamped by engine/runtime at the commit point): what the world
    did with this intent. Discarded ones (conscripted / yielded) aren't injected at all, nor are this
    step's motivation and goals (the engine already marked them not adopted; the adopted check
    filters them). An intent that never executed would only be compared with someone else's action
    result below and flagged as fabrication / a broken chain.
    """
    if joined := extra.get("joined_execution"):
        # The act his body was drawn into this step, whatever became of his own intent: a
        # momentary one still went, a body-occupying one was set aside.
        s["joined_execution"] = joined
    if extra.get("verdict") in _DISCARDED_VERDICTS:
        s.pop("short_term_goals", None)
        s.pop("motivation_thought", None)
        s["intent_dropped"] = extra["verdict"]
        return
    s["decision"] = {
        **decision,
        # Multi-step actions are marked only at the start: remaining steps come from the execution (not
        # the decision's self-reported estimated_steps, which is an estimate). Later steps render as usual
        # and readers can see it's the same action continuing.
        "spans_steps": extra.get("spans_steps"),
        "rejected": extra.get("verdict") == "rejected",
    }


def _fold_beat(s: dict[str, Any], b: StageBeat) -> None:
    """A beat goes into the slot its call would fill; mind amendments are kept as the input of the
    beat after them (``stage``: the beat they land before)."""
    p = b.payload
    if b.kind == BeatKind.DECISION.value:
        _fold_decision(s, b.extra, {
            "action_type": p.get("action_type"),
            "action_description": p.get("action_description"),
            "expected_outcome": p.get("expected_outcome"),
            "target": _render_targets(p.get("targets") or {}, p.get("errand_tasks")),
            "message_content": _errand_messages(p["errand_tasks"]) if "errand_tasks" in p else p.get("message_content"),
        })
    elif b.kind == BeatKind.INTERRUPT.value:
        s["interrupt"] = {k: p.get(k) for k in ("thought", "interrupt", "doing", "trigger", "self_initiated")}
    elif b.kind == BeatKind.MIND.value:
        _append(s, "mind", {"before": b.stage, **p})


def _fold(calls: list[StageCall], agent_name: str, beats: list[StageBeat] | None = None) -> dict[str, Any]:
    """Fold one segment's calls (within one phase) into a summary block. Two things can still land in
    one phase (pulled into someone else's action in the step it settles, or a momentary act beside
    the body-occupying act); multi-valued slots are then
    listed one by one, not merged: merging pairs A's result with B's inputs."""
    s: dict[str, Any] = {}
    for b in beats or []:
        _fold_beat(s, b)
        if not s.get("location") and b.extra.get("location"):
            s["location"] = b.extra["location"]
    discarded: list[str] = []
    for c in calls:
        if c.adopted is False:
            # Output that never entered the world stays out of the summary: nothing happened. A discarded decision is reported explicitly (see the end).
            if c.stage == "decision":
                discarded.append(c.reject_reason or "未注明")
            continue
        out = c.output if isinstance(c.output, dict) else {}
        # Where he is, regardless of beat: perception, motivation, decision and feedback each declare that
        # beat's location; take the first to arrive. Relying on perception alone misses a whole class of
        # cells: steps where perception wasn't scheduled (only settling an old action, only feedback). He's
        # still somewhere, but "他在：" can't be rendered, and whole locations vanish from the view.
        if not s.get("location") and c.extra.get("location"):
            s["location"] = c.extra["location"]
        if c.stage in _STEP_LEVEL_STAGES:
            s[c.stage] = out or c.output
            if c.stage == "long_term_goals" and isinstance(s[c.stage], dict):
                # Whether anything changed is stated by the engine (agent.revise_long_term_goals's post-call tag): goals
                # the LLM writes are discarded whole in two cases (empty array = direction unchanged, identical to the
                # old ones), which the LLM output alone can't distinguish.
                s[c.stage]["applied"] = c.extra.get("long_term_goals_new") or []
            if c.stage == "relation_evolution":
                # target_index → who the other party is (extra.relation_targets, attached by agent/relation_evolution).
                # Judging "is this relation reversal abrupt" requires knowing whom it's about; an index alone says nothing.
                for u in (out.get("updates") or []) if isinstance(out, dict) else []:
                    if isinstance(u, dict):
                        u["target"] = _menu_lookup(c.extra.get("relation_targets"), u.get("target_index"))
        elif c.stage == "perception":
            s["emotion"] = {"primary": out.get("emotion"), "intensity": out.get("intensity"),
                            "valence": out.get("valence")}
            s["perception_reason"] = out.get("reason")  # which perceived signal stirred it
            if out.get("need_activation"):
                s["need_activation"] = out["need_activation"]
            # Entering mood / relations / perceived information: structured inputs attached to extra by the perception call.
            for k in ("prior_mood", "relations", "perceived"):
                if c.extra.get(k) is not None:
                    s[k] = c.extra[k]
        elif c.stage == "interrupt":
            s["interrupt"] = {
                "thought": out.get("thought"), "interrupt": out.get("interrupt"),
                "doing": c.extra.get("interrupt_doing"),      # input: what he's doing
                "trigger": c.extra.get("interrupt_trigger"),  # input: the sudden signal
            }
        elif c.stage == "motivation":
            # New short-term goals = what the engine actually enqueued after dedup (extra.short_term_goals_new, attached by need.py).
            # Near-duplicates removed by enqueue_goals' literal dedup aren't included, so the audit won't mistake them for new goals (→ false "idling").
            new_goals = c.extra.get("short_term_goals_new")
            s["short_term_goals"] = new_goals if new_goals is not None else out.get("goals")
            s["motivation_thought"] = out.get("thought")
            for k in ("dominant_need", "prior_goals"):
                if c.extra.get(k) is not None:
                    s[k] = c.extra[k]
        elif c.stage == "decision":
            action_type = _menu_lookup(c.extra.get("action_menu"), out.get("selected_index"))
            _fold_decision(s, c.extra, {
                "action_type": action_type,
                "selected_index": out.get("selected_index"),
                "action_description": out.get("action_description"),
                "expected_outcome": out.get("expected_outcome"),
                "inner_monologue": out.get("inner_monologue"),
                "target": _resolve_targets(c.extra, out),  # index → name / location / thing (via the extra candidate maps)
                # The exact words actually sent (god's-eye). SEND_MESSAGE and ERRAND each have their own slot; to
                # the audit they're the same thing: which words went out this step.
                "message_content": (_errand_messages(out["errand_tasks"])
                                    if action_type == "ERRAND" and "errand_tasks" in out
                                    else out.get("message_content") or out.get("errand_message")),
            })
        elif c.stage == "action":
            _fold_action(s, c, out, agent_name)
        elif c.stage == "feedback":
            if c.scene == "need_goal_generation":
                goals = out.get("goals")
                texts = c.extra.get("goal_texts") or {}  # {str(index): goal text}, attached by the feedback call
                if isinstance(goals, list) and isinstance(texts, dict):
                    for g in goals:
                        if isinstance(g, dict) and str(g.get("index")) in texts:
                            g["text"] = texts[str(g["index"])]
                _append_of(s, "goal_progress", goals, c.extra.get("execution_id"))
                _append_of(s, "residue", c.extra.get("residue"), c.extra.get("execution_id"))
            else:
                _append(s, "appraisal", {"emotion": out.get("emotion"),
                                         "intensity": out.get("intensity"),
                                         "valence": out.get("valence"),
                                         "of": c.extra.get("feedback_action_desc"),
                                         # Points the reaction at its result; never rendered.
                                         "execution_id": c.extra.get("execution_id")})
                # When the action stage left no result for this feedback's action, fall back to the result feedback
                # carries: an act no executor call adjudicates (SEND_MESSAGE, ERRAND), or a two-party TALK whose
                # other party's fact is traced under the initiator's id (see the TODO). Matched per execution, not
                # "no result yet": a momentary act lands beside a body-occupying act in one step, and the latter's
                # result must not hide the momentary one's.
                eid = c.extra.get("execution_id")
                landed = (any(r.get("execution_id") == eid for r in s.get("results") or []) if eid
                          else bool(s.get("results")))
                if not landed and (actual := c.extra.get("feedback_action_actual")):
                    # No action call on this path, so no participant list; feedback's own description says which action it was.
                    _append(s, "results", {
                        "did": c.extra.get("feedback_action_desc"), "fact": actual,
                        **({"success": c.extra["feedback_action_success"]}
                           if c.extra.get("feedback_action_success") is not None else {}),
                        **({"execution_id": eid} if eid else {})})
        elif c.stage == "memory":
            if c.scene == "memory_importance":
                _append(s, "memory_importance", out.get("score"))
            else:  # memory_summarization → first-person memory prose
                _append_of(s, "memory", c.output if isinstance(c.output, str) else None,
                           c.extra.get("execution_id"))
    # Nothing adopted = nothing happened this step, and that has to be said: a bare "no decision" reads as missing data or mechanical repetition.
    if discarded and "decision" not in s:
        s["decision_discarded"] = discarded[0]
    return s


def _append(s: dict[str, Any], key: str, value: Any) -> None:
    """Append multi-valued slots in arrival order. A step can hold two (interrupt settlement + the newly
    started action); the later write must not overwrite the earlier. Overwriting would make an
    emotion / memory / goal progress vanish, and the judge, seeing only what remains, couldn't tell anything was missing."""
    if value in (None, [], ""):
        return
    s.setdefault(key, []).append(value)


def _append_of(s: dict[str, Any], key: str, value: Any, execution_id: Any) -> None:
    """``_append``, plus which execution the value belongs to in ``<key>_of``, aligned index for
    index. Never rendered; the renderer groups by it. Both lists grow in one place, so a value
    ``_append`` skips can't shift the ids of the ones after it."""
    if value in (None, [], ""):
        return
    _append(s, key, value)
    s.setdefault(f"{key}_of", []).append(execution_id)


def _fold_action(s: dict[str, Any], c: StageCall, out: dict, agent_name: str) -> None:
    """Action stage: the result from this agent's viewpoint + whether this step he was invited in or acted upon.

    A two-party TALK produces 3 action calls in one step (the dialogue + each side's first-person
    memory), all under the initiator's agent_id. 【我是谁】 is used to drop the other party's memory,
    keeping only this agent's view + the neutral dialogue.

    Each result carries its own action (did/initiator/participants, extra attached at adjudication):
    an action in a step doesn't necessarily match that step's decision (a multi-step action settles in
    the step it finishes; a conscripted agent has no decision of its own). Without carrying it, those
    steps would be left with an ownerless result. Carrying it with the result also keeps two things
    in one step from being mixed up.
    """
    if c.extra.get("talk_role") == "addressee":
        # Invited in: what he did this step wasn't his own decision. Who invited him to talk + the topic come from extra.
        _append(s, "joined", c.extra.get("conscripted_input"))
    parts = c.extra.get("action_participants") or []
    if len(parts) == 2 and agent_name in parts:
        # In a two-person action, the participant list says who the other party is, so the dialogue line
        # needn't fall back to "对方". With three or more there's no single "other"; leave it empty. Also
        # empty when the two share a name and the list can't single out the other.
        if peer := next((p for p in parts if p != agent_name), None):
            s.setdefault("peer", peer)
    owner = c.extra.get("action_owner")
    if owner is not None and agent_name and owner != agent_name:
        # The other party's first-person memory: not this agent's, but its 【我是谁】 is exactly the counterpart's name, so keep it as the other side of the dialogue.
        s.setdefault("peer", owner)
        return
    # Acted upon: this agent is the object of someone else's physical action (owner == self, so it isn't dropped above).
    if au := c.extra.get("acted_upon"):
        _append(s, "acted_upon", au)
    fields = {k: out.get(k) for k in
              ("outcome", "fact", "dialogue", "success", "achieved", "detected") if k in out}
    # A talk's transcript rides on each side's own memory call, speakers by name; a narrator's
    # dialogue already in this phase covers it.
    if fields and "dialogue" not in fields and c.extra.get("dialogue") and not any(
        isinstance(r, dict) and r.get("dialogue") for r in s.get("results") or []
    ):
        fields["dialogue"] = c.extra["dialogue"]
    if fields:
        whose = {k: v for k, v in (("did", c.extra.get("action_description")),
                                   ("initiator", c.extra.get("action_initiator")),
                                   ("participants", parts),
                                   # Joins the feedback fallback to this result; never rendered.
                                   ("execution_id", c.extra.get("execution_id")),
                                   # Who drew him into this act, or what was done to him, so it
                                   # reads with its own result.
                                   ("joined", c.extra.get("conscripted_input")
                                    if c.extra.get("talk_role") == "addressee" else None),
                                   ("acted_upon", c.extra.get("acted_upon"))) if v}
        _append(s, "results", {**whose, **fields})


def _build_init(setup: WorldSetup, world_config: WorldConfig) -> dict[str, Any]:
    """Assemble the initialization view from the world's confirmed setup.

    The setup frozen into step 0 is the world that ran. Don't read the build's raw LLM responses
    instead: the build normalizes, fills in and drops fields after them (hidden needs get their
    intensity and weight, ids resolve to places), and the confirm step may revise characters, so
    the judge would score a world that never existed.
    """
    places = {pid: place.name for pid, place in world_config.get_places().items()}
    names = {d.agent_id: d.soul.name for d in setup.characters}

    # Narrative-facing text: an unresolved id falls back to a descriptive referent, never the id.
    def _place(pid: str) -> str:
        return places.get(pid) or "某地"

    def _person(aid: str) -> str:
        return names.get(aid) or "某人"

    lore = setup.lore
    config_places = world_config.get_places()
    init = {
        "world_name": lore.world_name,
        # Every place on the map, with its own description and its sub-places. It must be the whole
        # map: the judge reads it as the closed set of places, so a place left out (one without
        # sub-places) makes every placement there look invented.
        "places": [
            {"name": place.name, "description": place.description,
             "sub_places": [s.name for s in setup.sub_places if s.location_id == pid]}
            for pid, place in config_places.items()
        ],
        # Opening things and errand-runners: like personas, they're the initial world fixed at build time
        # for the whole run. The audit needs to see them to judge whether the opening has anything to fight
        # over or anyone to send; a world with no affordances can only move forward through talk.
        "world_entity_seeds": [
            {"name": s.name, "entity_type": s.entity_type, "initial_state": s.initial_state,
             "location_name": _place(s.location), "description": s.description}
            for s in setup.entity_seeds
        ],
        "npcs": [
            {"name": s.name, "gender": s.gender, "age": s.age,
             "location_name": _place(s.location), "description": s.description}
            for s in setup.npc_seeds
        ],
        "core_tension": lore.core_tension,
        "narrative_theme": lore.narrative_theme,
        "key_figures": [
            {"name": d.soul.name, "role": d.soul.role, "age": d.soul.age, "gender": d.soul.gender,
             "importance": d.tier.value}
            for d in setup.characters
        ],
        "initial_relations": [
            {"from": _person(r.source_id), "to": _person(r.target_id),
             "labels": list(r.labels), "trust": r.trust, "affection": r.affection,
             "reverse_labels": list(r.reverse_labels), "reverse_trust": r.reverse_trust,
             "reverse_affection": r.reverse_affection}
            for r in setup.relations
        ],
        "historical_events": [
            {"event": e.event, "hours_before_start": e.hours_before_start,
             "related_figures": [_person(a) for a in e.figure_ids]}
            for e in setup.historical_events
        ],
        "world_time_config": dict(lore.world_time_config),
        # The world's clock as the runtime resolves it, so durations read the same as in the run.
        "seconds_per_step": lore.seconds_per_step,
        "personas": [
            {"agent_id": d.agent_id, "name": d.soul.name, "role": d.soul.role,
             "initial_location": _place(d.initial_location),
             "core_traits": list(d.soul.core_traits), "core_values": list(d.soul.core_values),
             "self_image": d.soul.self_image, "background": d.soul.background,
             "life_goal": d.soul.life_goal, "hard_constraints": list(d.soul.hard_constraints),
             "long_term_goals": list(d.long_term_goals),
             "initial_needs": d.initial_needs, "hidden_needs": d.hidden_needs}
            for d in setup.characters
        ],
    }
    return init


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def reconstruct_world(
    world_id: str,
    *,
    setup: WorldSetup,
    world_config: WorldConfig,
    trace_dir: str = "data/traces",
    members_by_step: dict[int, tuple[str, ...]],
    definitions: dict[str, AgentDefinition],
) -> WorldAuditView:
    """Read a world's traces and reshape them for the audit judges.

    ``setup`` / ``world_config`` are the world as confirmed (step 0's setup and the persisted map):
    the initialization view is built from them. Committed snapshots determine membership;
    traces supply only the evidence for those members.
    """
    init = _build_init(setup, world_config)
    if not members_by_step:
        return WorldAuditView(world_id=world_id, init=init, per_agent={}, per_step={}, world_sequence=[], agent_names={})

    sink = BufferedJsonlTraceSink(base_dir=trace_dir)
    world_times = {
        s.step: WorldTimeView.from_payload(s.world_time).label
        for s in sink.read_step_summaries(world_id)
    }
    per_step: dict[int, dict[str, list[StageCall]]] = {
        step: {aid: [] for aid in members} for step, members in members_by_step.items()
    }
    names = {aid: d.soul.name for aid, d in definitions.items()}
    per_agent = {aid: AgentTrajectory(agent_id=aid, name=name) for aid, name in names.items()}

    # Beats: an agent's go into its cell; a world-level one (an injection landing) into the step's skeleton.
    agent_beats: dict[tuple[str, int], list[StageBeat]] = {}
    injections: dict[int, list[dict[str, Any]]] = {}
    for b in sink.read_beats(world_id):
        if b.step not in per_step:
            continue
        if b.agent_id:
            if b.agent_id not in per_step[b.step]:
                continue
            agent_beats.setdefault((b.agent_id, b.step), []).append(
                StageBeat(stage=b.stage, kind=b.beat_kind, payload=b.payload, extra=b.extra or {}))
        elif b.beat_kind == BeatKind.INJECTION.value:
            injections.setdefault(b.step, []).append(b.payload)

    for c in sink.read_calls(world_id):
        if c.step not in per_step:
            continue
        if c.scene == _INTENT_SCENE or c.agent_id not in per_step[c.step]:
            continue
        sc = StageCall(
            stage=c.stage, scene=c.scene, prompt=c.prompt_messages,
            output=_parse(c), parse_ok=c.parse_ok, ok=c.ok,
            adopted=c.adopted, reject_reason=c.reject_reason,
            extra=c.extra or {},
        )
        # TODO(trace-attribution): a two-party TALK traces both sides' first-person facts under the
        # initiator's agent_id, so the target's fact is missing from its action stage. Fix that in the
        # trace layer, not here. Meanwhile the audit falls back to feedback_action_actual (attached under
        # this agent by the feedback call); once the trace is fixed the fallback stops firing on its own.
        per_step[c.step][c.agent_id].append(sc)

    # Fold each agent's calls into AgentStepViews ordered by step. Arrival order is the true order within
    # a step; stage order is only for aligning the display with the cognition loop, not for inferring what came first.
    for step, by_agent in sorted(per_step.items()):
        for aid, arrived in by_agent.items():
            beats = agent_beats.get((aid, step), [])
            if not arrived and not beats:
                continue
            traj = per_agent[aid]
            traj.steps.append(AgentStepView(
                step=step, world_time=world_times.get(step, ""),
                calls=sorted(arrived, key=lambda c: stage_sort_key(c.stage)),
                summary=summarize(arrived, traj.name, beats),
                beats=beats,
            ))

    # World skeleton: each step's time + the injections that landed in it, whoever authored them.
    # Agents' cells aren't copied here (see cells_at).
    world_sequence = [
        {"step": step, "world_time": world_times.get(step, ""), "injections": injections.get(step, [])}
        for step in sorted(per_step)
    ]

    return WorldAuditView(
        world_id=world_id,
        init=init,
        per_agent=per_agent,
        per_step=per_step,
        world_sequence=world_sequence,
        agent_names=names,
        personas={aid: {**d.soul_data, "importance": d.tier.value, "long_term_goals": d.long_term_goals}
                  for aid, d in definitions.items()},
    )
