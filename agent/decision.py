"""Decision engine for autonomous actions.

* ``_ACTION_SPACE`` is a static catalog of action types. Entries say what a type means;
  targets aren't enumerated there because the prompt's situation section already lists them.
* ``_llm_select`` (one path for every agent) hands that catalog plus the full in-character
  context to the LLM, which decides which option fits, why, and which target to bind.
* ``_parse_llm_selection`` only validates the bound target structurally (TALK targets present,
  MOVE targets reachable) and rejects illegal selections (the step ends ``DecisionStatus.FAILED``).
  Rule code stays structural; behavior comes from internal state, not weighted heuristics.

The decision prompt's inputs play three roles:
* Direction  = need + short_term_goals: what my action moves toward;
* Lens       = persona (temperament / values / self-image) + current emotion: how I think,
               weigh and react;
* Reality    = hard constraints (bindable options + bottom lines) + soft references
               (relations / memories / signals): the only ground I can act on and judge from.
Through the lens, toward the direction, within reality, pick one concrete feasible action.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, NamedTuple, Sequence

from agent.memory_types import Memory
from agent.perception import PerceptionPacket
from agent.relation import describe_relations, render_relation_lines
from agent.personality import ActionStatus, PersonalityLayer
from core.context import (
    GivenFacts,
    annotate_active_call,
    annotate_call,
    note_active_call_adoption,
)
from core.interfaces.action import (
    KIND_ITEM,
    KIND_OBJECT,
    ActionTarget, ActionType, AgentAction, MAX_ERRAND_TASKS, ErrandOrder, ErrandTask, ErrandTaskRequest, ErrandTaskType, Ref,
)
from core.interfaces.entity import WorldEntity, takeable_item_ids_named
from core.interfaces.actor import (
    ActorAction,
    ActorAnswerRejected,
    ActorDecision,
    ActorIntent,
)
from core.action_duration import estimated_hours_to_steps
from core.duration import describe_duration, describe_seconds
from core.interfaces.llm import IndexedRef, LLMMessage, LLMRouter, LLMScene, extract_json_object, output_budget
from core.interfaces.urgency import Urgency, parse_urgency
from core.logging import get_logger
from core.interfaces.perception import PerceivedIdentity, Situation, SpatialPerception, VisibleEntity
from core.prompts import (
    SIGNAL_CAPS,
    broadcast_tag,
    render_npc,
    ABSOLUTE_TIME_RULE_FIRST_PERSON,
    CLOSED_WORLD_FACT_RULE_FIRST_PERSON,
    DECEASED_MARK,
    condition_line,
    MEMORY_ORDER_HINT,
    URGENCY_SCALE_DESCRIPTION,
    SituationVoice,
    order_memories_chrono,
    person_referent,
    render_entity,
    render_memory,
    render_memory_lines,
    relation_legend,
    render_situation_header,
    render_sub_places,
    situation_location,
    urgency_label,
    vitality_line,
)

logger = get_logger(__name__)


@dataclass
class ActionIntent:
    """
    Structured intent produced at plan time and consumed by the ActionExecutor.
    Separates *what* the agent wants to achieve (plan) from *how* it unfolds (execution).
    """

    purpose: str                         # natural-language goal description
    estimated_steps: int = 1

    # Movement (MOVE)
    destination: str | None = None

    # Errand (ERRAND): a core type, so the payload stays strongly typed through
    # ``AgentAction.intent`` (an ``Any``, since core can't import this module).
    errand: "ErrandOrder | None" = None


@dataclass
class ActionCandidate:
    """One entry in the agent's action space.

    ``description`` says what the type means in the abstract and doesn't enumerate targets (the
    prompt's situation section shows them). The LLM picks the type by index and binds targets
    through the index slots in its response (see ``_TARGET_BINDERS``).
    """

    action_type: ActionType
    description: str


_ERRAND_TASK_PARAMETERS: dict[ErrandTaskType, str] = {
    ErrandTaskType.LOOK: "可填 person_index 看某人在不在",
    ErrandTaskType.DELIVER: "item_index 必填（“眼前的东西”中自己手上的一件），可填 person_index 指定收件人，否则放在目的地",
    ErrandTaskType.FETCH: "fetch_item_name 必填（目的地地上要取回的物品名称，≤20字）",
    ErrandTaskType.RELAY: "先填 person_index 指定听众或 announce=true 当众说（二选一），再填必填的 message（要原样说出口的话，≤60字）",
}


# Static action catalog.  Behavior comes from the LLM's choice of type and
# target, not from filtering this list at runtime.
_ACTION_SPACE: List[ActionCandidate] = [
    ActionCandidate(ActionType.TALK,         "与当前场景中某个可见角色面对面同步交谈（1v1，双方共同参与多步完成，生成完整对话，影响双边关系；必须在同一地点），但是交谈内容有被同一地点的人听到的风险。"),
    ActionCandidate(ActionType.SEND_MESSAGE, "向特定角色发送异步消息（对方下一步收到；只有收件人看得到，旁人既看不到也听不到），或向场景内所有人广播通知（当步生效，在场的人都听得到）；适合单边传达任意意图，收件人不在场也能送达"),
    ActionCandidate(ActionType.MOVE,         "移动到一个可前往的地点——换个地方，有可能会遇见新的人、看到新的东西、碰上新的事等等；若这一动还要把在场的某人强行一并带走（不问他愿不愿意），另填 move_carry_indices"),
    ActionCandidate(ActionType.WORK,         "专注完成某一件自身的事情（写作、练习、制作、经营、整理等）"),
    ActionCandidate(ActionType.PHYSICAL,     "对特定目标施加直接的、即时的物理干预或身体动作（攻击、推倒、搀扶、保护、制止、夺取、使用、拿起、放下、破坏等，可有益可有害）；对人动手填 physical_person_index，对物动手填 physical_entity_index，对此处可接受任务指派的人动手另有专属的一栏（见输出格式），三者必居其一；若是把“我手上的东西”里的一件交给在场某人，另填 physical_recipient_index"),
    # State only what it can do, its hard constraints and its risk in the world. Don't say it may
    # fail, and don't say it "changes nothing". That is a code-layer fact (the executor has no
    # world write access), and to the character it reads as "this option is useless", so models
    # almost stop picking it. Exposure is different: a real consequence each character weighs by
    # temperament, as TALK's being overheard is.
    ActionCandidate(ActionType.COVERT,       "暗中探查此处的某人某事，探听我本来无从得知的情形和情况——听清他们谈的是什么、看清他们做的是什么、看清此处发生了什么事、读到写着的是什么；须与目标同在一地，但是行迹有可能被在场的人察觉。"),
    ActionCandidate(ActionType.REST,         "暂时搁置外部事务进行休息（生理疲劳、情绪耗尽、心情低落、生命值亏损均可）；需要多个步骤，休息得越久，恢复的生命值越多"),
    ActionCandidate(ActionType.ERRAND,       f"让此处可接受任务指派的人替我去别处，执行下列一项或多项任务（{'；'.join(task.description for task in ErrandTaskType)}）。他需要一些时间后才回来报告任务完成情况，所以我指派完任务后可以做别的事情。"),
]

# Fixed expectation for SEND_MESSAGE: an async action can only confirm "the message went out"
# this step. Pinned, outcome (delivered) matches expected (delivery), so downstream (emotion gap,
# memory) needs no async special case; the real effect arrives later via replies + goal progress.
_SEND_MESSAGE_EXPECTED_OUTCOME = "把想传达的话送到对方面前"


def _entity_owner_name(entity: VisibleEntity, *, self_id: str, spatial: SpatialPerception) -> str | None:
    """Narrative referent for the holder: "我" for myself, else the perceived name, "某人" if
    unknown (never an id); None for things on the ground.

    Don't query the directory: use only holder identities available in perception.
    """
    holder = entity.holder_id
    if not holder:
        return None
    if holder == self_id:
        return "我"
    presence = spatial.visible_agents.get(holder) or spatial.visible_npcs.get(holder)
    return ((presence.identity.name if presence is not None else "") or "某人")


def _reject(reason: str) -> None:
    """Discard the LLM's selection, recording why on the call's trace.

    A rejection burns the beat (tier-1: a frozen beat beats a fabricated one), yet the response is
    HTTP-200 valid JSON, so ``ok``/``parse_ok`` read clean; without this the reason is invisible.
    """
    note_active_call_adoption(False, reason)
    return None


# What the retry tells the model about a rejected answer, keyed by the rejection reason. Each names
# the broken constraint in the prompt's own list and field names and stops there: suggesting
# another act would make the choice for the character. A reason missing here retries unchanged.
_REJECTION_NOTES: dict[str, str] = {
    "no_json_object": "我没有按上面的格式给出 JSON",
    "missing_selected_index": "我没有给出 selected_index，没说选哪一种行动",
    "selected_index_out_of_range": "我给的 selected_index 不是【我能做的】里的序号",
    "action_type_cooling_down": "我选的那种行动列在【此刻够不着的行动】里，此刻不可选",
    "missing_action_description": "我没有写 action_description，没说这一步做什么",
    "talk_without_target": (
        "TALK 的交谈对象要填「我能触及的人」里的序号，我没填，或填的序号不在这份名单上"
        "（「此处可接受任务指派的人」不在这份名单上）"
    ),
    "talk_target_not_present": "TALK 的交谈对象此刻不在场，当面交谈只能找「我能触及的人」里标(在场)的人",
    "send_recipients_unresolvable": "SEND_MESSAGE 的收件人序号不在「我能触及的人」名单上",
    "send_without_channel": "SEND_MESSAGE 既没指名收件人，也没选向此处众人发送（message_announce）",
    "message_required": "SEND_MESSAGE 没有写 message_content，没有要送出的原话",
    "move_while_confined": "我此刻行动自由受限制，无法自行前往别处，不可选 MOVE",
    "move_without_destination": "MOVE 的去处要填「我可前往」里的序号，我没填，或填的序号不在这份名单上",
    "errand_without_bearer": "ERRAND 要填「此处可接受任务指派的人」里替我完成任务的人，我没填，或填的序号不在这份名单上",
    "errand_without_destination": "ERRAND 的去处要填「我可前往」里的序号，我没填，或填的序号不在这份名单上",
    "errand_fetch_item_unresolved": "凭我给出的目的地和物品名称，无法确定要取回哪件物品",
    "errand_tasks_invalid": f"ERRAND 要按顺序填 1 到 {MAX_ERRAND_TASKS} 项任务，每项的类型和所需参数都要明确",
    "errand_person_unresolved": "任务里指名的人要用「我能触及的人」中的有效序号",
    "errand_address_conflict": "每项传话都要指定一个听众，或明确选择当众说",
    "errand_item_conflict": "同一趟指派不能重复处置同一件东西",
    "errand_item_not_in_hand": "ERRAND 让他带上的东西不在「我手上的东西」里",
    "physical_recipient_unresolvable": "要接东西的人必须是「我能触及的人」里标(在场)的人，我填的不是",
    "physical_recipient_not_held": "要交出去的东西不在「我手上的东西」里",
    "physical_recipient_without_entity": (
        "填了 physical_recipient_index 把东西交给谁，就要用 physical_entity_index 指出交的那件东西，"
        "且不能同时填 physical_person_index 或 physical_npc_index：填了它们，我下手的就成了那个人，没有东西可交"
    ),
    "physical_without_target": "PHYSICAL 没有指认出下手的对象，或填的序号不在对应的名单上",
}

_RETRY_AFTER_REJECTION = """\
我刚才的选择落不成行动：{note}。
我依上面说定的规矩与 JSON 格式，重新说出这一拍的选择，只输出 JSON、不写任何多余内容。"""


@dataclass(frozen=True)
class _Attempt:
    """One decision call: its result, the raw reply, and why the reply was rejected ("" if it
    wasn't, or no reason is known)."""

    result: "DecisionResult"
    reply: str = ""
    rejection: str = ""


@dataclass
class LLMSelection:
    """Result of LLM choosing one ``ActionCandidate`` from the action space."""

    action_type: ActionType
    target: ActionTarget
    action_description: str
    inner_monologue: str
    estimated_steps: int = 1
    urgency: Urgency = Urgency.NORMAL
    expected_outcome: str = ""
    # SEND_MESSAGE only: the verbatim words for the recipients / everyone present (narrative
    # layer, delivered and read by recipients). A different voice from action_description (my own
    # memory of the act). Empty for other actions.
    message_content: str = ""
    anonymous: bool = False
    # TALK only: see AgentAction.talk_topic.
    talk_topic: str = ""
    # ERRAND only: who runs it, where to, and what to do there. None for other actions.
    errand: "ErrandOrder | None" = None


def _text(payload: dict, key: str) -> str:
    """Conservative read of a string slot: anything that isn't a string reads as empty."""
    raw = payload.get(key)
    return raw.strip() if isinstance(raw, str) else ""


_AllLiveEntities = Callable[[], Sequence[WorldEntity]]


@dataclass(frozen=True)
class _Slots:
    """Raw target-related slots plus this step's candidate lists.

    Each list is a namespace: which list an index resolves against is decided by the field
    name, never by a category the LLM reports. ``packet`` absent = a test parsing directly;
    then we bind without validating.
    """

    payload: dict
    packet: "PerceptionPacket | None"
    visible_ids: List[str]      # present people: allow-list for TALK / PHYSICAL on a person / carry
    roster_ids: List[str]       # reachable people (incl. absent): list for the person_indices family
    reachable_ids: List[str]    # adjacent locations: destination_index / errand_destination_index
    entity_ids: List[str]       # things within reach: physical_entity_index
    entity_types: dict[str, str]
    # Who holds each thing within reach: a code-layer key from perception, never a prompt line.
    entity_holders: dict[str, str]
    npc_ids: List[str]          # people here with no mind of their own: errand_npc_index / physical_npc_index
    npc_start: int              # the first runner's number (see ``CandidateLists.npc_start``)
    # What I'm holding: a membership set, not an indexed list (see ``_own_item_ids``).
    own_item_ids: List[str]
    all_live_entities: _AllLiveEntities | None = None
    # Bare perceived name for each roster id (narrative layer), for text written about recipients.
    roster_names: dict[str, str] = field(default_factory=dict)
    # Filled indices that fell outside their list. IndexedRef.resolve drops them silently, so
    # record them here or they are lost. Entries name only slot and number, so audits don't
    # depend on slot names or prompt layout.
    dropped: List[str] = field(default_factory=list)
    # Why a binder refused, for a caller that must say so (the actor's form); see ``reject``.
    rejections: List[str] = field(default_factory=list)

    def reject(self, reason: str) -> None:
        self.rejections.append(reason)
        return _reject(reason)

    @property
    def grounded(self) -> bool:
        return self.packet is not None

    def filled(self, key: str) -> bool:
        """The LLM filled this index field. Channel choice depends only on whether it was filled,
        not whether it resolves: a filled but out-of-range index is a hallucination and must
        fail in its own channel, not slide into the next channel and match something there."""
        raw = self.payload.get(key)
        return isinstance(raw, int) and not isinstance(raw, bool)

    def flag(self, key: str) -> bool:
        """Declarative boolean slot (bound to no list, so no index). Only a real true counts:
        missing / null / string all mean undeclared — the point is to separate an explicit
        declaration from an empty answer."""
        return self.payload.get(key) is True

    def indices(self, key: str) -> list:
        """Tolerate a scalar int where an array was expected (wrap it); anything else invalid → empty."""
        raw = self.payload.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool):
            return [raw]
        return raw if isinstance(raw, list) else []

    def one(self, key: str, ids: Sequence[str], *, start: int = 1) -> str | None:
        if not self.grounded or not self.filled(key):
            return None
        raw = self.payload.get(key)
        resolved = IndexedRef(ids, start=start).resolve([raw])
        if not resolved:
            self.dropped.append(
                f"{key} 填了 #{raw}，而这份名单是 #{start} 到 #{start + len(ids) - 1}" if ids
                else f"{key} 填了 #{raw}，而这份名单是空的")
        return resolved[0] if resolved else None

    def npc(self, key: str) -> str | None:
        return self.one(key, self.npc_ids, start=self.npc_start)

    def many(self, key: str, ids: Sequence[str]) -> List[str]:
        """Resolve several indices, dropping duplicates and out-of-range ones."""
        if not self.grounded:
            return []
        raw = self.indices(key)
        resolved = IndexedRef(ids).resolve(raw)
        if len(resolved) < len({str(v) for v in raw}):
            self.dropped.append(
                f"{key} 填了 {raw}，只有 {len(resolved)} 个落在这份名单（共 {len(ids)} 项）内")
        return resolved


@dataclass(frozen=True)
class _Bound:
    """Binding result: the target plus any payload unique to the action type.

    ``description_suffix`` is appended to action_description by TALK (what I mean to say). ``errand`` is used only by ERRAND — the
    errand's content (where to, what to do there) doesn't fit in target, since it isn't a
    "who does this point at" relation.
    """

    target: ActionTarget
    description_suffix: str = ""
    errand: "ErrandOrder | None" = None


def _bind_send(slots: _Slots) -> "_Bound | None":
    """Two delivery channels: ``person_indices`` = directed (all recipients go into acts_on; a
    group send is one act); ``message_announce`` = announce to everyone here (empty acts_on).

    Don't treat an empty acts_on as a broadcast: "address everyone" and "the person I want isn't
    on the list" both look empty, and the lenient reading treats a beat that never touched the
    world as carried out. So reject when neither channel is used, or when no index resolves.
    If both are given, directed wins (declaration order is priority, as in ``_bind_physical``).

    No words, no message: ``action_description`` is the sender's own and is never delivered in
    their place.
    """
    recipients = slots.many("person_indices", slots.roster_ids)
    if slots.grounded and slots.indices("person_indices") and not recipients:
        return slots.reject("send_recipients_unresolvable")
    if slots.grounded and not recipients and not slots.flag("message_announce"):
        return slots.reject("send_without_channel")
    if not _text(slots.payload, "message_content"):
        return slots.reject("message_required")
    return _Bound(ActionTarget(acts_on=[Ref.agent(aid) for aid in recipients]))


def send_description(recipient_names: Sequence[str], *, words: str, anonymous: bool) -> str:
    """The sender's own act, for a SEND_MESSAGE that came without ``action_description``.

    Worded as a plan ("我打算"), as action_description is written before the act: without it a
    later reader can take the message as already delivered. A doubled "我打算做：我打算…" where a
    reader adds its own lead-in is the accepted cost. No recipients means the notice to everyone
    here, as in ``_bind_send``.
    """
    lead = "我打算匿名" if anonymous else "我打算"
    if recipient_names:
        names = "、".join(name or "某人" for name in recipient_names)
        return f"{lead}发消息给{names}说：「{words}」"
    return f"{lead}向在场众人发通知说：「{words}」"


def _bind_talk(slots: _Slots) -> "_Bound | None":
    """Face-to-face 1v1. The first person is the counterpart (acts_on + claims: the talk spends
    their turn); the rest are listeners (reaches only, so they stay free this step).

    No counterpart, or an absent one, rejects the step: letting it through would embed a parser
    diagnostic ("wanted to talk but didn't know to whom") into narrative memory.

    Models often put the real words in ``message_content`` (a SEND field); TALK has no delivery
    channel, so fold them into the description here, in code, or they are lost.
    """
    people = slots.many("person_indices", slots.roster_ids)
    if slots.grounded:
        if not people:
            return slots.reject("talk_without_target")
        if people[0] not in slots.visible_ids:
            return slots.reject("talk_target_not_present")
    target = (
        ActionTarget(
            acts_on=[Ref.agent(people[0])],
            claims=[Ref.agent(people[0])],
            reaches=[Ref.agent(aid) for aid in people[1:]],
        )
        if people else ActionTarget()
    )
    spoken = _text(slots.payload, "message_content")
    return _Bound(target, f"（我打算说：{spoken}）" if spoken else "")


def _bind_covert(slots: _Slots) -> "_Bound | None":
    """A covert act's object (person, place or thing) lives only in action_description; no
    structured target. Binding would need a channel per kind, or a classification question for the
    model (forbidden by CLAUDE.md §6).

    Don't add channels because some downstream can't read a target: whether COVERT has one follows
    from what it is, not from who consumes it.
    """
    return _Bound(ActionTarget())


def _bind_physical(slots: _Slots) -> "_Bound | None":
    """Four mutually exclusive channels: a person with cognition, a person without, a thing, or
    something abstract off the lists. Kind comes from the channel, never from the LLM.

    The no-cognition person has its own channel because nothing downstream fits it: merged,
    adjudication would write emotion/relation/memory (``TargetAgentEffect``) against an id with no
    ``Agent`` and silently fail into a null step.

    Never fall back across namespaces: retrying an out-of-range person index against the entity
    list turns "pin someone down" into "grab something" while the description still names a person.

    The recipient is a modifier on the entity channel, not a fourth channel; unresolved, or named
    for a thing not in my hands, it rejects the step, since the recipient is the substance of a
    hand-over. A PHYSICAL with no target is a broken decision, not a weaker act.

    A thing in someone else's hands reaches its holder: taking or working it lands on him. Holder
    and recipient never meet in one act, since only what I hold can be handed over; the executor
    relies on that to tell them apart.
    """
    acted_on: "Ref | None" = None
    recipient_id: str | None = None
    holder_id: str | None = None
    if slots.filled("physical_person_index"):
        person_id = slots.one("physical_person_index", slots.roster_ids)
        if person_id is not None and person_id in slots.visible_ids:   # a person must be present
            acted_on = Ref.agent(person_id)
    elif slots.filled("physical_npc_index"):
        npc_id = slots.npc("physical_npc_index")
        if npc_id is not None:
            acted_on = Ref.npc(npc_id)
    elif slots.filled("physical_entity_index"):
        entity_id = slots.one("physical_entity_index", slots.entity_ids)
        if entity_id is not None:
            acted_on = Ref.entity(entity_id, slots.entity_types.get(entity_id) or KIND_ITEM)
            holder = slots.entity_holders.get(entity_id)
            if holder and entity_id not in slots.own_item_ids and holder in slots.visible_ids:
                holder_id = holder
        if slots.filled("physical_recipient_index"):
            recipient_id = slots.one("physical_recipient_index", slots.roster_ids)
            if recipient_id is None or recipient_id not in slots.visible_ids:
                return slots.reject("physical_recipient_unresolvable")
            if slots.grounded and entity_id is not None and entity_id not in slots.own_item_ids:
                return slots.reject("physical_recipient_not_held")
    else:
        abstract = _text(slots.payload, "item_name")
        if abstract:
            acted_on = Ref.entity(abstract, KIND_OBJECT)
    if slots.filled("physical_recipient_index") and recipient_id is None:
        # A recipient without the entity channel: a hand-over with nothing to hand over.
        return slots.reject("physical_recipient_without_entity")
    if slots.grounded and acted_on is None:
        return slots.reject("physical_without_target")
    # Recipient and holder go into reaches, not acts_on: the act is on the thing (it changes hands
    # or is worked) and they are only affected. Not claims either — neither spends his turn.
    affected = recipient_id or holder_id
    return _Bound(ActionTarget(
        acts_on=[acted_on] if acted_on else [],
        reaches=[Ref.agent(affected)] if affected else [],
    ))


def _bind_move(slots: _Slots) -> "_Bound | None":
    """Acts on the destination. Carried people only have their turn taken (COMPEL); they aren't
    the act's object — acts_on and claims must not be mixed.

    Only present people can be carried (decide and the executor each check). Out-of-range carry
    indices are dropped one by one: carrying is an add-on to a complete move, deliberately unlike
    the hand-over recipient ("unresolvable → reject"). No destination rejects the step.
    """
    destination = slots.one("destination_index", slots.reachable_ids)
    if slots.grounded and destination is None:
        return slots.reject("move_without_destination")
    carried = [aid for aid in slots.many("move_carry_indices", slots.roster_ids)
               if aid in slots.visible_ids]
    return _Bound(ActionTarget(
        acts_on=[Ref.place(destination)] if destination else [],
        claims=[Ref.agent(aid) for aid in carried],
    ))


def _errand_tasks_from_payload(
    raw: object, roster_ids: Sequence[str], entity_ids: Sequence[str],
) -> tuple[ErrandTaskRequest, ...]:
    """Translate only the slots the selected task uses. A bad named audience never becomes public."""
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_ERRAND_TASKS:
        raise ActorAnswerRejected("errand_tasks_invalid")
    tasks: list[ErrandTaskRequest] = []
    for row in raw:
        if not isinstance(row, dict):
            raise ActorAnswerRejected("errand_tasks_invalid")
        try:
            kind = ErrandTaskType(row.get("type"))
        except ValueError:
            raise ActorAnswerRejected("errand_tasks_invalid") from None
        person_id = ""
        if kind is not ErrandTaskType.FETCH and "person_index" in row:
            raw_index = row["person_index"]
            found = IndexedRef(roster_ids).resolve([raw_index]) if isinstance(raw_index, (str, int)) else []
            if not found:
                raise ActorAnswerRejected("errand_person_unresolved")
            person_id = found[0]
        item_id = ""
        if kind is ErrandTaskType.DELIVER:
            raw_index = row.get("item_index")
            found = IndexedRef(entity_ids).resolve([raw_index]) if isinstance(raw_index, (str, int)) else []
            if not found:
                raise ActorAnswerRejected("errand_item_not_in_hand")
            item_id = found[0]
        relay = kind is ErrandTaskType.RELAY
        if relay and "announce" in row and not isinstance(row["announce"], bool):
            raise ActorAnswerRejected("errand_address_conflict")
        announce = relay and row.get("announce") is True
        if relay and bool(person_id) == announce:
            raise ActorAnswerRejected("errand_address_conflict")
        try:
            tasks.append(ErrandTaskRequest(
                type=kind, person_id=person_id, item_id=item_id,
                fetch_item_name=_text(row, "fetch_item_name") if kind is ErrandTaskType.FETCH else "",
                message=_text(row, "message") if relay else "", announce=announce,
            ))
        except ValueError:
            raise ActorAnswerRejected("errand_tasks_invalid") from None
    return tuple(tasks)


def _bind_errand(slots: _Slots) -> "_Bound | None":
    """Bind the trip once, then bind each task against its own namespace."""
    npc_id = slots.npc("errand_npc_index")
    if slots.grounded and npc_id is None:
        return slots.reject("errand_without_bearer")
    destination = slots.one("errand_destination_index", slots.reachable_ids)
    if slots.grounded and destination is None:
        return slots.reject("errand_without_destination")
    try:
        requested = _errand_tasks_from_payload(slots.payload.get("errand_tasks"), slots.roster_ids, slots.entity_ids)
    except ActorAnswerRejected as exc:
        return slots.reject(exc.reason)
    tasks: list[ErrandTask] = []
    items: set[str] = set()
    for task in requested:
        item_id = task.item_id
        if task.type is ErrandTaskType.DELIVER and item_id not in slots.own_item_ids:
            return slots.reject("errand_item_not_in_hand")
        if task.type is ErrandTaskType.FETCH:
            entities = slots.all_live_entities() if slots.all_live_entities else ()
            matches = takeable_item_ids_named(entities, task.fetch_item_name, destination or "")
            if len(matches) != 1:
                return slots.reject("errand_fetch_item_unresolved")
            item_id, = matches
        if item_id:
            if item_id in items:
                return slots.reject("errand_item_conflict")
            items.add(item_id)
        tasks.append(task.bind(item_id))
    order = ErrandOrder(npc_id, destination, tasks=tuple(tasks)) if npc_id and destination else None
    return _Bound(ActionTarget(acts_on=[Ref.npc(npc_id)] if npc_id else []), errand=order)


def _bind_nothing(slots: _Slots) -> "_Bound | None":
    """WORK / REST act only on oneself.

    No catch-all: a slot filled under another type (``destination_index``, ``item_name``) isn't
    bound, or the record and the narrative would name different things.
    """
    return _Bound(ActionTarget())


# One binder per action type; it owns all target resolution and structural validation for that
# type, so reading or adding a type touches one place. Default = acts only on oneself.
_TARGET_BINDERS: dict[ActionType, Callable[[_Slots], "_Bound | None"]] = {
    ActionType.SEND_MESSAGE: _bind_send,
    ActionType.TALK: _bind_talk,
    ActionType.COVERT: _bind_covert,
    ActionType.PHYSICAL: _bind_physical,
    ActionType.MOVE: _bind_move,
    ActionType.ERRAND: _bind_errand,
}


_ACTION_COMMON_FIELDS = frozenset({"action_description", "estimated_steps"})
_DECISION_FIELDS = frozenset({"inner_monologue", "expected_outcome", "urgency"})
_ACTION_FIELDS: dict[ActionType, frozenset[str]] = {
    ActionType.TALK: frozenset({"person_indices", "message_content", "talk_topic"}),
    ActionType.SEND_MESSAGE: frozenset({"person_indices", "message_content", "message_announce", "anonymous"}),
    ActionType.MOVE: frozenset({"destination_index", "move_carry_indices"}),
    ActionType.PHYSICAL: frozenset({
        "physical_person_index", "physical_npc_index", "physical_entity_index", "physical_recipient_index", "item_name",
    }),
    ActionType.ERRAND: frozenset({
        "errand_npc_index", "errand_destination_index", "errand_tasks",
    }),
}


def _action_fields(action_type: ActionType) -> frozenset[str]:
    """Action fields shared by autonomous decision parsing and actor interpretation."""
    return _ACTION_COMMON_FIELDS | _ACTION_FIELDS.get(action_type, frozenset())


@dataclass(frozen=True)
class CandidateLists:
    """The lists a decision binds its targets against, in prompt order.

    The one source for the decision prompt's #N, the parser's index resolution and the actor's
    briefing, so a number or an id means the same thing in all three.
    """

    roster: List[tuple[str, PerceivedIdentity]]   # people reachable (present or not)
    visible_ids: List[str]                          # the present among them
    npc_ids: List[str]
    reachable_ids: List[str]
    entity_ids: List[str]

    @property
    def roster_ids(self) -> List[str]:
        return [aid for aid, _who in self.roster]

    @property
    def npc_start(self) -> int:
        """Runners are numbered on from the roster, not from #1: both lists are people, and a
        number shared by both lets a slot take it from the wrong one and silently bind whoever
        holds it there (a talk meant for a runner lands on roster #1). Continued, the wrong
        list's number falls out of range and the decision is rejected."""
        return len(self.roster) + 1


def candidate_lists(packet: PerceptionPacket) -> CandidateLists:
    spatial = packet.spatial
    return CandidateLists(
        roster=_message_roster(packet),
        visible_ids=list(spatial.visible_agent_ids),
        npc_ids=list(spatial.visible_npc_ids),
        reachable_ids=[rl.location_id for rl in spatial.reachable_locations],
        entity_ids=[e.entity_id for e in spatial.visible_entities],
    )


def _slots_for(
    payload: dict, packet: PerceptionPacket | None, all_live_entities: _AllLiveEntities | None,
) -> _Slots:
    lists = candidate_lists(packet) if packet else None
    return _Slots(
        payload=payload,
        packet=packet,
        visible_ids=lists.visible_ids if lists else [],
        roster_ids=lists.roster_ids if lists else [],
        reachable_ids=lists.reachable_ids if lists else [],
        entity_ids=lists.entity_ids if lists else [],
        entity_types=(
            {e.entity_id: e.entity_type for e in packet.spatial.visible_entities}
            if packet else {}
        ),
        entity_holders=(
            {e.entity_id: e.holder_id for e in packet.spatial.visible_entities if e.holder_id}
            if packet else {}
        ),
        npc_ids=lists.npc_ids if lists else [],
        npc_start=lists.npc_start if lists else 1,
        # Sending something requires holding it (see ``_own_item_ids``).
        own_item_ids=_own_item_ids(packet) if packet else [],
        all_live_entities=all_live_entities,
        roster_names={aid: who.name for aid, who in lists.roster} if lists else {},
    )


def _with_estimated_steps(payload: dict, seconds_per_step: int) -> dict:
    """A model's answer with its ``estimated_hours`` converted into the slots' ``estimated_steps``.
    The model never states steps; a step count it writes anyway is ignored."""
    return {**payload, "estimated_steps": estimated_hours_to_steps(payload.get("estimated_hours"), seconds_per_step)}


def _select(payload: dict, action_type: ActionType, slots: _Slots) -> LLMSelection | None:
    """One selection of ``action_type`` from the flat slots, bound by that type's binder.

    Shared by the model's answer and the actor's form: both are bound by the same rules.
    """
    description = _text(payload, "action_description")
    if not description and action_type is not ActionType.SEND_MESSAGE:
        return slots.reject("missing_action_description")

    steps_raw = payload.get("estimated_steps", 1)
    if isinstance(steps_raw, bool) or not isinstance(steps_raw, int) or steps_raw < 1:
        estimated_steps = 1
    else:
        estimated_steps = steps_raw

    # Targets resolve only via IndexedRef indices; raw ids from the LLM aren't accepted. Each
    # type's binding and structural checks belong to its binder (see _TARGET_BINDERS); the
    # default acts only on oneself.
    bound = _TARGET_BINDERS.get(action_type, _bind_nothing)(slots)
    if slots.dropped:
        # Out-of-range indices were dropped silently and the action stands; record them so the
        # hallucination can be traced later.
        annotate_active_call(dropped_indices=list(slots.dropped))
    if bound is None:
        return None          # the binder already recorded the reason on this call's trace
    if not description:
        # SEND_MESSAGE models often fill only message_content; the binder has already required
        # it and resolved the recipients, so the act can be described from them.
        description = send_description(
            [slots.roster_names.get(ref.id, "") for ref in bound.target.acts_on],
            words=_text(payload, "message_content"),
            anonymous=payload.get("anonymous") is True,
        )
        annotate_active_call(action_description_from_message=True)

    return LLMSelection(
        action_type=action_type,
        target=bound.target,
        errand=bound.errand,
        action_description=description + bound.description_suffix,
        inner_monologue=_text(payload, "inner_monologue"),
        estimated_steps=estimated_steps,
        urgency=parse_urgency(payload.get("urgency"), default=Urgency.NORMAL),
        expected_outcome=_text(payload, "expected_outcome"),
        message_content=_text(payload, "message_content"),
        anonymous=action_type is ActionType.SEND_MESSAGE and payload.get("anonymous") is True,
        talk_topic=_text(payload, "talk_topic") if action_type is ActionType.TALK else "",
    )


class DecisionStatus(str, Enum):
    """Four-valued decision result.

    - ``ACTED``         — acts: carries an executable ``AgentAction``.
    - ``NO_ACTION``     — declines: a successful decision that deliberately doesn't act this
      beat (the LLM returned ``act:false``).
    - ``FAILED``        — decision failed: the decision LLM was unavailable / output unparseable
      (even after retry).
    - ``NOT_SCHEDULED`` — never entered the decision loop this step: the scheduler's cadence gate
      kept it out (see ``AgentScheduler.plan``) and no LLM call ran. Not a cognitive outcome but
      "the engine didn't ask this beat" — the body stays idle and can still be recruited.

    The last three mean no autonomous action and no narrative/state footprint (Rule 1 tier-1);
    they differ only in the code layer (status + log level), which cadence-gate tuning needs to
    tell "nobody was asked" from "asked but declined/failed".
    """

    ACTED = "acted"
    NO_ACTION = "no_action"
    FAILED = "failed"
    NOT_SCHEDULED = "not_scheduled"


@dataclass(frozen=True)
class DecisionResult:
    """Return value of ``decide``: a status plus an action (non-empty only when ACTED)."""

    status: DecisionStatus
    action: AgentAction | None = None

    @classmethod
    def acted(cls, action: AgentAction) -> "DecisionResult":
        return cls(DecisionStatus.ACTED, action)

    @classmethod
    def no_action(cls) -> "DecisionResult":
        return cls(DecisionStatus.NO_ACTION)

    @classmethod
    def failed(cls) -> "DecisionResult":
        return cls(DecisionStatus.FAILED)


class DecisionEngine:
    """Choose a next action from current cognition state."""

    def __init__(
        self,
        llm_router: LLMRouter,
        *,
        seconds_per_step: int = 3600,
        world_start_second_of_day: int = 0,
        all_live_entities: _AllLiveEntities | None = None,
    ) -> None:
        self._all_live_entities = all_live_entities
        self._llm_router = llm_router
        self._seconds_per_step = seconds_per_step
        # Time of day at world start (injected by the world layer): "today/yesterday" in memory
        # prefixes counts midnights crossed, which a duration alone can't give.
        self._world_start_second_of_day = world_start_second_of_day

    def _step_duration_hint(self) -> str:
        """Human-readable single-step duration for LLM prompt anchoring."""
        return describe_duration(1, self._seconds_per_step)

    async def decide(
        self,
        *,
        personality: PersonalityLayer,
        packet: PerceptionPacket,
        held_back: frozenset[ActionType] = frozenset(),
    ) -> DecisionResult:
        """Produce one decision (ACTED / NO_ACTION / FAILED, see ``DecisionStatus``).

        Every agent takes the same path: one in-character prompt + AGENT_DECISION_MAIN + retry.
        ``held_back``: types under cooldown (``agent.action_cooldown``), ruled out like an
        unreachable type.
        """

        return await self._llm_select(personality, packet, _ACTION_SPACE, held_back)

    def _build_action(
        self,
        selection: LLMSelection,
        personality: PersonalityLayer,
        packet: PerceptionPacket,
    ) -> AgentAction:
        """Assemble the executable ``AgentAction`` from a parsed selection."""
        # SEND_MESSAGE is async: see _SEND_MESSAGE_EXPECTED_OUTCOME.
        if selection.action_type == ActionType.SEND_MESSAGE:
            expected_outcome = _SEND_MESSAGE_EXPECTED_OUTCOME
        else:
            expected_outcome = selection.expected_outcome
        intent = ActionIntent(
            purpose=selection.action_description,
            estimated_steps=selection.estimated_steps,
            destination=selection.target.acted_on_place if selection.action_type == ActionType.MOVE else None,
            errand=selection.errand,
        )
        return AgentAction(
            agent_id=personality.soul.agent_id,
            step=packet.spatial.current_step,
            action_type=selection.action_type,
            action_description=selection.action_description,
            target=selection.target,
            inner_monologue=selection.inner_monologue,
            expected_outcome=expected_outcome,
            estimated_steps=selection.estimated_steps,
            urgency=selection.urgency,
            talk_topic=selection.talk_topic,
            remaining_steps=selection.estimated_steps,
            status=ActionStatus.IN_PROGRESS,
            # This can become a message's intent, so it stays narrative.
            reason=selection.inner_monologue,
            content=selection.message_content if selection.action_type == ActionType.SEND_MESSAGE else "",
            anonymous=selection.anonymous,
            intent=intent,
        )

    # ------------------------------------------------------------------
    # LLM-driven selection
    # ------------------------------------------------------------------

    async def _llm_select(
        self,
        personality: PersonalityLayer,
        packet: PerceptionPacket,
        candidates: Sequence[ActionCandidate],
        held_back: frozenset[ActionType] = frozenset(),
    ) -> DecisionResult:
        """Unified decision path: full in-character context + structured choice.

        ``act:false`` → NO_ACTION; LLM error or no parseable selection → FAILED (never a fabricated
        default action); otherwise ACTED.

        Retries once at the semantic level: ``complete_with_retry`` only retries transport
        failures, so an HTTP-200 JSON missing a field would otherwise burn the beat. When the first
        answer was rejected for a known reason, the retry keeps the same prompt, adds that answer
        and says which constraint it broke (``_REJECTION_NOTES``); resent unchanged, the model
        tends to make the same choice again. Nothing is relaxed and no field is filled in for the
        LLM: fabricated cognition is far worse than a lost beat. Transport retry stays in the
        provider.
        """

        system_prompt, user_prompt, given_facts = self._build_decision_prompt(
            personality, packet, candidates, held_back=held_back)
        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]
        first = await self._attempt_selection(
            personality, packet, candidates, messages, given_facts, held_back)
        if first.result.status is not DecisionStatus.FAILED:
            return first.result
        logger.info(
            "decision_retry_after_unusable_output",
            extra={
                "agent_id": personality.soul.agent_id,
                "step": packet.spatial.current_step,
                "rejection": first.rejection,
            },
        )
        # The note goes after the first answer, so the prompt prefix stays the cached one.
        note = _REJECTION_NOTES.get(first.rejection)
        if note is not None:
            messages = [
                *messages,
                LLMMessage(role="assistant", content=first.reply),
                LLMMessage(role="user", content=_RETRY_AFTER_REJECTION.format(note=note)),
            ]
        retried = await self._attempt_selection(
            personality, packet, candidates, messages, given_facts, held_back)
        return retried.result

    async def _attempt_selection(
        self,
        personality: PersonalityLayer,
        packet: PerceptionPacket,
        candidates: Sequence[ActionCandidate],
        messages: Sequence[LLMMessage],
        given_facts: Sequence[str],
        held_back: frozenset[ActionType] = frozenset(),
    ) -> _Attempt:
        """One decision LLM call + parse. A ``FAILED`` result is retryable by the caller."""

        agent_id = personality.soul.agent_id
        step = packet.spatial.current_step
        # Code-layer diagnostics (→ LLMCallTrace.extra): record the prompt's #N index ↔ display
        # text mapping on the trace so audits needn't regex the prompt. Each table matches an
        # index contract in the prompt:
        #   action_menu           = 0-based, matches _format_candidate_line; selected_index
        #                           indexes candidates directly.
        #   person_candidates     = 1-based, matches #N in "我能触及的人" (_message_roster order).
        #   destination_candidates= 1-based, matches #N in "我可前往" (reachable_locations order).
        #   item_candidates       = 1-based, matches #N in "眼前的东西" (visible_entities order;
        #                           short name e.name, plus the holder for held items so audits can
        #                           tell whether it was free to take).
        #   npc_candidates        = numbered on from person_candidates (CandidateLists.npc_start),
        #                           matches #N in the people-here list (visible_npcs order);
        #                           shared by errand_npc_index and physical_npc_index.
        #   The recipient (physical_recipient_index) uses the person_candidates indices; no
        #   separate map. Errand recipient indices also use person_candidates;
        #   item_index on a deliver task uses a subset of item_candidates (only what I hold), so no map either.
        action_menu = {
            str(i): (
                c.action_type.value.upper()
                if hasattr(c.action_type, "value")
                else str(c.action_type).upper()
            )
            for i, c in enumerate(candidates)
        }
        person_candidates = {
            str(i): who.name for i, (aid, who) in enumerate(_message_roster(packet), 1)
        }
        destination_candidates = {
            str(i): (rl.view.name or "某处")
            for i, rl in enumerate(packet.spatial.reachable_locations, 1)
        }
        npc_candidates = {
            str(i): (packet.spatial.visible_npcs[nid].identity.name or "某人")
            for i, nid in enumerate(packet.spatial.visible_npc_ids, candidate_lists(packet).npc_start)
        }
        item_candidates = {
            str(i): (
                f"{e.name or '某物'}（{owner}）" if (
                    owner := _entity_owner_name(e, self_id=agent_id, spatial=packet.spatial)
                ) else (e.name or "某物")
            )
            for i, e in enumerate(packet.spatial.visible_entities, 1)
        }
        try:
            with annotate_call(
                given_facts=list(given_facts),
                action_menu=action_menu,
                person_candidates=person_candidates,
                destination_candidates=destination_candidates,
                item_candidates=item_candidates,
                npc_candidates=npc_candidates,
                location=situation_location(packet.spatial),
            ):
                response = await self._llm_router.complete_with_retry(
                    LLMScene.AGENT_DECISION_MAIN,
                    list(messages),
                    temperature=0.7,
                    # Common decision prose ≤130 chars + time labels/metadata ≈310 tokens.
                    # Four relays at ≤60 chars × 1.5 + ~25 JSON/enum/index tokens per task.
                    max_tokens=output_budget(310 + MAX_ERRAND_TASKS * 115),
                    json_mode=True,
                )
        except Exception as exc:
            logger.warning(
                "decision_llm_failed",
                extra={"agent_id": agent_id, "step": step, "error": str(exc)},
            )
            return _Attempt(DecisionResult.failed())

        reply = response.content
        payload = extract_json_object(reply)
        if not isinstance(payload, dict):
            note_active_call_adoption(False, "no_json_object")
            logger.warning("decision_unparseable", extra={"agent_id": agent_id, "step": step})
            return _Attempt(DecisionResult.failed(), reply, "no_json_object")

        # Declining (act:false) is a successful decision not to act, kept apart from parse failure
        # at the source: no executor, memory or state change, info log only. Only an explicit
        # false (JSON or the string "false") counts; anything ambiguous is not a decline.
        act = payload.get("act")
        if act is False or (isinstance(act, str) and act.strip().lower() == "false"):
            # Adopted: the output was used and says "do nothing"; marking it discarded would log
            # deliberate restraint as failure.
            logger.info("decision_no_action", extra={"agent_id": agent_id, "step": step})
            return _Attempt(DecisionResult.no_action(), reply)

        condition = personality.state.condition
        selection, rejection = self._parse_selection(
            payload, candidates, packet, held_back=held_back,
            confined=condition is not None and condition.confined,
        )
        if selection is None:  # _parse_selection already recorded the reason on the trace
            logger.warning("decision_unparseable", extra={"agent_id": agent_id, "step": step})
            return _Attempt(DecisionResult.failed(), reply, rejection)
        action = self._build_action(selection, personality, packet)
        target = action.target
        target_ref = ",".join(target.acted_on_ids)
        logger.info(
            "decision_acted",
            extra={
                "agent_id": agent_id,
                "step": step,
                "action_type": action.action_type.value,
                "target": target_ref,
                "description": action.action_description,
                "urgency": action.urgency,
                "estimated_steps": action.estimated_steps,
            },
        )
        return _Attempt(DecisionResult.acted(action), reply)


    # ------------------------------------------------------------------
    # The actor's action: same slots, same binders
    # ------------------------------------------------------------------

    def bind_actor_action(
        self,
        action: ActorAction,
        *,
        personality: PersonalityLayer,
        packet: PerceptionPacket,
    ) -> AgentAction:
        """The actor's form as an executable action, bound by the rules a model's answer is.

        Raises ``ActorAnswerRejected`` with the binder's reason when a target isn't on the
        character's lists, or the type's structural rules refuse it (talking to someone absent,
        a physical act with no target...).
        """
        payload = _actor_payload(action, candidate_lists(packet))
        slots = _slots_for(payload, packet, self._all_live_entities)
        selection = _select(payload, action.action_type, slots)
        if selection is None:
            raise ActorAnswerRejected(slots.rejections[-1] if slots.rejections else "unbindable")
        return self._build_action(selection, personality, packet)

    async def interpret_actor_decision(
        self,
        text: str,
        *,
        personality: PersonalityLayer,
        packet: PerceptionPacket,
        recent: Sequence[str] = (),
        recalled: Sequence[Memory] = (),
        intent: ActorIntent | None = None,
        base: ActorAction | None = None,
    ) -> tuple[ActorDecision | None, str] | None:
        """Resolve the character's intent into a decision this step can execute: an action, or
        doing nothing this step, with the reading's reasoning. The decision is ``None`` when the
        reading finds the intent unclear; its reasoning then says where the reading got stuck.

        Functional. The ends come only from the intent; what it leaves open is filled from what the
        character knows (``recent``: his latest doings; ``recalled``: memories the intent brings
        up), only as far as execution needs. ``base`` is the part already fixed (a chosen operation,
        its target and parameters): the reading fills around it and never changes it
        (``ActorAnswerRejected``). Goals are amended in the mind, never read from an intent.
        ``None`` when the reading names nothing executable, or the call fails (Rule 1: nothing is
        persisted from it).
        """
        has_selected_operation = intent is not None and base is not None
        fixed_payload = _fixed_intent_payload(packet, intent, base) if has_selected_operation else None
        agent_id = personality.soul.agent_id
        try:
            response = await self._llm_router.complete(
                LLMScene.ACTOR_INTENT,
                [
                    LLMMessage(role="system", content=self._intent_system_prompt()),
                    LLMMessage(role="user", content=self._intent_user_prompt(
                        text, personality, packet, recent=recent, recalled=recalled,
                        fixed=(base, fixed_payload) if has_selected_operation else None,
                    )),
                ],
                temperature=0.2,
                # reason ≤60 + action ≤40 + expectation ≤30 chars and metadata ≈260 tokens.
                # Each relay adds ≤60 chars × 1.5 + ~25 JSON/enum/index tokens.
                max_tokens=output_budget(260 + MAX_ERRAND_TASKS * 115),
                json_mode=True,
            )
        except Exception as exc:
            logger.warning(
                "actor_decision_interpret_failed", extra={"agent_id": agent_id, "error": str(exc)},
            )
            return None
        payload = extract_json_object(response.content)
        if not isinstance(payload, dict):
            note_active_call_adoption(False, "no_json_object")
            logger.info("actor_decision_unreadable", extra={"agent_id": agent_id})
            return None
        payload = _with_estimated_steps(payload, self._seconds_per_step)
        reason = _text(payload, "reason")
        decision = payload.get("decision")
        # Idling is no reading of an intent that already fixed an act: that conflict is unclear.
        if decision == "idle" and not has_selected_operation:
            return ActorDecision(idle=True), reason
        if decision == "act":
            lists = candidate_lists(packet)
            if has_selected_operation:
                action = _constrained_actor_action_from_payload(payload, fixed_payload, lists, intent, base)
            else:
                action = _actor_action_from_payload(payload, lists)
            if action is not None:
                return ActorDecision(action=action), reason
        note_active_call_adoption(False, "invalid_action" if decision == "act" else "unclear")
        logger.info("actor_decision_unclear", extra={"agent_id": agent_id})
        return (None, reason) if decision == "unclear" else None

    def _intent_system_prompt(self) -> str:
        """Byte-identical across calls in a world (the step duration is a world constant): the
        fixed part of an intent and everything about the character go in the user message."""
        catalog = "\n".join(_format_candidate_line(i, c) for i, c in enumerate(_ACTION_SPACE))
        output = ",\n".join(f'  "{key}": {value}' for key, value in self._intent_output_fields().items())
        step_duration = self._step_duration_hint()
        return f"""【角色】
你是意图解析器：把一个角色此刻的意图，解析成他这一步可执行的决策（落到下面的行动类型和带 #序号 的名单上）。目的只来自意图本身；你只为它找到能执行的做法，不替角色另立目的。

【输入】
- 下面先给出这个角色是谁、他的关系、近来做过的事、记得的相关的事和这一步传到他这里的动静、广播与捎话，再给出他此刻的处境和可指认的名单。都以角色的「我」来写，名单各带 #序号。
- 若有【已定下的】，那是这个意图里已经定死的行动类型、对象和参数；这时意图以这件事开头，后面接着的是他对这件事的交代。
- 最后是他此刻的意图。意图里的「我」、「他」「她」或角色名，都指这个角色。
- 这个世界里时间每推进一步是{step_duration}。

【任务】
先看意图具体到哪一档，再照这一档解析：
1. 说清了一件具体的事：照原样落地，不增不改。
2. 说了要做什么，但没说用哪种行动、缺对象或参数：从他所知的里补齐，只补到能执行为止。
3. 只说了方向或目标（比如要知道什么、要讨好谁、要离开……）：拟出此刻最直接、他够得着的第一步，只拟这一步，分量按这一步的时长来定，不只做片刻。比如意图是要弄清一件事，这一步有好几个小时，就拟成找他把这件事问清楚，而不只是上前问一句。
4. 明确说的是这一步先不动（比如先等等、看看再说等等）：decision 填 idle。
5. 读不出他要什么，或把决定交了出去（比如"看着办""随便"等等）：decision 填 unclear。

【约束】
- 目的只来自意图：他的关系和所知的信息只用来找做法，不用来添一个意图里没有的目的。
- 所选行动类型、对象和任务参数必须与 action_description、expected_outcome 表达同一件事；意图和【已定下的】中已明确的内容优先，描述不得改变这些内容。
- 意图里说明了的（行动类型、对象、要说的原话、参数等等）一律不改。【已定下的】栏原样保留，不在输出里重复。
- 行动类型：意图指定了就用指定的；没指定，就按意图要达成的目标或方向，选最可能达成它的那种。
- 意图里说定了的事，分量照原样：不因这一步有多长而把它扩大或缩小。
- 要说出口的话：意图里有原话就照录；只说了要传达的意思，就照这意思写成他会说出口的话；什么都没说就不写。
- 交谈的来意：只写意图里说了的、要谈的那件事；意图没说要谈什么，就不填。找谁谈、谁旁听、怎么听，都不是来意。
- 只用所给的：需要序号的对象在名单上找不到就留空，不猜一个相近的；不臆造他不知道的人和事。
- 序号只取自对应名单，各份名单各自从 1 数起，不混用。
- TALK 只能找标(在场)的人；SEND_MESSAGE 可以发给标(不在场)的人。
- 拿起、使用、毁坏等等是不同的事，不能互换。指派任务时，去处必须是已定下的或意图里说明的，不替他猜。
- 有【已定下的】时，decision 只能是 act 或 unclear：意图与已定下的冲突，或超出了它，就填 unclear，不把要求悄悄删掉。

【行动类型】
{catalog}

【说明】
相关人物的关系各栏的含义：{relation_legend()}

【输出】
严格 JSON，字段按下面的次序写，只填与 decision 和所选类型相关的字段，其余省略：
{{
{output}
}}
（urgency 取值含义：{URGENCY_SCALE_DESCRIPTION}）
"""

    @staticmethod
    def _errand_tasks_format() -> str:
        tasks = "\n".join(
            f"    {kind.value} {kind.description}，{_ERRAND_TASK_PARAMETERS[kind]}；"
            for kind in ErrandTaskType
        )
        return f"""<按执行顺序写 1–{MAX_ERRAND_TASKS} 项，每项先填 type，再填该项参数：
{tasks}
    person_index 均为“我能触及的人”序号，同一件物品只指派一次。
    格式为 JSON 数组。以下仅示意格式，序号和文字均为占位；只填实际需要的任务，不照抄示例：
    [
      {{"type":"look","person_index":1}},
      {{"type":"deliver","item_index":1,"person_index":2}},
      {{"type":"fetch","fetch_item_name":"<物品名称>"}},
      {{"type":"relay","person_index":2,"message":"<原话>"}}
    ]
    当众传话时，该项改用 {{"type":"relay","announce":true,"message":"<原话>"}}，不填 person_index。>"""

    def _intent_output_fields(self) -> dict[str, str]:
        step_duration = self._step_duration_hint()
        return {
            "reason": '"<先想清楚：这个意图要做什么，怎样落到行动类型和名单上；表达尽量简洁易懂，≤60字>"',
            "decision": '"<act | idle | unclear>"',
            "selected_index": '<act 时：【行动类型】里的序号，0 起>',
            "person_indices": '<最多10个整数，"我能触及的人"的序号；TALK 第一个是交谈对象，其余旁听；SEND_MESSAGE 是收件人>',
            "message_announce": '<SEND_MESSAGE 不指名、向此处众人发送通知时填 true>',
            "destination_index": '<MOVE 的去处，"我可前往"的序号>',
            "move_carry_indices": '<最多10个整数，MOVE 时强行带走的在场者，"我能触及的人"的序号>',
            "physical_person_index": '<PHYSICAL 对人，"我能触及的人"里标(在场)者的序号>',
            "physical_npc_index": '<PHYSICAL 对"此处可接受任务指派的人"中的人，其序号>',
            "physical_entity_index": '<PHYSICAL 对物，"眼前的东西"的序号>',
            "physical_recipient_index": '<把"我手上的东西"里的一件交给某个在场者时，"我能触及的人"的序号；不在他手上的东西交不出去>',
            "item_name": '"<PHYSICAL 的对象不在任何名单上时，写它的名称，≤10字>"',
            "errand_npc_index": '<ERRAND 执行任务的人，"此处可接受任务指派的人"中的序号>',
            "errand_destination_index": '<ERRAND 去哪，"我可前往"序号>',
            "errand_tasks": self._errand_tasks_format(),
            "estimated_hours": f'<act 时：数字，单位小时，可带小数；这件事要做多久——意图里说了就照它；没说就按要做的事本身估：意图说定的事照它本来的长短，照第 3 档拟出的事按这一步的时长来定，持续做下去的事一般占满一步或几步。要合乎常理、和这件事相称（比如睡一觉一般是几个小时，不会是两天两夜）；每步{step_duration}，不足一步按一步算>',
            "action_description": '"<act 时：角色第一人称，写这一步做什么，≤40字>"',
            "talk_topic": '"<TALK 时，意图里说明的、要让对方一开始就知道的来意，用第三人称，比如“A找B谈关于某某事”，而不是“我要找B谈某某事”，≤30字；没说明就不填>"',
            "message_content": '"<SEND_MESSAGE 要送出的原话，第一人称对收件人说，≤60字；SEND_MESSAGE 必填。TALK 不填：交谈的话由角色当面一句句说>"',
            "anonymous": '<仅 SEND_MESSAGE：意图明确要求不让收件人知道是谁发的时填 true，否则填 false；固定参数必须原样保留。匿名只隐藏发送人的名字，跟这话有多机密、多要紧无关：定向消息旁人本来就看不到，比如「私下」「悄悄」「秘密地」「别让旁人知道」说的是保密，一般情况下实名就够了，不用匿名；广播时在场的人都听得到内容，匿名也只是让他们不知道是谁说的。如果意图里确实说了不想让收件人知道是角色自己（如「匿名」「不署名」「别让他知道是我」，比如要给不信他的人发一句假话、误导的话，又不想让对方知道是他发的），填 true>',
            "expected_outcome": '"<act 时：角色第一人称，这一步想带来什么，≤30字；意图里读不出就不填>"',
            "urgency": '"<SEND_MESSAGE 时：low | normal | high | critical，照上面这句原话有多急来定>"',
        }

    def _intent_user_prompt(
        self, text: str, personality: PersonalityLayer, packet: PerceptionPacket, *,
        recent: Sequence[str], recalled: Sequence[Memory],
        fixed: "tuple[ActorAction, dict] | None",
    ) -> str:
        awareness = packet.internal_context
        now, sps, day_start = packet.spatial.current_step, self._seconds_per_step, self._world_start_second_of_day
        lines: List[str] = [
            "【我是谁】",
            personality.soul.identity_text() + "。",
            "",
            "【我知道的】",
            describe_relations(awareness.relevant_relations),
        ]
        lines.append(f"我近来做过的事（{MEMORY_ORDER_HINT}）：\n{_bullet_block(list(recent))}")
        recalled_lines = render_memory_lines(
            recalled, now_step=now, seconds_per_step=sps, world_start_second_of_day=day_start)
        if recalled_lines:
            lines.append(f"我记得的、与这个意图相关的事（{MEMORY_ORDER_HINT}）：\n{_bullet_block(recalled_lines)}")
        _render_perceived_signals(packet, lines, GivenFacts())
        lines.append("")
        situation_header = render_situation_header(
            Situation.from_spatial(packet.spatial), voice=SituationVoice.FIRST,
        )
        if situation_header:
            lines.extend([situation_header, ""])
        lines.append("【名单】")
        _render_candidate_lists(personality, packet, lines, GivenFacts())
        words = text.strip()
        if fixed is not None:
            base, payload = fixed
            shown = {k: v for k, v in payload.items() if k not in _INTENT_FILLED_FIELDS}
            lines.extend([
                "",
                "【已定下的】",
                f"已定下的栏（序号沿用上面的名单）：{json.dumps(shown, ensure_ascii=False)}",
            ])
            if base.action_type is ActionType.TALK:
                lines.append("person_indices 的第一个已定下；旁听的人可以按意图再添。")
            # The fixed thing heads the intent instead of standing beside it, so a subject or
            # object the words leave out falls on it: read alone, "去某处看看" under a fixed errand
            # reads as the character going himself, a conflict. An errand with a fixed destination
            # already carries a colon ("…指派任务：前往某处看看").
            head = base.action_description
            if words:
                words = f"{head}{'，' if '：' in head else '：'}{words}"
            else:
                words = head
        lines.extend([
            "",
            "【意图】",
            words,
            "",
            "依上面说定的规则与 JSON 格式解析，只输出 JSON。",
        ])
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def _build_decision_prompt(
        self,
        personality: PersonalityLayer,
        packet: PerceptionPacket,
        candidates: Sequence[ActionCandidate],
        *,
        held_back: frozenset[ActionType] = frozenset(),
    ) -> tuple[str, str, List[str]]:
        """(system, user, given_facts).

        given_facts are the facts put in front of the agent, tagged by channel, attached to
        ``LLMCallTrace.extra`` so audits can judge whether the output invented facts. Built here
        alongside the prompt so both share one source: a channel added to the prompt but not
        declared makes the audit flag sourced statements as fabricated. Intents, goals and lists
        aren't facts (the lists are declared via action_menu and friends).
        """
        awareness = packet.internal_context
        spatial = packet.spatial

        lines: List[str] = []
        facts = GivenFacts()
        # Inputs split three ways (see the module docstring): lens × direction × reality.

        # Situation header: the only carrier of when and where, at the very top of user content
        # (§3). The location is the perceived location_view, never a bare location_id; the reality
        # section doesn't repeat it — "我可前往" is relative to this header.
        situation_header = render_situation_header(
            Situation.from_spatial(spatial), voice=SituationVoice.FIRST,
        )
        if situation_header:
            lines.append(situation_header)
            lines.append("")
            facts.add("此刻何时何地", situation_header)

        # 1) 【我是谁】 lens = persona + current emotion (how I think / weigh / react); emotion is
        # the post-perception one (awareness.emotion).
        lines.append("【我是谁】（我怎么想、怎么权衡、怎么反应，都由它决定）")
        lines.append(personality.to_prompt_context(include_goals=False, include_emotion=False))
        lines.append(f"我此刻的心境：{awareness.emotion.summary()}")
        facts.add("我此刻的心境", awareness.emotion.summary())
        lines.append("")

        # 2) 【我要往哪儿】 direction = need + intent + external pressure (what actions move toward)
        lines.append("【我要往哪儿】（我的行动应当朝它迈进，而不是漫无目的）")
        lines.append(f"我最迫切的需求与目标：{awareness.need_evaluation.prompt_context or '（暂无特别迫切的）'}")
        long_term_goals = getattr(awareness.need_evaluation, "long_term_goals", None)
        if long_term_goals:
            # Discrete items as a list (Prompt Design Principle 4), not one run-on line.
            lines.append("我的长期目标（我的未来指引，长期行动方向）：")
            lines.extend(f"  - {g}" for g in long_term_goals[:3])
        # External drivers are things happening outside (not his own intent), so declare them as
        # facts; needs and goals are direction, not facts.
        facts.add("外部驱动", [getattr(eg, "text", "")
                              for eg in getattr(awareness.need_evaluation, "external_goals", [])])
        for eg in getattr(awareness.need_evaluation, "external_goals", []):
            # Neutral prefix; urgency_label ("【不紧急】"/"【一般】"/"【紧急】"/"【非常紧急】") carries the
            # urgency, so don't presume it's pressing.
            lines.append(f"外部驱动：{urgency_label(eg.urgency)} {eg.text}")
        lines.append("")

        # 3) 【供我参考的】 soft references = relations / memories / insights / ambient signals /
        # messages (inform judgment, don't limit options). Discrete items as lists.
        # Recalled memories get a relative-recency prefix (event kind): durations via
        # seconds_per_step, day boundaries from the clock phase.
        _now = spatial.current_step
        _sps = self._seconds_per_step
        _day_start = self._world_start_second_of_day
        lines.append("【供我参考的】（帮我判断，但不限定我能做什么）")
        lines.append(describe_relations(awareness.relevant_relations))
        # Declare relations with describe_relations' own rendering: a second rendering would drop
        # gender and add float noise, while the point is to declare exactly what it saw.
        facts.add("关系", render_relation_lines(
            awareness.relevant_relations, limit=len(awareness.relevant_relations)))
        _factual = render_memory_lines(
            awareness.factual_memories, now_step=_now, seconds_per_step=_sps, world_start_second_of_day=_day_start)
        _experiential = render_memory_lines(
            awareness.experiential_memories, now_step=_now, seconds_per_step=_sps, world_start_second_of_day=_day_start)
        facts.add("客观经历", _factual).add("主观理解", _experiential)
        lines.append(f"我近来的经历（客观发生；{MEMORY_ORDER_HINT}）：\n{_bullet_block(_factual)}")
        lines.append(f"我近来的经历（我当前的主观理解与感受；{MEMORY_ORDER_HINT}）：\n{_bullet_block(_experiential)}")
        if awareness.recent_foiled_attempts:
            # Foiled attempts are a transient "that beat didn't land" reminder, not memory (the
            # world didn't change). Same MEMORY_ORDER_HINT contract as the memory blocks: the list
            # ascends by step, so the LLM can tell which failed just now.
            facts.add("没能做成的事", awareness.recent_foiled_attempts)
            lines.append(
                f"我近来没能做成的事（尝试做过但是没有做成，世界并未因此改变；对于这类事情，如果重复多次（3次以及3次以上）均失败了，一定要调整策略，不要再重试了。"
                f"同一件事试过不止一次的会注明次数；{MEMORY_ORDER_HINT}）：\n"
                + "\n".join(f"- {t}" for t in awareness.recent_foiled_attempts)
            )
        if awareness.insights:
            facts.add("已形成的判断", render_memory_lines(
                awareness.insights, now_step=_now, seconds_per_step=_sps, world_start_second_of_day=_day_start))
            lines.append(f"我已经形成的判断：\n{_insights_with_sources(awareness.insights, awareness.insight_sources, now_step=_now, seconds_per_step=_sps, world_start_second_of_day=_day_start)}")
        if awareness.period_summaries:
            _periods = render_memory_lines(
                awareness.period_summaries, now_step=_now, seconds_per_step=_sps, world_start_second_of_day=_day_start)
            facts.add("那段时期的印象", _periods)
            lines.append(f"那段时期给我的整体印象：\n{_bullet_block(_periods)}")
        _render_perceived_signals(packet, lines, facts)
        lines.append("")

        # 4) 【我所处的现实】 hard constraints = bottom lines + bindable options (the only place I
        # can act). #N indices sit near the output (no opaque-id hallucination).
        lines.append("【我所处的现实】（我只能在这里头选择行动类型——没列出的，我此刻够不着）")
        # Condition goes first in this section (§3 strong position): it is the hardest constraint
        # on what I can do right now and reframes any list read before it. Deliberately not in
        # 【我是谁】 — that's persona (how I think and weigh); mixed in, "hands tied behind my
        # back" would read like a personality trait.
        _self_condition = condition_line(
            personality.state.condition,
            voice=SituationVoice.FIRST, now_step=_now, seconds_per_step=_sps, lead="",
        )
        if _self_condition:
            lines.append(_self_condition)
            facts.add("我的处境", _self_condition)
        # Vitality sits with condition: without it, someone near exhaustion keeps acting until
        # vitality hits zero.
        _self_vitality = vitality_line(
            personality.state.vitality, voice=SituationVoice.FIRST,
            lead="", omit_when_full=True,
        )
        if _self_vitality:
            lines.append(_self_vitality)
            facts.add("我的生命值", _self_vitality)
        if personality.soul.hard_constraints:
            lines.append("我绝不逾越的底线：")
            for constraint in personality.soul.hard_constraints:
                lines.append(f"  - {constraint}")
        _render_candidate_lists(personality, packet, lines, facts)
        lines.append("")

        # Exclude only types that are structurally impossible (empty target set); otherwise the LLM
        # picks from an empty list anyway. Omit the block when nothing is restricted. SEND_MESSAGE
        # is never excluded: directed messages reach the absent and announcements address whoever
        # is here; parsing enforces one channel (see _bind_send).
        present_ids = spatial.visible_agent_ids
        # "Anyone to lay hands on" ≠ "anyone to talk to": no-cognition people can't be talked to
        # but can be stopped or held (``physical_npc_index``). present_ids alone would rule out
        # PHYSICAL when only a runner is here — exactly when you'd want to stop him.
        touchable = bool(present_ids) or bool(spatial.visible_npcs)
        restrictions: List[str] = []
        if not present_ids:
            talk_out = "无人可当面交谈：不可选 TALK。"
            restrictions.append(
                talk_out + "此处只有可接受任务指派的人，动手仍可以落到他们身上（physical_npc_index）"
                "——但动手是拦住、按住、夺他手里的东西，**不是指派任务**：按住他并不会让他替我执行任务。"
                if spatial.visible_npcs
                else talk_out + "COVERT / PHYSICAL 也不能以人为对象。"
            )
        if personality.state.condition is not None and personality.state.condition.confined:
            restrictions.append(_REJECTION_NOTES["move_while_confined"] + "。")
        elif not spatial.reachable_locations:
            restrictions.append("无处可前往：不可选 MOVE。")
        if not spatial.visible_entities and not touchable:
            restrictions.append("眼前没有任何东西、也无人在场：不可选 PHYSICAL。")
        # Busy or restrained runners are excluded here, not just marked: senders pick them anyway
        # despite the busy mark, and this hard-rule block is where the model excludes options
        # first. Must agree with ``ErrandExecutor.start`` (rejects on busy and condition). They stay
        # on the list (they are here); each line's marks say why (``render_npc``).
        free_npcs = [
            nid for nid, seen in spatial.visible_npcs.items()
            if not seen.busy and not seen.condition
        ]
        if not spatial.visible_npcs:
            restrictions.append("此处没有可接受任务指派的人：不可选 ERRAND。")
        elif not free_npcs:
            restrictions.append(
                "此处可接受任务指派的人都正在执行任务或行动受限，此刻不能接受新任务：不可选 ERRAND。"
                "**别改用发送消息去联系他** —— 他不在「我能触及的人」名单上，消息到不了他；"
                "硬填他的序号，这一动就作废。要么等他回来，要么我自己去找他。"
            )
        # Cooldown (agent.action_cooldown): said as the character's own sense that this way has run
        # dry, never as a mechanism. Listed by the menu's own label so it can't name another type.
        for action_type in sorted(held_back, key=lambda t: t.value):
            label = action_type.value.upper()
            restrictions.append(
                f"这阵子我接连选了好几回 {label}，同样的路子再走也难有新进展：此刻不可选 {label}，换一种做法往前推进。"
            )
        if restrictions:
            lines.append("【此刻够不着的行动】（硬规则：先据此排除，再在剩下的里挑；若都够不着，就 act:false 什么都不做）")
            for r in restrictions:
                lines.append(f"  - {r}")
            lines.append("")

        # 【我能做的】 candidate actions — volatile per beat, so they stay in the user message
        # (§3: bulk fillable context in the middle).
        lines.append("【我能做的】")
        for index, candidate in enumerate(candidates):
            lines.append(_format_candidate_line(index, candidate))
        lines.append("")

        # The user message ends with a one-line output reminder near the generation point (§3);
        # the full schema is in the system prefix.
        lines.append("我依上面说定的规矩与 JSON 格式，说出这一拍的选择，只输出 JSON、不写任何多余内容。")

        # Prefix cache: role, task, constraints and the full schema go in the system message,
        # byte-identical across beats (step_hint is a per-world constant); per-beat content goes
        # in the user message.
        #
        # The two time rules aren't duplicates: ABSOLUTE_TIME_RULE covers writing (a future time
        # needs a date); the earlier rule covers reading — choosing on an assumed hour writes no
        # time, so the write rule can't catch it. Keep the read rule before the write rule.
        step_hint = self._step_duration_hint()
        system = f"""你此刻完全代入一个角色，以第一人称「我」思考、权衡、抉择。以下是我做这件事时一贯遵守的规矩和说话的格式——它们不随处境改变。

【我要做的】
- 此刻我要为接下来定一件事：从【我能做的】里挑出**恰好一个**最该做的行动，作为我推进需求与目标的下一步；这一动若指向外部的人 / 地点 / 物，就把它落到具体对象上，若只关乎我自己，就没有对象可落。
- 时间每推进一步是{step_hint}。我先看清这一步有多长，再定这一段里要做什么、做多久：这件事的分量要配得上这段时长——一件持续做下去的事，或围绕同一目的接连做的几件事，而不是只做片刻就停下；要好几步才做得完的事，就一直做下去。单次做完和持续做下去都说得通时，我选持续做下去。只有本来就短促的当机立断之举（出手夺物、当场喝止等等），照它本来的长短，不硬撑满。
- 选之前我先逐条看清【我能做的】里每个选项的**说明**——别只看类型名，要按它实际能做什么来挑那个真正贴合我此刻需求和目标的（比如对方在不在场、是同步当面还是异步发送消息、是改变状态还是只是观察等等）。
- 动手前我先把【我所处的现实】里那几份带 #序号 的名单看清楚——“我能触及的人”有谁(标了在场/不在场)、“可前往”何处、“眼前的东西”有哪些、哪些在我手上；我要落到的对象，必须用对应名单里的 #序号来指认，名单上没有的，我此刻就够不着、绝不凭空写一个名字或编号。
- 选择地点，物品，人物时可以先理解它们的描述并做出合理的选择。如果没有合理的选择，宁愿不选也不要乱选。

【我被约束的】
- 我选择的行动类型、对象和任务参数，必须与 action_description、expected_outcome 表达同一件事，参数值以描述为准。
- 我想说话/动手的人、想去的地方、想用的东西，只能从【我所处的现实】里带#序号的名单里挑，用序号指认——没列出的，我此刻够不着。
- “我可前往”的每一处都是一大片地方，里头还有许多具体的去处。我想去的地方若不在名单上，多半就落在某一处里头——我照各处的说明判断它最可能在哪一处（我此刻所在之地也算一处），就去那一处；若那一处正是我此刻所在之地，我已身在其中，不必移动；若我心里本没有非去不可的地方，就不必硬挑一个。
- 交谈/暗中探查/动手（TALK/COVERT/PHYSICAL-对人）只能挑“我能触及的人”里标(在场)的；只有发送消息（SEND_MESSAGE）可以发给标(不在场)的人。
- 动手（PHYSICAL）必须指认出下手的对象，且**只指认一个**：对“我能触及的人”里的人就填 physical_person_index，对“此处可接受任务指派的人”里的人就填 physical_npc_index（两份名单的序号连着数，人在哪份名单上就填哪一栏），对物就填 physical_entity_index，名单外的抽象之物才自填 item_name——四者填其一，一个都不填等于没动手，这一拍就白费了。
- 唯一的例外是「把我手上的东西交出去」：这一动受动的仍是那样东西（照填 physical_entity_index），只是另可填 physical_recipient_index 指认我要交给谁——他必须是“我能触及的人”里标(在场)的。我只是把东西放下、不交给谁，就不填它。交得出去的只有“我手上的东西”那一组里的；不在我手上的，得先拿到手。比如某样东西就搁在我身边，这一拍先把它拿起来，交给某人是下一拍的事。
- 指派任务（ERRAND）时我交代他的话——去看什么、看完回来报我、别惊动人——写进 action_description，绝不写进传话任务的 message：那一栏他会一字不改说出口，我的交代一旦写进去，就等于我自己把此行的目的喊了出来。
- 如果要进行的行动涉及到人，行动一定要与下面「相关人物的关系」中描述的关系符合常识，除非有特殊情况。
- 不要脱离我此刻的需求与目标空转，也别被与我无关的事带跑。
- 不要重复我刚刚做完的事，也不要再做结果已经明确、再做也不会有新结果的事（不论好坏，比如对方已明确拒绝），要往前推进。
{CLOSED_WORLD_FACT_RULE_FIRST_PERSON}
- 我不臆造我没感知到的人、事、动向。同时，注意区分已经发生，正在发生，将要发生的客观事实，不能混为一谈，比如“我要去超市”，“我正在去超市的路上”，“我已经到了超市”，这三个是不一样的客观事实。
- 在行动前，需要先判断该事之前是不是做过，如果做过现在又重复做，需要先清楚为什么要重复做。宁可什么都不做也不要做一些无意义的重复的事情。
- 行动前需要分析清楚此刻的自身处境，做出的行动选择需要符合常理，比如我正在被别人攻击，行动选择却是我现在要偷偷观察别人怎么打我，这是明显的不符合常理的。
- 如果近期经历连续的行动失败或事情反复做但没有取得实质进展时，可以考虑换一种行动方式，不要过于一直执着于一种行动方式。比如如果交谈持续失败，可以采用物理方式等等。改变策略的建议：换行动方式，换地点，换目标等等。
- 选person_indices的时候要注意谁会知道什么：SEND_MESSAGE的收件人会读到message_content；TALK的对象和旁听的人会知道talk_topic。不想让谁知道的，就别选他、也别写进去，否则会造成信息泄漏，比如我现在想与A讨论关于B的坏事，那person_indices应该选择是A，而不是B。
- 只传一句话就用 SEND_MESSAGE：一拍即达、不占人手、对方在哪儿都收得到。指派任务值得占用一个人，是因为它能做 SEND_MESSAGE 做不到的事——把东西送到某人手上、把那边的情形看回来。只为传一句话就指派任务，是白费一个人和一个来回；而要打听消息、要人回答我、要说服或引开谁，指派任务办不到，他只会走到、说出、看见。
- 行动前我先认准此刻是什么时候（下面会说明此刻是何年何月何日、几时）：当前时刻决定这一行动合不合时宜。如果出现时间错乱，需要先思考为什么会出现时间错乱，同时也会有可能付出必要的行动。
- 对于人的生死我要特别关注，如果出现死者复现的情况，我需要分析是什么原因，比如某人之前已经死亡了，但是现在又感知到他在场，这个我需要特别关注，如果有必要可以做出相应的行动。
- 在此处无事可做或陷入僵局时，换个地方也是一个选择：所在之处不同，能看到、听到的也不同。
- 我综合所有信息后，如果存在明显的事实性冲突，我必须要思考为什么会有这样的冲突，同时也会有可能付出必要的行动。
- 如果行动中涉及到人，先确认“我能触及的人”有没有这个人，如果没有，则不要选择该行动，除非有特殊情况。
- 我接下来只做一件事：从【我能做的】里选一个。

【说明】
相关人物的关系各栏的含义：{relation_legend()}

【输出】
我用严格 JSON 说出我的选择，不写任何多余内容。字段按我心里成形的先后排列，我就照这个次序往下写：
先在 inner_monologue 里把此刻的思考和权衡想清楚 → 决定这一拍要不要出手(act) → 挑定行动类型(selected_index)
→ **这一动若指向外部对象，从名单里指认它(序号)** → 按这一步的时长定下这件事做多久(estimated_hours)
→ 对象和时长都已定死（或这一动本就无对象可指认），我再写出我要做什么、要说什么。
只要 act=true，action_description 就**必须**写：它是这一动唯一的实质内容——哪怕这一动只关乎我自己、没有任何对象可指认，也照样要写清我此刻在做什么。
{{
  "inner_monologue": "<第一人称，接下来这段时间（{step_hint}）里我打算怎么过：我此刻心里是怎么思考的、怎么权衡的、为什么倾向某个选择，20-60字（先想，再据此定 act 与下面的 selected_index）>",
  "act": <true=我要行动；false=我通盘想过，此刻确实没有任何值得行动的事（比如没有该回应的、该推进的等等），于是什么都不做——这是正当选择，不为填满这一拍硬编一个行动，也不用它逃避该面对的抉择。填 false 时，下面 selected_index 及其余字段一律省略>,
  "selected_index": <仅当 act=true：我选的行动，【我能做的】里 0 到 N 的整数>,
  "person_indices": <最多10个整数，序号取自"我能触及的人"(1起)。SEND_MESSAGE 可填**多个**序号群发给指定多人；TALK 只填一个(多填只取第一个)，TALK 只能选标(在场)。SEND_MESSAGE 可选(不在场)的>,
  "message_announce": <仅当 SEND_MESSAGE 且我不指名任何人、就是要向我此刻所在地的众人发送通知：填 true，同时 person_indices 留空。定向发送消息给指定的人则省略此字段。**SEND_MESSAGE 这两条通道必须走一条**：既没填 person_indices、又没写 true，这一行动就作废了——我要找的人若不在"我能触及的人"名单上，那就是此刻传不到他，我该改做别的，而不是把话说给空气听>,
  "destination_index": <若我选 MOVE，填"我可前往"里的序号(1起)，不过如果没有合理的地点，也可以省略，不要乱填；否则省略>,
  "move_carry_indices": <最多10个整数，仅当我选 MOVE 且要把人强行一并带走：填"我能触及的人"里那些标(在场)者的序号(1起)；我独自走，或没有非带不可的人，就省略此字段>,
  "physical_person_index": <若我选 PHYSICAL 且要**对"我能触及的人"里的人**动手：填其中某个标(在场)者的序号(1起)；对此处可接受任务指派的人动手改填 physical_npc_index，其他情况则省略>,
  "physical_npc_index": <若我选 PHYSICAL 且要对**此处可接受任务指派的人**动手(拦下、按住、夺他手里的东西)：填"此处可接受任务指派的人"里他的序号；否则省略>,
  "physical_entity_index": <若我选 PHYSICAL 且要**对物**动手：填"眼前的东西"里那样东西的序号(1起)；对人动手则省略>,
  "physical_recipient_index": <仅当我这一动是把"我手上的东西"里的一件交到某人手上：填"我能触及的人"里某个标(在场)者的序号(1起)；只是把东西放下、或这一动与交付无关，一律省略>,
  "item_name": "<仅当 PHYSICAL 的目标不在上面两份名单里(抽象之物，如'门'、'地面')才自填名称，≤10字；能用序号就别用它；非 PHYSICAL 省略>",
  "errand_npc_index": <若我选 ERRAND：填"此处可接受任务指派的人"里那个人的序号；否则省略。**必填**——这一动就是向他指派任务，没有执行任务的人就不成立>,
  "errand_destination_index": <若我选 ERRAND：填"我可前往"里他要去的那个地方的序号(1起)；否则省略。**必填**——不去别处的任务不成立，那种事我自己伸手就够得到>,
  "errand_tasks": {self._errand_tasks_format()},
  "estimated_hours": <数字，单位小时，可带小数；这件事要做多久（完成它的时长，或持续做它的时长）。照上面说的，先看这一步是{step_hint}：持续做下去的事一般占满一步或几步，取一步时长的倍数即可；本来就短促的举动照实写，不足一步按一步算。时长要合乎常理、和这件事本身相称，比如睡一觉一般是几个小时，不会是两天两夜。MOVE 由距离自动决定，填 1 即可；若选 REST，休息时长看两头——身体亏空越深(越接近垮掉)越要久，手头待办越多/越急则越短(只够缓口气)，在两者间权衡取值。>,
  "action_description": "<**act=true 时必填，任何行动都不可省**。第一人称，写我打算做什么，内容要具体完整、配得上上面定下的时长：若上面指认了对象，就落到那个人 / 地点 / 物上；若这一动只关乎我自己(无对象可指认)，就直接写我此刻要做的事。描述具体清晰，简洁明了，15-40字>",
  "talk_topic": "<仅当 TALK：我找对方谈的来意，谈话一开始对方和旁听的人就都知道；用第三人称，比如“A找B谈关于某某事”，而不是“我要找B谈某某事”；不想让他们事先知道我的来意，就省略此字段。≤30字>",
  "message_content": "<仅当 SEND_MESSAGE：我此刻要对**上面 person_indices 指认的那些收件人**(或在场众人)传达的**原话**，第一人称直接对其说，像真的在对他们传话——不是对我自己动作的描述，也不要以第三人称提到对方；20-60字。SEND_MESSAGE 必填：没有原话，这一动就作废。其他行动一律省略此字段>",
  "anonymous": <仅当 SEND_MESSAGE：我要不要隐藏自己的名字，让收到的人不知道这话是我发的；true 为匿名，false 为实名。匿名只管收到的人知不知道是我，跟这话有多机密、多要紧无关：定向消息旁人本来就看不到。比如跟信得过的人说悄悄话、说秘密，一般情况下实名就够了；广播时在场的人都听得到内容，匿名也只是让他们不知道是谁说的。只有我确实不想让收到的人知道是我（比如给不信我的人发送句假话，误导的话，而且不想让他知道是我发的），才填 true。>,
  "expected_outcome": "<我期望这一步带来什么，10-30字>",
  "urgency": <"low"|"normal"|"high"|"critical"，仅 SEND_MESSAGE 有效；照我上面写下的原话有多急来定，对方据此判断是否中断手头事>
}}
（urgency 取值含义：{URGENCY_SCALE_DESCRIPTION}）

定这一拍做什么、落笔写上面那几栏之前，还有两条：
- 上面若列了「截止时间已经到的事」，一般就先响应它——那是我自己定下时间的事、眼下已经该做的。
  要是这一拍我另有更该做的而把它放着，我心里得清楚为什么。
{ABSOLUTE_TIME_RULE_FIRST_PERSON}"""
        return system, "\n".join(lines), facts

    # ------------------------------------------------------------------
    # LLM response parsing
    # ------------------------------------------------------------------

    def _parse_llm_selection(
        self,
        content: "str | dict",
        candidates: Sequence[ActionCandidate],
        packet: PerceptionPacket | None = None,
        *,
        held_back: frozenset[ActionType] = frozenset(),
    ) -> LLMSelection | None:
        return self._parse_selection(content, candidates, packet, held_back=held_back)[0]

    def _parse_selection(
        self,
        content: "str | dict",
        candidates: Sequence[ActionCandidate],
        packet: PerceptionPacket | None = None,
        *,
        held_back: frozenset[ActionType] = frozenset(),
        confined: bool = False,
    ) -> tuple[LLMSelection | None, str]:
        """The selection, and why it was rejected ("" when it wasn't, or no reason was given)."""
        # Accepts a parsed dict (from _llm_select) or a raw string (tests pass JSON text directly).
        payload = content if isinstance(content, dict) else extract_json_object(content)
        if not isinstance(payload, dict):
            return _reject("no_json_object"), "no_json_object"
        payload = _with_estimated_steps(payload, self._seconds_per_step)
        raw_index = payload.get("selected_index")
        if not isinstance(raw_index, int) or isinstance(raw_index, bool):
            return _reject("missing_selected_index"), "missing_selected_index"
        if not 0 <= raw_index < len(candidates):
            return _reject("selected_index_out_of_range"), "selected_index_out_of_range"
        chosen = candidates[raw_index]
        if confined and chosen.action_type is ActionType.MOVE:
            return _reject("move_while_confined"), "move_while_confined"
        if chosen.action_type in held_back:
            return _reject("action_type_cooling_down"), "action_type_cooling_down"
        applicable = _action_fields(chosen.action_type) | _DECISION_FIELDS
        payload = {key: value for key, value in payload.items() if key in applicable}
        slots = _slots_for(payload, packet, self._all_live_entities)
        selection = _select(payload, chosen.action_type, slots)
        rejection = slots.rejections[-1] if selection is None and slots.rejections else ""
        return selection, rejection


# ----------------------------------------------------------------------
# Module-level helpers
# ----------------------------------------------------------------------


def _bullet_block(items: Sequence[str]) -> str:
    """Render as a bullet list; an empty set gives "无".

    Callers pass lines from ``render_memory_lines`` (oldest first, matching MEMORY_ORDER_HINT); the
    same lines go into ``given_facts``, so the audit sees exactly what the agent read.
    """
    return "\n".join(f"- {t}" for t in items) if items else "无"


def _insights_with_sources(
    insights: Sequence[Memory],
    insight_sources: dict[str, Sequence[Memory]] | None,
    *,
    now_step: int,
    seconds_per_step: int,
    world_start_second_of_day: int = 0,
) -> str:
    """Render insights one per line, citing source memories as "依据": the LLM sees a belief the
    agent induced (not a single experience) and can trace, confirm or doubt it.
    """
    if not insights:
        return "无"
    insight_sources = insight_sources or {}
    rendered: list[str] = []
    # Same oldest-first contract as the experience lists (order_memories_chrono).
    for insight in order_memories_chrono(insights):
        line = f"- {render_memory(insight, now_step=now_step, seconds_per_step=seconds_per_step, world_start_second_of_day=world_start_second_of_day)}"
        sources = insight_sources.get(insight.id, [])
        if sources:
            # Sources are oldest-first too. Don't truncate them: they are length-capped by their own
            # prompt, and a cut sentence is indistinguishable from a badly written one. Size is
            # bounded by count (_compose_retrieval_result takes sources[:3]).
            snippets = "；".join(s.stored_content for s in order_memories_chrono(sources))
            line += f"（依据：{snippets}）"
        rendered.append(line)
    return "\n".join(rendered)


def _message_roster(packet: PerceptionPacket) -> List[tuple[str, PerceivedIdentity]]:
    """People reachable by SEND_MESSAGE as (id, referent): present + message senders + known
    relations, deduplicated in order; absent people included (unlike TALK/COVERT).

    One source for both the prompt list and IndexedRef parsing, so indices line up. Gender comes
    with the name because the text I write about them carries pronouns; without it the model
    guesses and the guess gets embedded (see core.prompts.person_referent).
    """
    spatial = packet.spatial
    awareness = packet.internal_context
    out: List[tuple[str, PerceivedIdentity]] = []
    seen: set[str] = set()

    def _add(aid: str, name: str, gender: str) -> None:
        if aid and aid not in seen:
            seen.add(aid)
            # Roster names go into the prompt (narrative layer); unknown falls back to "某人",
            # never a bare id.
            out.append((aid, PerceivedIdentity(name=name or "某人", gender=gender)))

    for aid in spatial.visible_agent_ids:
        who = (p.identity if (p := spatial.visible_agents.get(aid)) else None)
        _add(aid, who.name if who else "", who.gender if who else "")
    # A sender's gender can only come from earlier perception, already carried into
    # relevant_relations via the relation channel (to_gender). Dedup keeps the first entry, so if
    # the same person also appears in relations below, look the gender up here first.
    rel_gender = {
        getattr(r, "target_agent_id", ""): getattr(r, "target_agent_gender", "")
        for r in (getattr(awareness, "relevant_relations", []) or [])
    }
    for msg in packet.inbox:
        # Skip senders without cognition: a runner's report is a Message too, but on this list it
        # only yields an undeliverable letter (``deliver_for_agents`` only has inboxes for agents).
        # ``sender_is_agent`` works even for a body never seen before.
        if msg.anonymous or not msg.sender_is_agent:
            continue
        _add(msg.sender_id, msg.sender_name or "", rel_gender.get(msg.sender_id, ""))
    for rel in getattr(awareness, "relevant_relations", []) or []:
        # The dead aren't contactable — no messages to corpses (they remain only in the relations
        # block, marked "（已死亡）", as remembered bonds).
        if getattr(rel, "deceased", False):
            continue
        _add(
            getattr(rel, "target_agent_id", ""),
            getattr(rel, "target_agent_name", ""),
            getattr(rel, "target_agent_gender", ""),
        )
    return out


def _render_perceived_signals(packet: PerceptionPacket, lines: List[str], facts: GivenFacts) -> None:
    """What reached the character this step, one block per perception channel (public goings-on
    / broadcast / direct message), in the character's voice; an empty channel drops its block.
    Shared by the decision prompt and the intent reading prompt."""
    if packet.spatial.ambient_events:  # location-level public events / action outcomes
        lines.append("我注意到（周围的动静）：")
        lines.extend(f"- {ev.content}" for ev in packet.spatial.ambient_events[:SIGNAL_CAPS["ambient"]])
        facts.add("周围的动静", [ev.content for ev in packet.spatial.ambient_events[:SIGNAL_CAPS["ambient"]]])
    if packet.broadcasts:
        # One block may mix world-wide and local broadcasts, so each line carries its own tag.
        # broadcast_type stays out: a code-layer category (its only value, WORLD_EVENT,
        # carries no information); rendering it into first-person text would leak across layers.
        heard = [
            f"{broadcast_tag(b.location_scope)}：{b.content}"
            for b in packet.broadcasts[:SIGNAL_CAPS["broadcast"]]
        ]
        lines.append("我听到的广播：")
        facts.add("广播", heard)
        lines.extend(f"- {line}" for line in heard)
    if packet.inbox:
        lines.append("有人捎话给我：")
        lines.extend(
            f"- {msg.sender_name}：{msg.content}"
            for msg in packet.inbox[:SIGNAL_CAPS["inbox"]]
        )
        facts.add("有人捎话", [
            f"{msg.sender_name}：{msg.content}"
            for msg in packet.inbox[:SIGNAL_CAPS["inbox"]]
        ])


def _render_candidate_lists(
    personality: PersonalityLayer, packet: PerceptionPacket, lines: List[str], facts: GivenFacts,
) -> None:
    """The #N lists a decision binds its targets against (``candidate_lists`` order), in the
    character's voice. Shared by the decision prompt and the intent reading prompt."""
    spatial = packet.spatial
    # One person roster (present + reachable absent), numbering shared by person_indices and
    # physical_person_index. Marked "在场" / "不在场": TALK and PHYSICAL-on-a-person may only
    # pick present people; only SEND_MESSAGE may target absent ones. (COVERT doesn't bind
    # from this list — its object lives in action_description.)
    lists = candidate_lists(packet)
    roster = lists.roster
    if roster:
        lines.append(f"我能触及的人（默认都是有生命值的人，除非明确标识{DECEASED_MARK}）：")
        for idx, (aid, who) in enumerate(roster, 1):
            here = "在场" if aid in spatial.visible_agent_ids else "不在场"
            # Arrival and condition share the parentheses with gender and presence
            # (person_referent's marks). Only present people carry them: for the absent they
            # could only be a belief in memory, not a live field (information asymmetry).
            p = spatial.visible_agents.get(aid)
            referent = person_referent(
                who.name, who.gender, here,
                p.arrival if p else "", p.condition if p else "",
            )
            lines.append(f"  #{idx} {referent}")
            # The roster isn't just the hard frame to pick from; it is itself fact: who exists,
            # who is here, who isn't. Undeclared, the judge can't catch an invented person or
            # see that he's seeking someone absent.
            facts.add("我能触及的人", referent)
    else:
        lines.append("我能触及的人：无")
        facts.add("我能触及的人", "无")
    if spatial.visible_npcs:
        # One list for both "who else is here" and "whom I can send" (two would print the same
        # people twice). Only people here can be sent. The header must say busy people can't
        # be sent but can be stopped: errands exclude them, while stopping a runner only makes
        # sense while he's busy.
        lines.append(
            "此处可接受任务指派的人（按指定内容执行任务，不自行变更任务，也不会拒绝任务："
            "空闲且行动未受限制时，我可以向其指派任务；正在执行任务或行动受限时，不能接受新任务，"
            "但仍可成为动手的对象。**他们不在上面「我能触及的人」名单里** —— "
            "跟他们打交道只有指派任务(ERRAND)或动手(PHYSICAL)这两条路，SEND_MESSAGE, TALK等其他行动不能选这个名单的人；"
            "序号接着上面的名单往下数）："
        )
        for idx, npc_id in enumerate(spatial.visible_npc_ids, lists.npc_start):
            rendered = render_npc(spatial.visible_npcs[npc_id], index=idx)
            lines.append(f"  {rendered}")
            facts.add("此处可接受任务指派的人", rendered.split(" ", 1)[-1])
    if spatial.reachable_locations:
        # Reachable = every location reachable by shortest path (not just adjacent), with travel
        # time so distance can be weighed.
        lines.append("我可前往（含需赶路的远处）：")
        for idx, rl in enumerate(spatial.reachable_locations, 1):
            name = rl.view.name or "某处"
            detail = "；".join(part for part in (rl.view.description, render_sub_places(rl.view)) if part)
            desc_part = f"：{detail}" if detail else ""
            dist = describe_seconds(rl.travel_seconds)
            lines.append(f"  #{idx} {name}（脚程{dist}）{desc_part}")
            facts.add("我可前往", f"{name}（脚程{dist}）")
    else:
        lines.append("我可前往：无处")
        facts.add("我可前往", "无处")
    if spatial.visible_entities:
        # One list, one set of indices (``physical_entity_index`` binds to visible_entities order),
        # shown in two groups: a single list marked only per entry gets misread, and something
        # lying beside me is taken as already in hand and handed over. Each entry keeps its own
        # index; perception orders my own things first, so the numbers still run in sequence.
        self_id = personality.soul.agent_id
        mine = [(i, e) for i, e in enumerate(spatial.visible_entities, 1) if e.holder_id == self_id]
        others = [(i, e) for i, e in enumerate(spatial.visible_entities, 1) if e.holder_id != self_id]
        lines.append("眼前的东西（两组的序号连着数）：")
        # Said even when empty: "无" here is what corrects a memory that thinks something is in hand.
        lines.append("  我手上的东西：" if mine else "  我手上的东西：无")
        for idx, e in mine:
            rendered = render_entity(e, owner_name="我", content=e.content, held_by_viewer=True)
            lines.append(f"    #{idx} {rendered}")
            facts.add("我手上的东西", rendered)
        if others:
            # Perception leaves content empty both when there is none and when it isn't readable
            # (public content, a stele's, is listed), so the header has to say an entry without
            # content isn't proof of nothing.
            lines.append("  不在我手上的东西（放在此处，或在别人手上；没列出内容的不等于没有内容，要取到自己手上才看得到）：")
        for idx, e in others:
            rendered = render_entity(
                e, owner_name=_entity_owner_name(e, self_id=self_id, spatial=spatial),
                content=e.content)
            lines.append(f"    #{idx} {rendered}")
            facts.add("不在我手上的东西", rendered)
    else:
        # Say "nothing here" explicitly: omitted, the schema still asks for an entity index
        # from an unprinted list, so models fill physical_entity_index=1 and get rejected as
        # physical_without_target (assemble_scene_context treats "nobody here" the same way).
        lines.append("眼前的东西：无（我手上没有，此处没有，别人手上也没有）")
        facts.add("眼前的东西", "无（我手上没有，此处没有，别人手上也没有）")


class ActorTargetSlot(NamedTuple):
    """One target slot in both shapes: the actor's form names targets by id (``field``), the
    decision output indexes a list (``slot``). ``kind`` says which list, so the form is bound by
    the same binders and a review reads an actor's decision in the AI's slots."""

    field: str
    slot: str
    kind: str   # "person" | "place" | "npc" | "entity"; see _KIND_REFS


ACTOR_TARGET_SLOTS: tuple[ActorTargetSlot, ...] = (
    ActorTargetSlot("person_ids", "person_indices", "person"),
    ActorTargetSlot("move_carry_ids", "move_carry_indices", "person"),
    ActorTargetSlot("destination_id", "destination_index", "place"),
    ActorTargetSlot("physical_person_id", "physical_person_index", "person"),
    ActorTargetSlot("physical_npc_id", "physical_npc_index", "npc"),
    ActorTargetSlot("physical_entity_id", "physical_entity_index", "entity"),
    ActorTargetSlot("physical_recipient_id", "physical_recipient_index", "person"),
    ActorTargetSlot("errand_npc_id", "errand_npc_index", "npc"),
    ActorTargetSlot("errand_destination_id", "errand_destination_index", "place"),
)
_KIND_REFS: dict[str, Callable[[CandidateLists], IndexedRef]] = {
    "person": lambda c: IndexedRef(c.roster_ids),
    "place": lambda c: IndexedRef(c.reachable_ids),
    "npc": lambda c: IndexedRef(c.npc_ids, start=c.npc_start),
    "entity": lambda c: IndexedRef(c.entity_ids),
}
# Slots with no list: same meaning in both shapes, and only ``item_name`` is named differently.
_ACTOR_TEXT_SLOTS: tuple[tuple[str, str], ...] = (
    ("action_description", "action_description"),
    ("expected_outcome", "expected_outcome"),
    ("message_content", "message_content"),
    ("talk_topic", "talk_topic"),
    ("item_name", "item_name"),
)
_ACTOR_FLAG_SLOTS: tuple[str, ...] = ("message_announce", "anonymous")


def _actor_payload(action: ActorAction, lists: CandidateLists) -> dict:
    """The form as the decision slots. An id off its list is refused here: the character can't
    reach it, and an index can't name it."""
    payload: dict = {
        "estimated_steps": action.estimated_steps,
        "urgency": action.urgency.value,
    }
    for field_name, key in _ACTOR_TEXT_SLOTS:
        if text := getattr(action, field_name).strip():
            payload[key] = text
    for key in _ACTOR_FLAG_SLOTS:
        if getattr(action, key):
            payload[key] = True
    for field_name, key, kind in ACTOR_TARGET_SLOTS:
        value = getattr(action, field_name)
        if not value:
            continue
        ref = _KIND_REFS[kind](lists)
        wanted = list(value) if isinstance(value, tuple) else [value]
        try:
            indices = [ref.number(v) for v in wanted]
        except ValueError:
            raise ActorAnswerRejected(f"{field_name}_not_perceived") from None
        payload[key] = indices if isinstance(value, tuple) else indices[0]
    if action.errand_tasks:
        rows = []
        for task in action.errand_tasks:
            row: dict[str, str | int | bool] = {"type": task.type.value}
            for slot, value, kind in (
                ("person_index", task.person_id, "person"), ("item_index", task.item_id, "entity"),
            ):
                if value:
                    try:
                        row[slot] = _KIND_REFS[kind](lists).number(value)
                    except ValueError:
                        reason = "errand_person_unresolved" if kind == "person" else "errand_item_not_in_hand"
                        raise ActorAnswerRejected(reason) from None
            if task.fetch_item_name:
                row["fetch_item_name"] = task.fetch_item_name
            if task.message:
                row["message"] = task.message
            if task.announce:
                row["announce"] = True
            rows.append(row)
        payload["errand_tasks"] = rows
    return payload


# The decision fields a reading of an intent fills besides the action's own. No monologue: the
# character's mind is not the reader's to write.
_INTENT_DECISION_FIELDS: frozenset[str] = _DECISION_FIELDS - {"inner_monologue"}

# Fields a reading fills even when the operation is fixed; never shown as fixed.
_INTENT_FILLED_FIELDS: frozenset[str] = frozenset({"action_description", "estimated_steps", *_INTENT_DECISION_FIELDS})


def _fixed_intent_payload(packet: PerceptionPacket, intent: ActorIntent, base: ActorAction) -> dict:
    """The fixed part of an intent as the slots the reading must keep."""
    payload = _actor_payload(base, candidate_lists(packet))
    payload["selected_index"] = next(i for i, c in enumerate(_ACTION_SPACE) if c.action_type is base.action_type)
    if base.action_type is ActionType.SEND_MESSAGE:
        # The operation's placeholder names neither recipients nor words; a reading that writes
        # no description gets one from what it bound (``send_description``).
        payload.pop("action_description", None)
    if intent.parameters.anonymous is not None:
        payload["anonymous"] = base.anonymous
    return payload


def _actor_action_from_payload(payload: dict, lists: CandidateLists) -> ActorAction | None:
    """A model's slots as the actor's form. Indices off their list are left empty for the actor
    to fill, never guessed."""
    raw_index = payload.get("selected_index")
    if not isinstance(raw_index, int) or isinstance(raw_index, bool) or not 0 <= raw_index < len(_ACTION_SPACE):
        return None
    action_type = _ACTION_SPACE[raw_index].action_type
    applicable = _action_fields(action_type) | _INTENT_DECISION_FIELDS
    payload = {key: value for key, value in payload.items() if key in applicable}
    fields: dict = {"action_type": action_type}
    if action_type is ActionType.ERRAND:
        fields["errand_tasks"] = _errand_tasks_from_payload(
            payload.get("errand_tasks"), lists.roster_ids, lists.entity_ids,
        )
    for field_name, key in _ACTOR_TEXT_SLOTS:
        fields[field_name] = _text(payload, key)
    for key in _ACTOR_FLAG_SLOTS:
        fields[key] = payload.get(key) is True
    for field_name, key, kind in ACTOR_TARGET_SLOTS:
        ref = _KIND_REFS[kind](lists)
        raw = payload.get(key)
        if field_name.endswith("_ids"):
            indices = raw if isinstance(raw, list) else [raw] if isinstance(raw, int) else []
            fields[field_name] = tuple(ref.resolve(indices))
        else:
            resolved = ref.resolve([raw]) if raw is not None else []
            fields[field_name] = resolved[0] if resolved else None
    steps = payload.get("estimated_steps")
    fields["estimated_steps"] = steps if isinstance(steps, int) and not isinstance(steps, bool) and steps >= 1 else 1
    if action_type is ActionType.SEND_MESSAGE:
        fields["urgency"] = parse_urgency(payload.get("urgency"), default=Urgency.NORMAL)
    if action_type is ActionType.SEND_MESSAGE and not fields["action_description"] and fields["message_content"]:
        names = {aid: who.name for aid, who in lists.roster}
        fields["action_description"] = send_description(
            [names.get(aid, "") for aid in fields["person_ids"]],
            words=fields["message_content"], anonymous=fields["anonymous"],
        )
    try:
        return ActorAction(**fields)
    except ValueError:
        return None


def _constrained_actor_action_from_payload(
    payload: dict, fixed_payload: dict, lists: CandidateLists,
    intent: ActorIntent, base: ActorAction,
) -> ActorAction | None:
    from agent.actor_operations import check_actor_operation

    if "selected_index" in payload:
        selected = payload["selected_index"]
        if isinstance(selected, bool) or not isinstance(selected, int) or not 0 <= selected < len(_ACTION_SPACE):
            return None
        if selected != fixed_payload["selected_index"]:
            raise ActorAnswerRejected("operation_constraint_conflict")
    for key in ("message_content", "anonymous"):
        if key in fixed_payload and key in payload and payload[key] != fixed_payload[key]:
            raise ActorAnswerRejected("operation_constraint_conflict")
    payload = {**fixed_payload, **payload}
    action = _actor_action_from_payload(payload, lists)
    if action is None:
        return None
    check_actor_operation(action, base, intent)
    return action


def _own_item_ids(packet: PerceptionPacket) -> List[str]:
    """The things I'm holding: a membership set for the "in my hands" check, not an indexed list.

    ``item_index`` on a delivery counts against the printed entity list (``visible_entities``); a second
    numbering would make the displayed #3 and the parsed #3 different items. Only perception
    supplies this set; world-state validation cannot add things the character does not hold.
    """
    return [
        e.entity_id for e in packet.spatial.visible_entities
        if e.holder_id and e.holder_id == packet.agent_id
    ]


def _format_candidate_line(index: int, candidate: ActionCandidate) -> str:
    action_type = candidate.action_type
    return f"{index}. [{action_type.value.upper()}] {action_type.label}：{candidate.description}"
