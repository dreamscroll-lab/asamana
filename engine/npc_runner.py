"""Npc errand runner: how a body with no cognition carries an errand through step by step.

The runner follows the order deterministically. It observes the destination, carries out its tasks
in order, then returns to report. Item placement and the recipient's presence
can change during travel, so each handover is checked where it happens.
Don't add subjective adjudication here: NPCs carry out assigned instructions without cognition;
subjective choices belong to agents.

It is a runtime phase, not part of ErrandExecutor: that executor ends on the assignment tick,
while the trip takes several more (full argument in the ``engine.executors.errand`` docstring).

Scanning the whole (config-capped) table each step is intentional: a separate roster of active
errands would be a second source of truth, and missing a sync leaves someone who never wakes up.
"""

from __future__ import annotations

import uuid
from textwrap import indent
from typing import TYPE_CHECKING

from core.interfaces.action import EntityStateChange, ErrandOrder, ErrandTask, ErrandTaskType
from core.interfaces.directory import WorldDirectory
from core.interfaces.entity import ActiveErrand, takeable_item_ids_named
from core.interfaces.message import ERRAND_REPORT_SOURCE, Message
from core.interfaces.urgency import Urgency
from core.logging import get_logger
from core.prompts import SituationVoice, render_location, strip_end_punct
from engine.environment import IN_TRANSIT, UNPLACED
from engine.narration import scene_line
from engine.scene import SceneVisibility, assemble_scene_context, situation_for

if TYPE_CHECKING:
    from agent.agent import Agent
    from engine.environment import EnvironmentSystem
    from engine.message_system import MessageSystem
    from core.interfaces.entity import Npc

logger = get_logger(__name__)

#: Walking time covered per tick, in steps: twice an agent's pace, since an errand body only walks
#: while an agent's MOVE keeps living, can be interrupted and rethinks on arrival.
#: - At 1x the reply arrives later than going yourself, so the errand adds nothing.
#: - From 3x up it buys nothing but flattens the map: distance stops constraining who knows what,
#:   and the body spends too few ticks anywhere to be met or stopped.
#: No config key: this is world physics, not a deployment knob.
NPC_PACE = 2


class NpcRunner:
    """Advances every Npc's errand by one hop per step. Deterministic, no LLM."""

    def __init__(
        self,
        *,
        environment: "EnvironmentSystem",
        message_system: "MessageSystem",
        directory: WorldDirectory,
        world_id: str,
        seconds_per_step: int,
    ) -> None:
        self._environment = environment
        self._messages = message_system
        self._directory = directory
        self._world_id = world_id
        self._seconds_per_step = seconds_per_step

    async def advance(self, step: int, agents: "dict[str, Agent] | None" = None) -> None:
        """Move every errand on by one step. Expired conditions are cleared first, then it walks.

        ``agents`` is passed through to ``_look``: condition only lives on the live ``Agent``, and
        without it the report (written into the sender's memory) renders a bound person as free.
        """
        for npc in self._environment.all_npcs():
            # Only decides when; the condition slot belongs to ``EnvironmentSystem``.
            self._environment.expire_npc_condition(npc.npc_id, step)
            errand = npc.errand
            if errand is None:
                continue
            if npc.condition is not None:
                # Paused, not cancelled: once untied he carries on. Cancelling would turn one
                # interception into a permanent, unseen cancellation.
                continue
            try:
                await self._advance_one(npc, errand, step, agents)
            except Exception as exc:  # noqa: BLE001
                # Guard per slot (Rule 4).
                logger.warning(
                    "npc_errand_advance_failed",
                    extra={"npc_id": npc.npc_id, "step": step, "error": str(exc)},
                )

    async def _advance_one(
        self, npc: "Npc", errand: ActiveErrand, step: int,
        agents: "dict[str, Agent] | None" = None,
    ) -> None:
        """Advance one errand by one tick.

        Same-place invariant: whatever he accomplishes this tick happens where he stands when the
        tick ends (see ``engine.narration.SAME_PLACE_VERDICT_RULE``). Walking and acting share
        code here, so it is enforced here; broken, the observation channels place one tick a
        whole leg apart.

        Pacing: 1 tick for the order + T out + T back; the tick that reaches a leg's end does that
        leg's business and doesn't move again. The order tick is spent at the start so onlookers
        who just heard the order can still stop him.
        """
        if errand.assigned_step == step:
            return

        travel_target_id = errand.order.destination_id if errand.outbound else errand.origin_id
        here = self._environment.get_body_location(npc.npc_id)
        if here != travel_target_id:
            if not self._travel(npc, errand, here, travel_target_id, step):
                # Turn back and report; don't cancel silently: the sender remembers "I sent him",
                # and a wasted trip still needs a reply.
                where = self._environment.narrative_location_name(travel_target_id)
                travel_failure = f"到不了{where}。"
                if travel_failure not in errand.done:
                    errand.done += (travel_failure,)
                if not errand.outbound:
                    await self._finish(npc, errand, step)
                    return
                errand.outbound = False
                self._environment.note_npc_outcome(npc.npc_id, f"去不了{where}", ongoing=False)
                return
            here = self._environment.get_body_location(npc.npc_id)
            if here != travel_target_id:
                self._environment.note_npc_outcome(
                    npc.npc_id, self._on_the_way(errand), ongoing=True,
                )
                return

        if errand.outbound:
            # Look first, then act: otherwise the report describes "the thing I handed over" as
            # "I saw it there".
            if not errand.seen:
                errand.seen = self._look(npc, agents)
            await self._do_errand(npc, errand, step)
            errand.outbound = False
            return

        await self._finish(npc, errand, step)

    def _on_the_way(self, errand: ActiveErrand) -> str:
        """The line for travel ticks; the way back doesn't restate the purpose."""
        if not errand.outbound:
            return "正往回走"
        where = self._environment.narrative_location_name(errand.order.destination_id)
        return f"正往{where}去{self._intent(errand.order)}"

    def _intent(self, order: "ErrandOrder") -> str:
        """The purpose of the trip, without the words to be spoken or the names sought on the ground."""
        lines = []
        previous_person = ""
        for task in order.tasks:
            to = self._directory.agent_name(task.person_id) if task.person_id else ""
            if task.type is ErrandTaskType.DELIVER:
                what = self._directory.entity_name(task.item_id)
                lines.append(f"把{what}交给{to}" if to else f"把{what}送去")
            elif task.type is ErrandTaskType.FETCH:
                lines.append("找东西")
            elif task.type is ErrandTaskType.RELAY:
                if to and task.person_id == previous_person:
                    lines.append("带句话")
                else:
                    lines.append(f"给{to}带句话" if to else "当众传句话")
            else:
                lines.append(f"看看{to}在不在" if to else "来这里看看")
            previous_person = task.person_id
        return "，再".join(lines)

    # ------------------------------------------------------------------
    # One hop

    def _travel(
        self, npc: "Npc", errand: ActiveErrand, here: str, travel_target_id: str, step: int,
    ) -> bool:
        """Walk toward the target within this tick's pace budget; returns False if there's no way.

        Passing through emits no ambient: the channel has only 1-2 slots per step, and bodies
        running back and forth would crowd out what matters.

        It walks distance, not nodes: treating a hop as a step would run a body on different
        physics over the same graph. An unfinished edge keeps its remainder in ``leg_remaining``.

        The path is recomputed every step (cheap, cached), never stored: a stored path is a second
        source of truth that silently leads toward a phantom once the body is moved.
        """
        # Catches "never placed", not "halfway": halfway is leg_remaining while the body stays at
        # the place it left.
        if here in (IN_TRANSIT, UNPLACED):
            logger.warning(
                "npc_errand_no_ground",
                extra={"npc_id": npc.npc_id, "step": step, "at": here},
            )
            return False

        budget = NPC_PACE * self._seconds_per_step
        while budget > 0 and here != travel_target_id:
            path = self._environment.space.shortest_path(here, travel_target_id)
            if not path or len(path) < 2:
                logger.warning(
                    "npc_errand_no_path",
                    extra={"npc_id": npc.npc_id, "step": step, "from": here, "to": travel_target_id},
                )
                return False
            nxt = path[1]
            if errand.leg_remaining <= 0:
                errand.leg_remaining = self._environment.space.edge_seconds(here, nxt)
            spent = min(budget, errand.leg_remaining)
            budget -= spent
            errand.leg_remaining -= spent
            if errand.leg_remaining > 0:
                break                       # this edge isn't finished; he's still at here
            self._environment.move_body(body_id=npc.npc_id, location_id=nxt)
            here = nxt
        return True

    # ------------------------------------------------------------------
    # At the far end

    def _look(self, npc: "Npc", agents: "dict[str, Agent] | None" = None) -> str:
        """Gather what he sees: transmit, don't interpret.

        The text goes verbatim into the report. ``visibility=OWN_EYES`` + ``voice=THIRD``: an
        onlooker's voice, but only his own view.

        Bring both what's there and what just happened there: the latter is what moves things.
        Ambient comes via ``spatial_for`` (the one perception algorithm, with self-exclusion), not
        the environment's private buffer.
        """
        scene = assemble_scene_context(
            npc.npc_id, environment=self._environment, directory=self._directory,
            agents=agents, include_header=False, voice=SituationVoice.THIRD,
            visibility=SceneVisibility.OWN_EYES, with_ordinary_fixtures=False,
        ).text
        happenings = [
            ev.content
            for ev in self._environment.spatial_for(agent_id=npc.npc_id).ambient_events
            if ev.content
        ]
        situation = situation_for(self._environment, npc.npc_id)
        when = f"（{situation.time_label}）" if situation.time_label else ""
        lines = [
            f"- 地点：{render_location(situation.location_view)}",
            scene,
        ]
        if happenings:
            lines.append("- 当时发生的事：")
            lines.extend(f"  · {text}" for text in happenings)
        return f"到达时所见{when}：\n" + indent("\n".join(lines), "  ")

    async def _do_errand(self, npc: "Npc", errand: ActiveErrand, step: int) -> None:
        """Advance the cursor after each task. A failed publish retries only its own task."""
        here = self._environment.get_body_location(npc.npc_id)
        place = self._environment.narrative_location_name(here)
        observed: list[str] = []
        previous_person = ""
        while errand.next_task < len(errand.order.tasks):
            index = errand.next_task
            task = errand.order.tasks[index]
            to = self._directory.agent_name(task.person_id) if task.person_id else ""
            met = bool(task.person_id) and self._environment.get_body_location(task.person_id) == here
            if task.type is ErrandTaskType.DELIVER:
                report, deed = self._deliver(npc, errand, task, index, here, place, to, met)
            elif task.type is ErrandTaskType.FETCH:
                report, deed = self._fetch_item(npc, errand, task, index, here, place)
            elif task.type is ErrandTaskType.RELAY:
                report, deed = await self._relay(
                    npc, errand, task, step, here, place, to, met,
                    named=bool(to) and previous_person == task.person_id,
                )
            elif to:
                report = f"{to}在{place}。" if met else f"{to}不在{place}。"
                deed = f"看到{to}在这儿" if met else f"没见着{to}"
            else:
                report, deed = "", "看了一眼"
            if report:
                errand.done += (report,)
            errand.next_task += 1
            previous_person = task.person_id
            observed.append(deed)
            self._environment.note_npc_outcome(npc.npc_id, "，".join(observed), ongoing=False)

    def _deliver(
        self, npc: "Npc", errand: ActiveErrand, task: ErrandTask, index: int,
        here: str, place: str, to: str, met: bool,
    ) -> tuple[str, str]:
        item = self._environment.get_entity(task.item_id)
        name = (item.name if item is not None else "") or "某物"
        if item is None or item.owner_id != npc.npc_id:
            errand.return_pending.discard(index)
            return f"{name}没能带到。", f"没能把{name}带给{to}" if to else f"没能把{name}带来"
        if to and not met:
            return f"{to}不在{place}，{name}没能交出去。", f"没见着{to}，{name}没交出去"
        deed = f"把{name}交给了{to}" if to else f"把{name}放在了这儿"
        self._move_item(npc, task.item_id, here, owner=task.person_id or None, deed=deed)
        errand.return_pending.discard(index)
        report = f"{name}已交到{to}手上。" if to else f"{name}已放在{place}。"
        return report, deed

    async def _relay(
        self, npc: "Npc", errand: ActiveErrand, task: ErrandTask, step: int,
        here: str, place: str, to: str, met: bool, *, named: bool,
    ) -> tuple[str, str]:
        heard: list[str] = []
        if task.person_id and not met:
            return f"{to}不在{place}，话没能带到。", "话也没带到" if named else f"没见着{to}，话没带到"
        if not task.person_id:
            heard = [aid for aid in self._environment.agents_at(here) if aid != errand.requester_id]
            if not heard:
                return f"{place}此处无人，话没有人听见。", f"传了句话，但此处无人，没有人听见：{task.message}"
        await self._messages.publish(Message(
            id=str(uuid.uuid4()), world_id=self._world_id, sender_id=npc.npc_id,
            sender_name=npc.name or "某人", content=task.message,
            recipients=[task.person_id] if task.person_id else None,
            location_scope=None if task.person_id else here,
            deliver_step=step + 1, created_step=step, urgency=Urgency.NORMAL,
            sender_is_agent=False, doer_ids=(npc.npc_id, errand.requester_id),
            metadata={"source": "errand"},
        ))
        if task.person_id:
            deed = "又带了句话" if named else f"给{to}带了句话"
            return f"话已带到{to}：{task.message}", f"{deed}：{task.message}"
        listeners = "、".join(self._directory.agent_name(aid) for aid in heard)
        return f"话已在{place}当着{listeners}的面说了：{task.message}", f"当众传了句话：{task.message}"

    def _fetch_item(
        self, npc: "Npc", errand: ActiveErrand, task: ErrandTask, index: int, here: str, place: str,
    ) -> tuple[str, str]:
        wanted = task.fetch_item_name
        matches = takeable_item_ids_named(self._environment.all_live_entities(), wanted, here)
        if not matches:
            return f"我在{place}没在地上找到能拿走的{wanted}。", "在地上找了找，没有拿东西"
        if len(matches) > 1:
            return f"我在{place}见地上有几件都叫{wanted}，没能确定要拿哪一件。", "在几件东西前停了停，没有拿东西"
        (item_id,) = matches
        if item_id != task.item_id:
            return f"我在{place}没能找到交代我取回的那件{wanted}。", "在地上找了找，没有拿东西"
        deed = f"从地上拿起了{wanted}"
        self._move_item(npc, item_id, here, owner=npc.npc_id, deed=deed)
        errand.return_pending.add(index)
        return f"我在{place}{deed}。", deed

    def _move_item(
        self, npc: "Npc", item_id: str, here: str, *, owner: str | None, deed: str,
    ) -> None:
        place = self._environment.narrative_location_name(here)
        self._environment.change_entity_state(EntityStateChange(
            entity_id=item_id, owner_id=owner, location_id=here if owner is None else None,
            perception=scene_line(place, f"{npc.name or '某人'}{deed}。"),
        ), doer_id=npc.npc_id)

    # ------------------------------------------------------------------
    # Reporting back

    async def _finish(self, npc: "Npc", errand: ActiveErrand, step: int) -> None:
        here = self._environment.get_body_location(npc.npc_id)
        at_origin = here == errand.origin_id
        requester_here = at_origin and self._environment.get_body_location(errand.requester_id) == here
        requester = self._directory.agent_name(errand.requester_id)
        if not at_origin:
            origin = self._environment.narrative_location_name(errand.origin_id)
            line = f"回不去{origin}，就地报告了任务情况"
        elif requester_here:
            line = f"回来向{requester}报告了任务情况"
        else:
            line = "回到原地，报告了任务情况"

        deeds: list[str] = []
        for index in sorted(errand.return_pending):
            task = errand.order.tasks[index]
            item = self._environment.get_entity(task.item_id)
            if item is None or item.owner_id != npc.npc_id:
                name = task.fetch_item_name or self._directory.entity_name(task.item_id)
                deed = f"没能把{name}带回来"
            elif here in (IN_TRANSIT, UNPLACED):
                deed = f"没能把{item.name}带回去，东西还在手上"
            else:
                place = self._environment.narrative_location_name(here)
                deed = (
                    f"把{item.name}交给了{requester}" if requester_here
                    else f"把{item.name}放在了{place}的地上"
                )
                self._move_item(
                    npc, item.entity_id, here,
                    owner=errand.requester_id if requester_here else None, deed=deed,
                )
            # Publish can fail. Keep the physical result in the report across retries and restore.
            errand.done += (f"我{deed}。",)
            errand.return_pending.remove(index)
            deeds.append(deed)

        await self._report(npc, errand, step, at_origin=at_origin)
        self._environment.note_npc_outcome(npc.npc_id, "，".join([*deeds, line]), ongoing=False)
        self._environment.clear_errand(npc.npc_id)

    async def _report(self, npc: "Npc", errand: ActiveErrand, step: int, *, at_origin: bool) -> None:
        """Report what he saw and how the errand went to whoever sent him.

        The Message pipe's lossless transport enforces "transmit, don't interpret" in code.
        """
        errands_done = "\n".join(f" - {line}" for line in errand.done if line)
        where = self._environment.narrative_location_name(errand.order.destination_id)
        # The brief goes in the spoken line: memory keeps only that line, and a reply remembered
        # without its question can't be recalled by what was asked.
        brief = strip_end_punct(errand.order.brief)
        order = f"交代的是「{brief}」。" if brief else ""
        trip = f"我到了{where}" if errand.seen else f"我没能到{where}"
        back = "回到原地了" if at_origin else "没能回到原地"
        parts = [f"任务报告：{order}{trip}，{back}。"]
        if errands_done:
            parts.append(errands_done)
        # What he says stays true; the scene is a long snapshot, stale by next tick, that would
        # crowd memory if stored verbatim. The whole thing is sent; ``spoken`` marks the split so
        # downstream doesn't guess.
        spoken = "\n".join(parts)
        if errand.seen:
            parts.append(f" {errand.seen}")
        await self._messages.publish(Message(
            id=str(uuid.uuid4()),
            world_id=self._world_id,
            sender_id=npc.npc_id,
            sender_name=npc.name or "某人",
            content="\n".join(parts),
            recipients=[errand.requester_id],
            location_scope=None,
            deliver_step=step + 1,
            created_step=step,
            urgency=Urgency.NORMAL,
            sender_is_agent=False,
            metadata={"source": ERRAND_REPORT_SOURCE, "spoken": spoken},
        ))
