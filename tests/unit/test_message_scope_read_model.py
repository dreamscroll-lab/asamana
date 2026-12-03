"""A delivered message's ADDRESSING decides the scope it lands in, and place ids must not leak.

1. MessageSystem resolves receivers from (recipients × location_scope): a named list, a place, or
   the whole world. Showing only the resolved inbox list makes all three identical and silently
   turns one proclamation into N private letters.

2. ``location_scope`` is an id. A narrative surface gets the place's NAME from the snapshot's own
   place table (the environment's), never by looking ids up itself: that would be a second
   id→name path beside WorldDirectory (see the WorldDirectory usage rule in CLAUDE.md).
"""

from __future__ import annotations

from typing import Any

import pytest

from core.interfaces.perception import Broadcast, BroadcastType
from core.interfaces.place import Place
from core.interfaces.severity import Severity
from engine.environment import IN_TRANSIT
from interaction.models import StepView
from tests.unit.bus_tap import tap
from tests.unit.step_view import TRANSIT, WORLD, events, snapshot_of
from tests.unit.test_runtime_smoke import _build_agent, _build_runtime, _set_work_decision


def _message(**fields: Any) -> dict[str, Any]:
    """A delivered message as the step record writes it: who got it and where each stood."""
    return {
        "kind": "message", "message_id": "m1", "sender_id": "agent-a", "sender_name": "甲",
        "recipients": ["agent-b", "agent-c"], "location_scope": None, "content": "来",
        "metadata": {},
        "receivers": [
            {"agent_id": "agent-b", "location_id": "loc-gate"},
            {"agent_id": "agent-c", "location_id": "loc-yard"},
        ],
        **fields,
    }


def _step(message: dict[str, Any]) -> StepView:
    return StepView.from_snapshot(snapshot_of(events=[message]))


def test_named_recipients_are_a_private_letter_where_each_of_them_stands() -> None:
    delivered = events(_step(_message(seq=4)), "message")

    assert [(where, msg.receiver_ids) for where, msg in delivered] == [
        ("loc-gate", ["agent-b"]), ("loc-yard", ["agent-c"]),
    ]
    # One message, so one seq. Each delivery is lived only by whoever received it there: the
    # sender, or a co-recipient, would learn where it was received.
    assert {msg.seq for _, msg in delivered} == {4}
    assert all(msg.scope == "direct" for _, msg in delivered)
    assert [msg.audience for _, msg in delivered] == [["agent-b"], ["agent-c"]]


def test_co_recipients_standing_together_each_receive_their_own_letter() -> None:
    """Standing side by side is not reading over a shoulder: a receiver perceives the letter
    from its sender, never who else it went to."""
    delivered = events(_step(_message(seq=4, receivers=[
        {"agent_id": "agent-b", "location_id": "loc-gate"},
        {"agent_id": "agent-c", "location_id": "loc-gate"},
    ])), "message")

    assert [(where, msg.receiver_ids, msg.audience) for where, msg in delivered] == [
        ("loc-gate", ["agent-b"], ["agent-b"]), ("loc-gate", ["agent-c"], ["agent-c"]),
    ]


def test_a_letter_reaching_a_traveler_lands_on_the_way() -> None:
    [(where, _)] = events(_step(_message(
        recipients=["agent-b"], receivers=[{"agent_id": "agent-b", "location_id": IN_TRANSIT}],
    )), "message")
    assert where == TRANSIT


def test_no_recipients_plus_a_location_is_an_announcement_to_whoever_was_there() -> None:
    """Heard as the step began: whoever arrives by its end did not hear it."""
    [(where, msg)] = events(_step(_message(
        recipients=None, location_scope="loc-gate", content="肃静",
    )), "message")

    assert (where, msg.scope, msg.audience) == ("loc-gate", "place", ["agent-b", "agent-c"])


def test_no_recipients_and_no_location_is_a_world_proclamation() -> None:
    [(where, msg)] = events(_step(_message(recipients=None, content="昭告")), "message")

    assert (where, msg.scope, msg.audience) == (WORLD, "world", None)


@pytest.mark.asyncio
async def test_a_broadcast_is_routed_by_place_id_and_leaks_no_enum(container) -> None:
    """The broadcast is routed by the place's id; its name is the world's place table's, never
    the record's. ``broadcast_type`` gets the same treatment as ``action_type``: the VALUE, never
    the live enum, which would reach live observers as "BroadcastType.WORLD_EVENT".
    """
    published = tap(container.event_bus)
    world_id = "world-broadcast-place"
    agents = [_build_agent(container, world_id=world_id, agent_id="agent-1", name="Li Shimin",
                           is_main_character=True)]
    runtime, environment, _ = _build_runtime(
        container, world_id=world_id, agents={agent.agent_id: agent for agent in agents},
    )
    environment.space.register_place(Place(place_id="palace", name="太极宫"))
    environment.place_agent(agent_id="agent-1", location_id="palace")
    _set_work_decision(agents[0])
    runtime._broadcast_channel.publish(
        Broadcast(
            content="门外有异动。",
            source="system",
            broadcast_type=BroadcastType.WORLD_EVENT,
            deliver_step=1,
            location_scope="palace",  # an ID — routed by it, but never rendered as one
            severity=Severity.HIGH,
        )
    )

    await runtime.run_step()
    snapshot = published()[0]["snapshot"]
    (record,) = snapshot.events_of("broadcast")

    assert record["location_scope"] == "palace"          # the id routes it…
    assert isinstance(record["broadcast_type"], str)
    assert "BroadcastType" not in record["broadcast_type"]
    [(where, _)] = events(StepView.from_snapshot(snapshot), "broadcast")
    assert where == "palace"


def test_a_broadcast_lands_in_the_scope_that_perceived_it() -> None:
    """A senderless broadcast is place-scoped or world-wide — and that is WHO PERCEIVED IT.

    BroadcastChannel.for_location() hands a place-scoped broadcast only to the agents standing
    there, and a world one to everybody.
    """
    step = StepView.from_snapshot(snapshot_of(
        events=[
            {"kind": "broadcast", "seq": 1, "content": "门外有异动。", "location_scope": "loc-gate",
             "severity": "low"},
            {"kind": "broadcast", "seq": 2, "content": "有人死了。", "location_scope": None,
             "severity": "high"},
        ],
    ))
    local, world = events(step, "broadcast")

    assert local[0] == "loc-gate"
    assert world[0] == WORLD  # no place at all — that IS "everyone heard it"
    assert world[1].severity == "high"


def test_a_place_broadcast_names_who_heard_it_and_a_world_broadcast_nobody() -> None:
    from engine.step_record import broadcast_events

    where = {"agent-b": "loc-gate", "agent-c": "loc-yard"}
    place, world = broadcast_events([
        Broadcast(content="走水", source="system", broadcast_type=BroadcastType.WORLD_EVENT,
                  deliver_step=1, location_scope="loc-gate", severity=Severity.LOW),
        Broadcast(content="大赦", source="system", broadcast_type=BroadcastType.WORLD_EVENT,
                  deliver_step=1, location_scope=None, severity=Severity.LOW),
    ], where=where)
    view = StepView.from_snapshot(snapshot_of(events=[place, world]))

    [(at, heard)] = [(s, e) for s, e in events(view, "broadcast") if e.content == "走水"]
    [(_, everyone)] = [(s, e) for s, e in events(view, "broadcast") if e.content == "大赦"]
    assert (at, heard.audience) == ("loc-gate", ["agent-b"])
    assert everyone.audience is None
