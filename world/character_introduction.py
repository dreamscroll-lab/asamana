"""Generate a character definition from supplied facts, context and candidate locations."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from agent.need import NeedType
from agent.personality import GENDERS, SECRET_LABEL
from core.coerce import coerce_optional_int, coerce_str
from core.context import note_active_call_adoption
from core.interfaces.llm import IndexedRef, LLMMessage, LLMRouter, LLMScene, extract_json_object, output_budget
from core.logging import get_logger
from core.validate import require_at_least, require_member
from world.models import AgentDefinition, ThemeFigure
from world.persona import (
    PERSONA_INSTRUCTIONS, PERSONA_OUTPUT_ESTIMATE, definition_from_persona, persona_output,
)

logger = get_logger(__name__)

_OUTPUT = persona_output(
    identity_fields={
        "role": "稳定的身份或职业，符合给定的事实（≤24字）",
        "age": "非负整数年龄",
        "gender": f"取 {'／'.join(GENDERS)} 之一",
        "secret": f"此人希望隐瞒的{SECRET_LABEL}（≤40字，可以为空）",
    },
    entrance_fields={"location_index": "初始地点的编号，结合人物身份和当前处境选择所给地点之一"},
)
_SYSTEM = f"""\
{PERSONA_INSTRUCTIONS}

【任务】根据给定的人物事实和世界处境，补全一名角色的人设，按照输出字段填写。
- 保留给定的姓名与已确立的事实，保持他人的经历与关系。
- 编号只用于选择初始地点，叙事文字中使用自然称呼与地点名。

{_OUTPUT}"""


class CharacterGenerator:
    def __init__(self, llm_router: LLMRouter) -> None:
        self._llm_router = llm_router

    async def generate(
        self, name: str, premise: str, summary: str, places: list[tuple[str, str]],
    ) -> AgentDefinition | None:
        if not name.strip() or not places:
            return None
        ref = IndexedRef(place_id for place_id, _ in places)
        menu = "\n".join(f"#{ref.number(place_id)} {label}" for place_id, label in places)
        prompt = f"""\
【输入】
{summary}

人物姓名：{name}
人物预设：{premise}
可选地点：
{menu}

按上面说定的字段只输出 JSON。"""
        try:
            reply = await self._llm_router.complete(
                LLMScene.PERSONA_GENERATION,
                [LLMMessage(role="system", content=_SYSTEM), LLMMessage(role="user", content=prompt)],
                # Shared persona + role/secret ≤64 chars (96), age/gender/index and five keys (~35).
                max_tokens=output_budget(PERSONA_OUTPUT_ESTIMATE + 135), json_mode=True,
            )
            payload = extract_json_object(reply.content)
            return _parse_definition(payload, name, ref)
        except Exception as exc:
            note_active_call_adoption(False, "unusable_character")
            logger.warning("character_generation_failed", extra={"error": str(exc)})
            return None


def _parse_definition(
    payload: dict[str, Any] | None, name: str, places: IndexedRef,
) -> AgentDefinition:
    if payload is None:
        raise ValueError("Missing character definition")
    locations = places.resolve([payload.get("location_index")])
    if not locations:
        raise ValueError("Character initial location is outside the menu")
    for key in ("role", "background", "self_image", "appearance"):
        if not isinstance(payload.get(key), str) or not payload[key].strip():
            raise ValueError(f"Missing character field {key!r}")
    for key in ("core_traits", "core_values", "long_term_goals"):
        if not isinstance(payload.get(key), list) or not payload[key] or not all(
            isinstance(item, str) and item.strip() for item in payload[key]
        ):
            raise ValueError(f"Missing character field {key!r}")
    if not isinstance(payload.get("initial_emotion"), dict) or not payload["initial_emotion"].get("primary"):
        raise ValueError("Missing character emotion")
    needs = payload.get("initial_needs")
    if not isinstance(needs, list) or not needs:
        raise ValueError("Missing character needs")
    seen_needs: set[NeedType] = set()
    for group in ("initial_needs", "hidden_needs"):
        for entry in payload.get(group, []):
            need_type = NeedType(entry["type"])
            if need_type in seen_needs or not isinstance(entry.get("label"), str) or not entry["label"].strip():
                raise ValueError("Duplicate character need or missing need label")
            seen_needs.add(need_type)
    age = coerce_optional_int(payload.get("age"))
    if age is None:
        raise ValueError("Missing character age")
    require_at_least(age, 0, "age")
    require_member(payload.get("gender"), GENDERS, "gender")
    figure = ThemeFigure(
        name=name, role=payload["role"].strip(), age=age, gender=payload["gender"],
        secret=coerce_str(payload.get("secret")),
    )
    # Memory collections are keyed by id. A different timeline can introduce the same
    # named person after reset and must never inherit the discarded person's memories.
    return definition_from_persona(
        figure, payload, agent_id=str(uuid4()), initial_location=locations[0],
    )
