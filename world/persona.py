"""The shared persona prompt and its decoding into a character definition."""

from __future__ import annotations

import json
from typing import Any, Mapping

from agent.need import NEED_INTENSITY_RANGE, NEED_WEIGHT_RANGE, NeedState, NeedType, build_innate_needs
from agent.personality import SECRET_LABEL, EmotionState, EmotionType, SoulLayer, parse_emotion_type
from core.coerce import coerce_float, coerce_mapping_list, coerce_optional_str, coerce_str, coerce_str_list
from core.logging import get_logger
from core.prompts import (
    EMOTION_INTENSITY_DEFINITION, EMOTION_INTENSITY_RANGE, EMOTION_VALENCE_DEFINITION,
    EMOTION_VALENCE_RANGE, NEED_INTENSITY_DEFINITION, NEED_TYPE_DEFINITION, NEED_WEIGHT_DEFINITION,
)
from world.models import AgentDefinition, AgentTier, ThemeFigure

logger = get_logger(__name__)


DISTINCT_NEEDS_RULE = (
    "- initial_needs 和 hidden_needs 的内容不可以重复，即 type 和 label 不可以相同：如果 "
    "initial_needs 已经有了，那 hidden_needs 就不可以再出现，宁愿为空也不可以重复。"
)
LONG_TERM_GOAL_GUIDANCE = (
    "当前阶段的长期目标（一句话、每条≤40字，最多3条）。长期目标是要走很长一段路才能推进或守住的【方向】："
    "比手头的小事远得多、又不像 life_goal 那样遥不可及，需持续奋斗、不会轻易到手，"
    "且是个能长出多种走法的方向，而非某一桩具体的事或一次具体行动。以角色自身当下的视角表述意图，"
    "不得引用任何事件的史称或事后命名，不得把尚未发生的事件当作已确定的未来，这个很重要！"
)


PERSONA_INSTRUCTIONS = f"""\
【角色】你负责根据下面给定的人物事实与世界处境，设计一名能独立生活和作出判断的角色。
【约束】
- 尊重已给定的身份与经历，区分人物本人所知、他人的私事与尚未证实的传言。
- 将稳定的背景、性格与眼前处境分开。写下人物此刻的意图，保留多种行动方向，不预设结局。
- weight 取决于他一生在意什么，intensity 取决于他此刻的处境，不把一时危机固化成一生的偏好。
- 需求的两组数组区分觉知程度。initial_needs 写本人意识到的驱动力，hidden_needs 只写本人尚未意识到却左右行为的驱动力，确有潜意识张力时才填写。
{DISTINCT_NEEDS_RULE}"""

# Text: reason 80, traits/values 72, background 140, self-image/life goal 100, appearance 40,
# goals 120, emotion trigger 30, five need labels 300 = 882 chars (~1323 tokens) + structure/enums.
PERSONA_OUTPUT_ESTIMATE = 1600


def persona_output(*, identity_fields: Mapping[str, str], entrance_fields: Mapping[str, str]) -> str:
    """The two authors supply only fields their own input hasn't already fixed."""
    need = {
        "type": NEED_TYPE_DEFINITION,
        "label": "第一人称写这个需求对本人的主观意义，勿写具体行动计划（≤60字）",
        "intensity": NEED_INTENSITY_DEFINITION,
        "weight": NEED_WEIGHT_DEFINITION,
    }
    schema = {
        "reason": "依据已知经历与处境，简述人物的独立诉求（≤80字）",
        **identity_fields,
        "core_traits": ["性格特点，每项≤8字，3至5项"],
        "core_values": ["价值观，每项≤8字，2至4项"],
        "background": "第三人称写稳定的成长经历、出身与处世方式，勿泄露隐情或预写后续事件（≤140字）",
        "self_image": f"第一人称写自我认知，与此人的{SECRET_LABEL}自洽（≤50字）",
        "appearance": "第三人称写体貌、衣着或气度的稳定特征（≤40字）",
        "life_goal": "可选，第一人称写人生愿望（≤50字）",
        "long_term_goals": [LONG_TERM_GOAL_GUIDANCE],
        **entrance_fields,
        "initial_emotion": {
            "triggered_by": "本人所知的当下缘由（≤30字，可空）",
            "primary": f"情绪类型，取 {EmotionType.prompt_list()} 之一",
            "intensity": EMOTION_INTENSITY_DEFINITION,
            "valence": EMOTION_VALENCE_DEFINITION,
        },
        "initial_needs": [need],
        "hidden_needs": [need],
    }
    return f"""\
【输出】只返回符合下列字段的 JSON 对象，reason 在前。叙事文字用中文。
initial_needs 写1至5项，hidden_needs 写0至4项；两组合计最多5项，每个需求类型只出现一次。
{json.dumps(schema, ensure_ascii=False)}"""


def definition_from_persona(
    figure: ThemeFigure, payload: Mapping[str, Any], *, agent_id: str, initial_location: str,
    emotion_trigger: str | None = None,
) -> AgentDefinition:
    active = _need_states_from_payload(payload.get("initial_needs")) or _default_need_states(figure)
    hidden = _need_states_from_payload(payload.get("hidden_needs"), hidden=True)
    # If the LLM omits them, leave them empty and don't retry: any fallback trait/value words would push the character toward one narrative type.
    # Deduplicated in order: the model sometimes repeats a word (['体面', '体面']).
    core_traits = list(dict.fromkeys(coerce_str_list(payload.get("core_traits"))))
    core_values = list(dict.fromkeys(coerce_str_list(payload.get("core_values"))))
    missing = [k for k, v in (("core_traits", core_traits), ("core_values", core_values)) if not v]
    if missing:
        logger.warning(
            "agent_definition_fields_missing",
            extra={"figure_name": figure.name, "fields": missing},
        )
    soul = SoulLayer(
        # Identity comes from the figure, so a persona cannot silently rename it.
        name=figure.name,
        role=figure.role,
        agent_id=agent_id,
        age=figure.age,
        gender=figure.gender,
        core_traits=core_traits,
        core_values=core_values,
        # A present circumstance would become permanent if copied into these stable identity fields.
        self_image=coerce_str(payload.get("self_image"), fallback=f"我是{figure.name}"),
        background=coerce_str(payload.get("background"), fallback=""),
        appearance=coerce_str(payload.get("appearance"), fallback=""),
        # An absent life goal stays absent: inventing one influences every future decision.
        life_goal=coerce_optional_str(payload.get("life_goal")),
        secret=figure.secret,
        # Not generated: a generated bottom line is mostly a stock moral guard rail that keeps
        # every character from crossing the story's lines. The setup can still give one.
        innate_needs=build_innate_needs(active, hidden),
    )
    return AgentDefinition(
        agent_id=agent_id,
        tier=figure.tier,
        soul=soul,
        initial_location=initial_location,
        initial_emotion=_emotion_from_payload(payload.get("initial_emotion"), fallback=_default_emotion(figure, emotion_trigger)),
        long_term_goals=coerce_str_list(payload.get("long_term_goals")),
        metadata={"source": "llm"},
    )


def _default_emotion(figure: ThemeFigure, trigger: str | None) -> EmotionState:
    """Tension-neutral fallback emotion when the LLM omits initial_emotion.

    Uses a flat NEUTRAL emotion with zero valence — pre-tuned positive /
    negative valence would presuppose a particular narrative posture and
    bias subsequent perception. Tier shapes intensity only (main characters
    enter with slightly more affective charge than background agents).
    """
    intensity = 0.4 if figure.tier == AgentTier.MAIN else 0.3
    return EmotionState(
        primary=EmotionType.NEUTRAL,
        intensity=intensity,
        valence=0.0,
        triggered_by=trigger,
    )


def _emotion_from_payload(value: Any, *, fallback: EmotionState) -> EmotionState:
    if isinstance(value, Mapping):
        raw_primary = coerce_str(value.get("primary"), fallback=fallback.primary.value)
        return EmotionState(
            primary=parse_emotion_type(raw_primary),
            intensity=coerce_float(
                value.get("intensity"), default=fallback.intensity,
                minimum=EMOTION_INTENSITY_RANGE[0], maximum=EMOTION_INTENSITY_RANGE[1],
            ),
            valence=coerce_float(
                value.get("valence"), default=fallback.valence,
                minimum=EMOTION_VALENCE_RANGE[0], maximum=EMOTION_VALENCE_RANGE[1],
            ),
            triggered_by=coerce_optional_str(value.get("triggered_by")) or fallback.triggered_by,
        )
    label = coerce_str(value)
    if not label:
        return fallback
    emotion_type = parse_emotion_type(label)
    if emotion_type in {EmotionType.ANGER, EmotionType.FRUSTRATION, EmotionType.FEAR, EmotionType.DISGUST, EmotionType.SHAME, EmotionType.CONTEMPT, EmotionType.SADNESS, EmotionType.JEALOUSY}:
        return EmotionState(primary=emotion_type, intensity=0.6, valence=-0.45, triggered_by="人物生成")
    if emotion_type in {EmotionType.JOY, EmotionType.ANTICIPATION, EmotionType.TRUST, EmotionType.PRIDE}:
        return EmotionState(primary=emotion_type, intensity=0.45, valence=0.15, triggered_by="人物生成")
    return EmotionState(primary=emotion_type, intensity=0.3, valence=0.0, triggered_by="人物生成")


#: A need the persona names is a live one; at zero intensity it would score zero in need
#: competition, so a generated need keeps at least this much (stricter than ``NEED_INTENSITY_RANGE``).
GENERATED_NEED_INTENSITY_FLOOR = 0.05


def _need_states_from_payload(value: Any, *, hidden: bool = False) -> list[NeedState]:
    states: list[NeedState] = []
    for item in coerce_mapping_list(value):
        need_type = _coerce_need_type(item.get("type"))
        if need_type is None:
            continue
        states.append(
            NeedState(
                type=need_type,
                label=coerce_str(item.get("label"), fallback=_default_need_label(need_type)),
                intensity=coerce_float(
                    item.get("intensity"), default=0.4,
                    minimum=GENERATED_NEED_INTENSITY_FLOOR, maximum=NEED_INTENSITY_RANGE[1],
                ),
                weight=coerce_float(
                    item.get("weight"), default=1.0,
                    minimum=NEED_WEIGHT_RANGE[0], maximum=NEED_WEIGHT_RANGE[1],
                ),
                is_hidden=hidden,
            )
        )
    return states


def _default_need_states(figure: ThemeFigure) -> list[NeedState]:
    if figure.tier == AgentTier.MAIN:
        return [
            NeedState(NeedType.SAFETY, "减少不确定性", intensity=0.70, weight=1.0),
            NeedState(NeedType.ESTEEM, "维护地位", intensity=0.62, weight=1.0),
            NeedState(NeedType.SOCIAL, "维系关键盟友", intensity=0.58, weight=1.0),
            NeedState(NeedType.SELF_ACTUALIZATION, "推进长远布局", intensity=0.66, weight=1.0),
        ]
    return [
        NeedState(NeedType.SAFETY, "保持安全", intensity=0.64, weight=1.0),
        NeedState(NeedType.SOCIAL, "与盟友保持一致", intensity=0.48, weight=1.0),
        NeedState(NeedType.ESTEEM, "避免受辱", intensity=0.42, weight=1.0),
    ]


def _coerce_need_type(value: Any) -> NeedType | None:
    text = coerce_str(value).lower()
    if not text:
        return None
    try:
        return NeedType(text)
    except ValueError:
        return None


def _default_need_label(need_type: NeedType) -> str:
    mapping = {
        NeedType.PHYSIOLOGICAL: "维持健康与体力",
        NeedType.SAFETY: "保持安全、降低风险",
        NeedType.SOCIAL: "维系联系与信任",
        NeedType.ESTEEM: "维护地位与尊严",
        NeedType.SELF_ACTUALIZATION: "推进长远目标",
    }
    return mapping[need_type]
