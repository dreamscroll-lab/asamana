"""Persona generation: one LLM call per figure, parsed into an ``AgentDefinition``."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Mapping

from core.context import annotate_call, observe_stage
from core.interfaces.llm import (
    LLMMessage,
    LLMResponse,
    LLMRouter,
    LLMScene,
    extract_json_object,
    output_budget,
)
from core.interfaces.trace import Stage
from core.logging import get_logger
from agent.personality import SECRET_LABEL, EmotionType
from core.prompts import (
    EMOTION_INTENSITY_DEFINITION, EMOTION_VALENCE_DEFINITION,
    NEED_INTENSITY_DEFINITION, NEED_TYPE_DEFINITION, NEED_WEIGHT_DEFINITION, relation_legend,
)
from core.coerce import coerce_str
from world.persona import DISTINCT_NEEDS_RULE, LONG_TERM_GOAL_GUIDANCE, definition_from_persona

from world.identity_color import PALETTE_CHOICES, resolve_identity_colors
from world.models import (
    AgentDefinition, CastDesign, FigureCastRole, unique_agent_id,
    ThemeAnalysis, ThemeFigure,
)
from world.builders import LOCATION_NAME_RULE, BuildReplyRejected, complete_with_build_retry

logger = get_logger(__name__)


class AgentGenerator:
    """Generate runtime-facing agent definitions from theme analysis."""

    def __init__(self, llm_router: LLMRouter) -> None:
        self._llm_router = llm_router

    async def generate(
        self,
        analysis: ThemeAnalysis,
        cast_design: CastDesign | None = None,
    ) -> list[AgentDefinition]:
        """Build agent definitions for each key figure."""

        used_ids: set[str] = set()
        task_contexts: list[tuple[ThemeFigure, str]] = []
        tasks = []
        for figure in analysis.key_figures:
            agent_id = unique_agent_id(figure.name, used_ids)
            cast_role = cast_design.role_for(figure.name) if cast_design else None
            task_contexts.append((figure, agent_id))
            tasks.append(self._generate_definition(figure, analysis, agent_id, cast_role=cast_role))

        if not tasks:
            return []
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)
        definitions: list[AgentDefinition] = []
        failed: list[str] = []
        for (figure, agent_id), result in zip(task_contexts, raw_results):
            if isinstance(result, BaseException):
                logger.error(
                    "agent_definition_failed",
                    extra={"figure_name": figure.name, "error": str(result)},
                )
                failed.append(figure.name)
            else:
                definitions.append(result)
        if failed:
            raise ValueError(
                f"AgentGenerator failed for figures: {', '.join(failed)}"
            )
        # Assign fixed identity colors across the WHOLE cast at once — distinctness is
        # a set-level constraint, so it runs after every persona is generated.
        definitions = resolve_identity_colors(definitions)
        logger.info(
            "world_agent_definitions_generated",
            extra={
                "world_name": analysis.world_name,
                "agent_count": len(definitions),
                "main_count": sum(1 for d in definitions if d.is_main_character),
            },
        )
        return definitions

    async def _generate_definition(
        self,
        figure: ThemeFigure,
        analysis: ThemeAnalysis,
        agent_id: str,
        *,
        cast_role: FigureCastRole | None = None,
    ) -> AgentDefinition:
        system_prompt, user_prompt = self._build_prompt(
            figure, analysis, cast_role=cast_role
        )
        messages = [
            LLMMessage(role="system", content=system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]
        async def call() -> LLMResponse:
            # Tag the trace with who is being generated: agent_id lets the dev tools identify and filter;
            # the name is recorded separately because a build that fails at this step has no snapshot yet, so
            # the dev tools can't look the name up from the id. Set it inside this coroutine, not before
            # gather, or the characters' ids would get mixed up across each other's calls.
            with observe_stage(Stage.WORLD_INIT, agent_id=agent_id), \
                    annotate_call(agent_name=figure.name):
                return await self._llm_router.complete(
                    # reason ≤80 chars ≈ 125, plus one character's full persona: background (≤140 chars ≈ 210) + self_image/life_goal (≤50 chars each ≈ 75)
                    # + appearance (≤40 chars ≈ 60) + long_term_goals (3 × ≤40 chars ≈ 180)
                    # + 5 × initial_needs (label ≤60 chars ≈ 90 + 3 numbers + structure ≈ 110) + traits/values/location/emotion ≈ 200;
                    # estimate ~1470 tok.
                    LLMScene.PERSONA_GENERATION, messages, max_tokens=output_budget(1470),
                    json_mode=True,
                )

        def parse(content: str) -> AgentDefinition:
            payload = extract_json_object(content)
            if payload is None:
                raise BuildReplyRejected(
                    f"No parseable JSON for figure '{figure.name}'", "no_json_object"
                )
            return self._definition_from_payload(figure, analysis, payload, agent_id)

        return await complete_with_build_retry(
            call,
            parse,
            attempt_failed_event="agent_definition_attempt_failed",
            log_extra={"figure_name": figure.name},
            failure=f"AgentGenerator failed for figure '{figure.name}'",
        )

    def _build_prompt(
        self,
        figure: ThemeFigure,
        analysis: ThemeAnalysis,
        *,
        cast_role: FigureCastRole | None = None,
    ) -> tuple[str, str]:
        """Return ``(system, user)`` split for prefix-cache hit rate.

        ``system`` = existing role one-liner + fully-static 【任务】/【约束】
        blocks — byte-identical across every AgentGenerator call, so DeepSeek /
        OpenAI-compatible providers cache the whole prefix.

        ``user`` orders volatile input so the N-figures loop for one world shares
        as long a prefix as possible:
          1. WORLD-SHARED context (world_name / core_tension / narrative_theme /
             narrative_pitch / available locations) FIRST — identical across all figures of
             this build, so ``system + world-shared`` becomes the shared prefix
             across all N calls.
          2. PER-FIGURE data AFTER (figure profile, cast_role, related relations).
          3. Schema at the end, next to the generation point + one short output
             reminder.
        """

        # ── system: fully-invariant scaffolding.
        system_sections: list[str] = [
            "你负责为叙事角色生成紧凑的 JSON 人物种子数据。只返回 JSON，不包含任何其他内容。",
        ]

        system_sections.append(
            "【任务】\n"
            "为该人物生成紧凑的人物种子数据。先在 reason 里想清楚这个人是什么样的，再据此写其余字段。三类不变量的塑造分工——（只是参考，不用生搬硬套）\n"
            "- 核心张力 决定该角色的 background / core_traits / core_values / "
            "life_goal：这些是角色在张力中长期形成的身份层。\n"
            "- 叙事主题 决定 core_values 的意义指向、trait 与措辞的色彩气质，"
            "以及 initial_emotion.primary 倾向的情感谱系（主题决定纹理与指向，不决定具体值）。\n"
            "- 开局情境聚焦 决定 initial_emotion 的 intensity / valence / triggered_by、"
            "以及 hidden_needs 的当前激活度——它只影响 step 0 当下的状态，不影响身份。\n"
            "- initial_needs 要分清两层：weight 由核心张力 / 身份决定——它是这个角色【一生】的结构性"
            "需求优先级（典型 1.0，只有当某需求确实是他长期最看重 / 最不在意的，才偏离）；intensity 由"
            "开局情境决定——它是该需求【此刻】的强度（当下状态），允许被开局危机抬高。【开局危机只抬高 "
            "intensity，绝不写进 weight】：别把『这阵子的处境』固化成『他一生的性格优先级』。例如危局可让某需求"
            "此刻 intensity 很高，但若它本不是该角色一生所重，weight 仍应保持中性。\n"
            "- 角色不必有「对立面」——根据核心张力的形态，可以是寻找者、等待者、改变中的人、"
            "目击者、抉择者、守护者等任一定位。"
        )

        system_sections.append(
            "【约束】\n" + DISTINCT_NEEDS_RULE
        )
        system_prompt = "\n\n".join(system_sections)

        # ── user: world-shared context (identical across all N figures of this build, placed first to
        # lengthen the shared prefix across figures) → per-figure data → schema → output reminder.
        # Don't have the model echo name / role / agent_id: identity is fixed in code and echoes aren't
        # trusted, and copying a random id invites copying it wrong.
        schema = {
            # First: every field below is derived from this read of the character (CLAUDE.md §5).
            "reason": "动笔前先想清楚这个人是什么样的（≤80字）。只分析，不复述输入原文。",
            "core_traits": ["性格特点（1-2词），共3-5个"],
            "core_values": ["价值观（1-2词），共2-4个"],
            "background": "人物背景（2-3句、≤140字）：描述成长经历、出身与长期形成的处世方式。只写长期稳定的身份事实，不要写此刻在哪、在做什么，也不要预测未来。用第三人称。如果人物有不想让别人知道的事，不建议写到这里。",
            "self_image": f"以第一人称视角描述自我认知（一句话、≤50字，如：我是...）。人物有「{SECRET_LABEL}」时，他们的描述应该是自洽的。",
            "appearance": "外在形象（一句话，≤40字）：体貌、衣着或气度的标志性特征。用第三人称，只写长期稳定的外在特征，不写此刻的动作或情绪。",
            "signature_color": f"最能代表该角色气质的颜色，从以下选项中选一个填入（只填英文名）：{PALETTE_CHOICES}。凭其身份、性格与处世气度择一最贴切者。",
            "life_goal": "人生目标（一句话、≤50字），可选，也可以没有，不用硬编。用第一人称。",
            "long_term_goals": [LONG_TERM_GOAL_GUIDANCE],
            "initial_location": f"初始地点（{LOCATION_NAME_RULE}），需要结合角色本身和开局情景选择地点，不要乱选。",
            "initial_emotion": {
                "primary": f"情绪类型（{EmotionType.prompt_list()} 之一）",
                "intensity": EMOTION_INTENSITY_DEFINITION,
                "valence": EMOTION_VALENCE_DEFINITION,
            },
            "initial_needs": [
                {
                    "type": NEED_TYPE_DEFINITION,
                    "label": "一句话、≤60字描述该需求对这个角色的主观意义：他为何在意、如何体验这种持久的内在驱动力。不要写具体目标、时间节点或行动计划——那是目标层的内容，请用第一人称。",
                    "intensity": NEED_INTENSITY_DEFINITION,
                    "weight": NEED_WEIGHT_DEFINITION,
                    "is_hidden": False,
                }
            ],
            "hidden_needs": "格式同initial_needs，is_hidden固定为true。与 initial_needs 的区别是【觉知度】，不是【种类】：initial_needs 是人物自己【意识得到、会据以解释和行动】的驱动；hidden_needs 是他【未意识到、却在暗中左右行为】的深层驱动（被压抑/不愿承认的渴望），它只微弱地偏置行为、不会成为他明面上的主导，常造成『嘴上要A、实则被B推着走』的自我欺骗。仅在该角色确有这种潜意识张力时才写，否则空列表[]。",
        }
        related = [
            relation.as_dict()
            for relation in analysis.initial_relations
            if relation.source_name == figure.name or relation.target_name == figure.name
        ]

        # 【输入】: world-shared lines first (identical across all figures),
        # then per-figure lines (profile / narrative role / related relations).
        input_lines = [
            "【输入】",
            # ---- WORLD-SHARED (identical across all N figures of this build) ----
            f"- 世界：{analysis.world_name}",
            f"- 核心张力（引擎，预先存在）：{analysis.core_tension}",
            f"- 叙事主题：{analysis.narrative_theme}",
            f"- 开局情境聚焦（step 0 当下）：{analysis.narrative_pitch}",
            f"- 可用地点：{json.dumps([location.as_dict() for location in analysis.key_locations], ensure_ascii=False)}",
            # ---- PER-FIGURE (varies each call, so placed AFTER the shared prefix) ----
            f"- 人物：{figure.as_prompt()}",
        ]
        if cast_role is not None:
            input_lines.append(f"- 叙事角色：{cast_role.narrative_role}")
            input_lines.append(f"- 人物弧：{cast_role.arc_summary}")
            if cast_role.key_relationships:
                input_lines.append(f"- 主要关系人物：{', '.join(cast_role.key_relationships)}")
        if related:
            # The legend speaks of holder and other party; the JSON speaks of from/to. Without the
            # mapping the model guesses which side a label belongs to.
            input_lines.append(
                "- 相关关系字段说明：每条关系里，labels / trust / affection 的持有者是 from、对方是 to"
                "（labels 写 to 是 from 的谁）；reverse_labels / reverse_trust / reverse_affection 的持有者是 to、"
                f"对方是 from。{relation_legend()}"
            )
        input_lines.append(f"- 相关关系：{json.dumps(related, ensure_ascii=False)}")

        # 【输出】: schema at the end of user, next to the generation point (§3).
        output_block = (
            "【输出】\n"
            "只返回符合以下 Schema 的紧凑 JSON，不要任何多余内容：\n"
            f"{json.dumps(schema, ensure_ascii=False)}"
        )
        user_prompt = "\n\n".join([
            "\n".join(input_lines),
            output_block,
            "严格按上述 JSON 输出，不写多余内容。",
        ])
        return system_prompt, user_prompt

    def _definition_from_payload(
        self,
        figure: ThemeFigure,
        analysis: ThemeAnalysis,
        payload: Mapping[str, Any],
        agent_id: str,
    ) -> AgentDefinition:
        # WorldConfig resolves the returned name; passing it through preserves map aliases.
        location = coerce_str(payload.get("initial_location")) or (
            analysis.key_locations[0].name if analysis.key_locations else "origin"
        )
        definition = definition_from_persona(
            figure, payload, agent_id=agent_id, initial_location=location, emotion_trigger="世界初始化",
        )
        definition.metadata.update(
            brief=figure.brief, signature_color=coerce_str(payload.get("signature_color")),
        )
        return definition
