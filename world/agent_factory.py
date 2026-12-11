"""Materialize a character definition with the world's full cognition stack."""

from __future__ import annotations

from agent.agent import Agent
from agent.decision import DecisionEngine
from agent.goals import text_to_long_term_goal_entity
from agent.memory import MemorySystem
from agent.need import NeedEngine
from agent.personality import ActionStatus, AgentActivityStatus, PersonalityLayer, StateLayer
from agent.reflection import ReflectionEngine
from agent.relation import RelationSystem
from agent.relation_evolution import RelationEvolution
from core.container import Container
from engine.clock import WorldTime, WorldTimeConfig
from engine.environment import EnvironmentSystem
from world.catalog import ActorCasting
from agent.definition import AgentDefinition, AgentTier


def instantiate_agent(
    container: Container,
    *,
    world_id: str,
    definition: AgentDefinition,
    environment: EnvironmentSystem,
    clock_config: WorldTimeConfig = WorldTimeConfig(),
    casting: ActorCasting | None = None,
    step: int = 0,
) -> Agent:
    seconds_per_step = clock_config.seconds_per_step
    # Closure from step → the world calendar's time label, injected into MemorySystem to render time
    # spans in compressed summaries, so agent/ doesn't import engine.clock (the layer boundary holds;
    # the translation membrane lives in the world layer).
    def _time_label_for(step: int) -> str:
        return WorldTime.from_step(step, clock_config).time_label
    # The day-boundary side of the same membrane: the clock time at the world's start. Together with
    # seconds_per_step it defines the world's timeline, from which memory prefixes count how many
    # midnights have passed. "今日 / 昨日" is a difference in day boundaries, which can't be derived by
    # dividing a duration (see core.prompts.render_memory). The start date isn't needed: it cancels out of the day difference.
    world_start_second_of_day = WorldTime.from_step(0, clock_config).elapsed_seconds
    # Static needs live in soul.innate_needs (baseline-ensured in build/from_dict, including all universal needs).
    active_innate = [n for n in definition.soul.innate_needs if not n.is_hidden]
    personality = PersonalityLayer(
        soul=definition.soul,
        state=StateLayer(
            agent_id=definition.agent_id,
            step=step,
            long_term_revised_step=step,
            emotion=definition.initial_emotion,
            active_needs=[n.type.value for n in active_innate],
            # Leave dominant_need empty: it's derived solely by NeedEngine.run()'s argmax(scores), computed on
            # the agent's first cognition step from real perception. Don't pre-guess it at init with an
            # intensity×weight formula that differs from run (it gets overwritten on the first step and may
            # contradict it); record "no cognition yet" honestly as None.
            dominant_need=None,
            long_term_goals=list(definition.long_term_goals),
            long_term_goal_entities=[
                text_to_long_term_goal_entity(t, created_step=step) for t in definition.long_term_goals
            ],
            # The short-term goal queue starts empty (see initialize). Don't seed rule templates here: restore
            # would rebuild them into the FIFO queue as permanent placeholders. If the LLM fails, the queue
            # stays empty and the next step tries again.
            short_term_goals=[],
            short_term_goal_entities=[],
            current_location=definition.initial_location,
            activity_status=AgentActivityStatus.IDLE,
            action_status=ActionStatus.IDLE,
            # Need intensity seed: active needs get innate's seed intensity; hidden needs stay out of
            # need_intensities (their intensity falls back to innate.intensity in current_needs() when scoring).
            need_intensities={n.type.value: n.intensity for n in active_innate},
        ),
    )
    cast = casting is not None and casting.character_id == definition.agent_id
    # The character an actor plays is main tier from then on, exit or not: the user lives the
    # story through it, so it gets full perception fidelity, memory and retries.
    is_main = definition.tier == AgentTier.MAIN or cast
    memory_system = MemorySystem(
        container.llm_router,
        container.embedding,
        container.vector_store,
        world_id=world_id,
        agent_id=definition.agent_id,
        is_main_character=is_main,
        time_label_for=_time_label_for,
        world_start_second_of_day=world_start_second_of_day,
        seconds_per_step=seconds_per_step,
    )
    reflection_engine = ReflectionEngine(
        container.llm_router,
        memory_system,
        personality,
        agent_id=definition.agent_id,
        seconds_per_step=seconds_per_step,
        time_label_for=_time_label_for,
        world_start_second_of_day=world_start_second_of_day,
    )
    relation_system = RelationSystem(world_id=world_id, agent_id=definition.agent_id)
    relation_evolution = RelationEvolution(
        container.llm_router,
        memory_system,
        relation_system,
        personality,
        agent_id=definition.agent_id,
    )
    return Agent(
        created_step=step,
        world_id=world_id,
        agent_id=definition.agent_id,
        personality=personality,
        decision_engine=DecisionEngine(
            container.llm_router,
            all_live_entities=environment.all_live_entities,
            seconds_per_step=seconds_per_step,
            world_start_second_of_day=world_start_second_of_day,
        ),
        memory_system=memory_system,
        need_engine=NeedEngine(llm_router=container.llm_router, seconds_per_step=seconds_per_step,
                               world_start_second_of_day=world_start_second_of_day),
        relation_system=relation_system,
        llm_router=container.llm_router,
        is_main_character=is_main,
        seconds_per_step=seconds_per_step,
        world_start_second_of_day=world_start_second_of_day,
        reflection_engine=reflection_engine,
        relation_evolution=relation_evolution,
    )
