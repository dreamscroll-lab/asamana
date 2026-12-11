"""Assemble the step loop and its injection channels around one execution processor."""

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from agent.agent import Agent
from core.event_bus import NarrativeEventBus
from core.interfaces.directory import WorldDirectory
from core.interfaces.llm import LLMRouter
from core.interfaces.snapshot import SnapshotProvider
from core.interfaces.trace import TraceSink
from engine.broadcast import BroadcastChannel
from engine.clock import GlobalClock
from engine.cognition_maintenance import CognitionMaintenance
from engine.director import DirectorChannel
from engine.environment import EnvironmentSystem
from engine.execution_processor import ExecutionProcessor
from engine.executors.registry import ActionExecutorRegistry
from engine.injection import InjectionDispatcher
from engine.message_system import MessageSystem
from engine.narrative_editor import GenerateCharacter, NarrativeEditor, NarrativeEditorSettings
from engine.runtime import NarrativeRuntime
from engine.scheduler import AgentScheduler
from engine.world_mutation import AddAgent, WorldMutationChannel
from engine.world_pressure import WorldPressureEvaluator


def build_runtime(
    *,
    world_id: str,
    clock: GlobalClock,
    scheduler: AgentScheduler,
    environment: EnvironmentSystem,
    message_system: MessageSystem,
    narrative_editor_settings: NarrativeEditorSettings,
    snapshot_provider: SnapshotProvider,
    event_bus: NarrativeEventBus,
    broadcast_channel: BroadcastChannel,
    directory: WorldDirectory,
    executor_registry: ActionExecutorRegistry | None = None,
    maintenance: CognitionMaintenance | None = None,
    pressure_evaluator: WorldPressureEvaluator | None = None,
    llm_router: LLMRouter,
    trace_sink: TraceSink | None = None,
    start_event_seq: int = 0,
    landed_injections: Iterable[Mapping[str, Any]] = (),
    generate_character: GenerateCharacter | None = None,
    add_agent: AddAgent | None = None,
    remaining_agent_slots: Callable[[], int] | None = None,
    agents: dict[str, Agent],
) -> NarrativeRuntime:
    registry = executor_registry if executor_registry is not None else ActionExecutorRegistry()
    # A mutation that interrupts an action must settle it on the processor that ticks it.
    processor = ExecutionProcessor(
        executor_registry=registry, environment=environment, message_system=message_system, directory=directory,
    )
    mutations = WorldMutationChannel(
        environment=environment, processor=processor, seconds_per_step=clock.config.seconds_per_step,
        add_agent=add_agent,
    )
    dispatcher = InjectionDispatcher(
        broadcast_channel=broadcast_channel, message_system=message_system,
        mutation_channel=mutations, environment=environment, directory=directory,
    )
    editor = NarrativeEditor(
        llm_router=llm_router, snapshot_provider=snapshot_provider, dispatcher=dispatcher,
        directory=directory, settings=narrative_editor_settings,
        generate_character=generate_character, remaining_agent_slots=remaining_agent_slots,
    )
    director = DirectorChannel(llm_router=llm_router, dispatcher=dispatcher, directory=directory)
    history = list(landed_injections)
    editor.restore_state(history)
    director.restore_state(history)
    return NarrativeRuntime(
        world_id=world_id, clock=clock, scheduler=scheduler, environment=environment,
        message_system=message_system, snapshot_provider=snapshot_provider, event_bus=event_bus,
        broadcast_channel=broadcast_channel, directory=directory, agents=agents,
        executor_registry=registry, processor=processor, narrative_editor=editor, director=director,
        maintenance=maintenance, pressure_evaluator=pressure_evaluator,
        trace_sink=trace_sink, start_event_seq=start_event_seq,
    )
