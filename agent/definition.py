"""A character's authored identity and initial state, used to instantiate and restore it."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from agent.need import NeedState, NeedType, build_innate_needs
from agent.personality import EmotionState, EmotionType, SoulLayer, parse_emotion_type


class AgentTier(str, Enum):
    """Narrative tier assigned to a character."""

    MAIN = "main"
    BACKGROUND = "background"


@dataclass
class AgentDefinition:
    """The identity and initial state from which a character enters the world."""

    agent_id: str
    tier: AgentTier
    soul: SoulLayer
    initial_location: str
    initial_emotion: EmotionState
    # Static need endowment lives in soul.innate_needs (immutable identity); the long-term goal seed is a top-level field (it evolves at runtime).
    long_term_goals: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_main_character(self) -> bool:
        return self.tier == AgentTier.MAIN

    @property
    def soul_data(self) -> dict[str, Any]:
        return {
            "name": self.soul.name,
            "role": self.soul.role,
            "age": self.soul.age,
            "gender": self.soul.gender,
            "core_traits": list(self.soul.core_traits),
            "core_values": list(self.soul.core_values),
            "self_image": self.soul.self_image,
            "background": self.soul.background,
            "appearance": self.soul.appearance,
            "color": self.soul.color,
            "life_goal": self.soul.life_goal,
            "secret": self.soul.secret,
            "hard_constraints": list(self.soul.hard_constraints),
        }

    @property
    def initial_needs(self) -> list[dict[str, Any]]:
        return [_need_state_to_dict(n) for n in self.soul.innate_needs if not n.is_hidden]

    @property
    def hidden_needs(self) -> list[dict[str, Any]]:
        return [_need_state_to_dict(n) for n in self.soul.innate_needs if n.is_hidden]

    def as_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "tier": self.tier.value,
            "soul_data": self.soul_data,
            "initial_location": self.initial_location,
            "initial_emotion": {
                "primary": self.initial_emotion.primary.value,
                "intensity": self.initial_emotion.intensity,
                "valence": self.initial_emotion.valence,
                "triggered_by": self.initial_emotion.triggered_by,
            },
            "long_term_goals": list(self.long_term_goals),
            "initial_needs": self.initial_needs,
            "hidden_needs": self.hidden_needs,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentDefinition:
        sd = data["soul_data"]
        # Rebuild the static endowment from persisted initial_needs/hidden_needs and attach it to soul.innate_needs
        # (build_innate_needs already runs the baseline ensure, filling in the universal Maslow needs).
        active = [
            NeedState(
                type=NeedType(n["type"]),
                label=n.get("label", ""),
                intensity=float(n.get("intensity", 0.5)),
                weight=float(n.get("weight", 1.0)),
            )
            for n in data.get("initial_needs", [])
        ]
        hidden = [
            NeedState(
                type=NeedType(n["type"]),
                label=n.get("label", ""),
                intensity=float(n.get("intensity", 0.4)),
                weight=float(n.get("weight", 1.0)),
                is_hidden=True,
            )
            for n in data.get("hidden_needs", [])
        ]
        soul = SoulLayer(
            name=sd["name"],
            role=sd.get("role", ""),
            # The definition's id is the one relations and events refer to; the soul carries a copy.
            agent_id=data["agent_id"],
            age=sd.get("age", 30),
            gender=sd.get("gender", ""),
            core_traits=sd.get("core_traits", []),
            core_values=sd.get("core_values", []),
            self_image=sd.get("self_image", ""),
            background=sd.get("background", ""),
            appearance=sd.get("appearance", ""),
            color=sd.get("color", ""),
            life_goal=sd.get("life_goal"),
            secret=sd.get("secret", ""),
            hard_constraints=sd.get("hard_constraints", []),
            innate_needs=build_innate_needs(active, hidden),
        )
        ie = data.get("initial_emotion") or {}
        initial_emotion = EmotionState(
            primary=parse_emotion_type(ie.get("primary", EmotionType.NEUTRAL.value)),
            intensity=float(ie.get("intensity", 0.3)),
            valence=float(ie.get("valence", 0.0)),
            triggered_by=ie.get("triggered_by"),
        )
        return cls(
            agent_id=data["agent_id"],
            tier=AgentTier(data["tier"]),
            soul=soul,
            initial_location=data["initial_location"],
            initial_emotion=initial_emotion,
            long_term_goals=list(data.get("long_term_goals", [])),
            metadata=dict(data.get("metadata") or {}),
        )


def _need_state_to_dict(n: NeedState) -> dict[str, Any]:
    # The key "intensity" carries the build-time seed intensity; the world-definition JSON contract is stable, so don't rename it.
    return {
        "type": n.type.value,
        "label": n.label,
        "intensity": n.intensity,
        "weight": n.weight,
        "is_hidden": n.is_hidden,
    }
