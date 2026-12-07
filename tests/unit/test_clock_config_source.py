"""The runtime clock uses the world's stored step length."""
from __future__ import annotations

import pytest

from engine.clock import DEFAULT_STEP_SECONDS, STEP_SECONDS_RANGE
from world.initializer import WorldInitializer
from world.setup import WorldLore
from worlds.tiled import TiledWorldConfig


@pytest.mark.parametrize(
    ("time_config", "expected"),
    [
        ({"seconds_per_step": STEP_SECONDS_RANGE[1]}, STEP_SECONDS_RANGE[1]),
        ({}, DEFAULT_STEP_SECONDS),
        ({"seconds_per_step": "每步两小时"}, DEFAULT_STEP_SECONDS),
    ],
)
def test_clock_reads_the_step_length_from_lore(container, time_config: dict[str, object], expected: int) -> None:
    lore = WorldLore(
        world_name="chang_an", era_description="", core_tension="", narrative_theme="", narrative_pitch="",
        world_time_config=time_config,
    )
    config = WorldInitializer(container)._clock_config_for(lore, TiledWorldConfig(template="changan_iso"))
    assert config.seconds_per_step == expected


def test_clock_config_no_longer_reads_deployment_config(container) -> None:
    """Container and EngineConfig have no deployment-wide step length."""
    assert not hasattr(container, "seconds_per_step")
