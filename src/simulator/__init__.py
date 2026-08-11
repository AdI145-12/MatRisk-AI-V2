# src/simulator — MatRisk Lab Gamified Simulation Engine
"""
Simulator module: re-exports the MatRisk Lab game engine and supporting types.

Usage::

    from src.simulator import MatRiskLabGame, ScoringEngine, SCENARIO_LIBRARY
    from src.simulator import ScenarioEvent, InfrastructureAssetState
"""
from matrisk_ai import (  # noqa: F401
    MatRiskLabGame,
    ScoringEngine,
    ScenarioEvent,
    SCENARIO_LIBRARY,
    InfrastructureAssetState,
    CommodityPositionState,
)

__all__ = [
    "MatRiskLabGame",
    "ScoringEngine",
    "ScenarioEvent",
    "SCENARIO_LIBRARY",
    "InfrastructureAssetState",
    "CommodityPositionState",
]
