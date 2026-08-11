# src/financial — Financial Analytics Module
"""
Financial analytics module: re-exports commodity, credit, insurance
and ESG classes from the canonical ``matrisk_ai`` implementation.

Usage::

    from src.financial import CommoditySignalEngine, InsuranceCatastropheModel
    from src.financial import ESGModule, BacktestResult, CatModelResult
"""
from matrisk_ai import (  # noqa: F401
    CommoditySignalEngine,
    BacktestResult,
    InsuranceCatastropheModel,
    CatModelResult,
    ESGModule,
)

__all__ = [
    "CommoditySignalEngine",
    "BacktestResult",
    "InsuranceCatastropheModel",
    "CatModelResult",
    "ESGModule",
]
