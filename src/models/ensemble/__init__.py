# src/models/ensemble — Stacking ensemble utilities
"""
Ensemble module: re-exports the multi-task material property predictor.

In the full architecture (Section A7), model outputs from the CGNN, PINN,
and domain-specific models are combined via a stacking ensemble. This module
re-exports the primary ensemble predictor.

Usage::

    from src.models.ensemble import MaterialPropertyModel
"""
from matrisk_ai import MaterialPropertyModel, MaterialModelResults  # noqa: F401

__all__ = ["MaterialPropertyModel", "MaterialModelResults"]
