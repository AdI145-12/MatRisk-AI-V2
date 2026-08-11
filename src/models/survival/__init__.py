# src/models/survival — Infrastructure Credit Risk (Survival → PD/LGD/EL)
"""
Survival model module: re-exports ``InfrastructureCreditRiskModel``
and ``CreditRiskResult``.

Uses lifelines' CoxPHFitter as an interpretable stand-in for the DeepSurv
architecture described in Section A3.4.  Outputs PD(5y), PD(10y), LGD, EAD
and EL per bridge asset with risk grade classification.

Usage::

    from src.models.survival import InfrastructureCreditRiskModel, CreditRiskResult
"""
from matrisk_ai import InfrastructureCreditRiskModel, CreditRiskResult  # noqa: F401

__all__ = ["InfrastructureCreditRiskModel", "CreditRiskResult"]
