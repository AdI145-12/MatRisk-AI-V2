# src/models/pinn — Physics-Informed Neural Network constraint engine
"""
PINN module: re-exports ``PhysicsConstraints`` which implements elastic-moduli
consistency checks, Poisson ratio bounds, and thermodynamic stability audits.

Used both as a soft penalty during training and as a hard pass/fail audit
on final predictions (Section A3.2 of the brief).

Usage::

    from src.models.pinn import PhysicsConstraints
"""
from matrisk_ai import PhysicsConstraints  # noqa: F401

__all__ = ["PhysicsConstraints"]
