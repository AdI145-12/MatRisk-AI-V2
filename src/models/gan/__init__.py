# src/models/gan — GAN-lite Inverse Material Designer
"""
GAN module: re-exports ``CostConstrainedInverseDesigner``.

This is a dependency-light stand-in for the WGAN-GP inverse designer
described in Section A3.3 of the brief.  It uses an evolutionary
generator/critic loop with financial cost constraints from DS5 element prices.

Usage::

    from src.models.gan import CostConstrainedInverseDesigner
"""
from matrisk_ai import CostConstrainedInverseDesigner  # noqa: F401

__all__ = ["CostConstrainedInverseDesigner"]
