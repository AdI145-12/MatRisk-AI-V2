# src/models/cgnn — Crystal Graph Neural Network stand-in
"""
CGNN module: re-exports ``MaterialPropertyModel`` which implements a
gradient-boosted ensemble over Magpie-lite + structural features.

This is an honest stand-in for the full crystal-graph neural network
(CGNN) described in Section A3.1 of the brief.  The same input/output
interface and validation axes are preserved.

Usage::

    from src.models.cgnn import MaterialPropertyModel, MaterialModelResults
"""
from matrisk_ai import MaterialPropertyModel, MaterialModelResults  # noqa: F401

__all__ = ["MaterialPropertyModel", "MaterialModelResults"]
