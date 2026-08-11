# src/features — Material Science Feature Engineering
"""
Magpie-lite compositional featuriser and supporting utilities.

Re-exports from the canonical ``matrisk_ai`` implementation::

    from src.features import magpie_lite_features, parse_formula

These functions implement the Magpie-style (Ward et al. 2016) compositional
descriptor set used as input features to the material property predictor.
"""
from matrisk_ai import (  # noqa: F401
    parse_formula,
    magpie_lite_features,
    build_magpie_feature_frame,
    ELEMENT_PROPERTIES,
)

__all__ = [
    "parse_formula",
    "magpie_lite_features",
    "build_magpie_feature_frame",
    "ELEMENT_PROPERTIES",
]
