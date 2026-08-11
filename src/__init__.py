# MatRisk AI — src package
"""
src/ — Clean module wrappers over matrisk_ai.py (the canonical single-file
       reference implementation).

All model classes and utility functions live in matrisk_ai.py.  The src/
packages re-export those symbols so that downstream code can use structured
imports (e.g. ``from src.models.pinn import PhysicsConstraints``) without
duplicating any logic.
"""
