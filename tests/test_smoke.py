"""
Smoke tests for matrisk_ai.py.

These deliberately avoid touching DS1-DS6 (they live under matrisk_extracted/,
which is DVC-tracked / gitignored and not present on a clean CI checkout).
They cover the pure, data-independent building blocks: formula parsing,
Magpie-lite featurisation, and the PhysicsConstraints engine.

Run locally with:  pytest tests/ -v
"""
import numpy as np
import pytest

import matrisk_ai as mr


# --------------------------------------------------------------------------
# Formula parsing / Magpie-lite features
# --------------------------------------------------------------------------

def test_parse_formula_simple():
    comp = mr.parse_formula("Fe2O3")
    assert comp["Fe"] == pytest.approx(2.0)
    assert comp["O"] == pytest.approx(3.0)


def test_parse_formula_single_element():
    comp = mr.parse_formula("Cu")
    assert comp == {"Cu": 1.0}


def test_magpie_lite_features_returns_expected_keys():
    feats = mr.magpie_lite_features("Fe2O3")
    assert isinstance(feats, dict)
    assert len(feats) > 0
    # every value should be a finite float
    assert all(np.isfinite(v) for v in feats.values())


def test_magpie_lite_features_differ_by_composition():
    fe = mr.magpie_lite_features("Fe")
    al = mr.magpie_lite_features("Al")
    assert fe != al


# --------------------------------------------------------------------------
# PhysicsConstraints
# --------------------------------------------------------------------------

def test_elastic_consistency_zero_for_consistent_triple():
    # Pick K, G such that nu is exactly the implied Poisson's ratio,
    # so the elastic-consistency violation should be ~0.
    K = np.array([170.0])
    G = np.array([82.0])
    nu = mr.PhysicsConstraints.implied_poisson(K, G)
    violation = mr.PhysicsConstraints.elastic_consistency_violation(K, G, nu)
    assert violation[0] == pytest.approx(0.0, abs=1e-6)


def test_poisson_bounds_violation_flags_out_of_range():
    nu_ok = np.array([0.3])
    nu_bad = np.array([0.7])
    assert mr.PhysicsConstraints.poisson_bounds_violation(nu_ok)[0] == pytest.approx(0.0)
    assert mr.PhysicsConstraints.poisson_bounds_violation(nu_bad)[0] > 0.0


def test_enforce_consistency_clips_to_physical_bounds():
    K = np.array([-5.0, 100.0])
    G = np.array([-2.0, 50.0])
    nu = np.array([2.0, 0.3])
    K_c, G_c, nu_c = mr.PhysicsConstraints.enforce_consistency(K, G, nu)
    assert np.all(K_c > 0)
    assert np.all(G_c > 0)
    assert np.all(nu_c > -1) and np.all(nu_c < 0.5)


def test_physics_audit_pass_rate_is_between_0_and_1():
    import pandas as pd

    df = pd.DataFrame({
        "K": [170.0, 76.0, 140.0],
        "G": [82.0, 26.0, 48.0],
        "nu": [0.29, 0.35, 0.34],
    })
    audit = mr.PhysicsConstraints.audit(df, "K", "G", "nu")
    for key, value in audit.items():
        assert 0.0 <= value <= 1.0, f"{key} out of [0,1] range: {value}"


# --------------------------------------------------------------------------
# Config sanity checks (paths defined, output dir creation works)
# --------------------------------------------------------------------------

def test_output_dir_exists_after_import():
    assert mr.OUTPUT_DIR.exists()


def test_material_property_model_targets_match_benchmarks():
    model_targets = set(mr.MaterialPropertyModel.TARGETS)
    benchmark_targets = set(mr.MaterialPropertyModel.BENCHMARK_MAE.keys())
    assert model_targets == benchmark_targets
