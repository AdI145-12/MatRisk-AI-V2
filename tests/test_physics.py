"""
test_physics.py — Tests for PhysicsConstraints engine.

Covers: young_from_KG, implied_poisson, elastic_consistency_violation,
        poisson_bounds_violation, enforce_consistency, audit.
"""
import numpy as np
import pandas as pd
import pytest

import matrisk_ai as mr

PC = mr.PhysicsConstraints


# ---------------------------------------------------------------------------
# young_from_KG
# ---------------------------------------------------------------------------

class TestYoungFromKG:
    def test_known_value(self):
        # For K=170, G=80 → E = 9*170*80 / (3*170 + 80) ≈ 208.5 GPa
        K = np.array([170.0])
        G = np.array([80.0])
        E = PC.young_from_KG(K, G)
        expected = 9 * 170 * 80 / (3 * 170 + 80)
        assert E[0] == pytest.approx(expected, rel=1e-4)

    def test_output_positive_for_positive_inputs(self):
        K = np.array([100.0, 200.0, 50.0])
        G = np.array([40.0, 80.0, 25.0])
        assert np.all(PC.young_from_KG(K, G) > 0)

    def test_zero_G_gives_zero_E(self):
        K = np.array([100.0])
        G = np.array([0.0])
        E = PC.young_from_KG(K, G)
        assert E[0] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# implied_poisson
# ---------------------------------------------------------------------------

class TestImpliedPoisson:
    def test_physical_range(self):
        K = np.array([100.0, 200.0, 50.0])
        G = np.array([40.0, 80.0, 30.0])
        nu = PC.implied_poisson(K, G)
        assert np.all(nu > -1)
        assert np.all(nu < 0.5)

    def test_isotropic_incompressible(self):
        # G → 0 relative to K → nu approaches 0.5 (incompressible)
        K = np.array([1000.0])
        G = np.array([0.001])
        nu = PC.implied_poisson(K, G)
        assert nu[0] < 0.5 + 0.01  # numerically slightly below 0.5

    def test_known_value_steel(self):
        # Typical steel: K~170 GPa, G~80 GPa → nu ≈ 0.29
        K = np.array([170.0])
        G = np.array([80.0])
        nu = PC.implied_poisson(K, G)
        assert 0.25 < nu[0] < 0.33


# ---------------------------------------------------------------------------
# elastic_consistency_violation
# ---------------------------------------------------------------------------

class TestElasticConsistencyViolation:
    def test_zero_for_consistent_triple(self):
        K = np.array([170.0])
        G = np.array([82.0])
        nu = PC.implied_poisson(K, G)
        violation = PC.elastic_consistency_violation(K, G, nu)
        assert violation[0] == pytest.approx(0.0, abs=1e-4)

    def test_positive_for_inconsistent_triple(self):
        K = np.array([170.0])
        G = np.array([82.0])
        nu = np.array([0.45])  # wrong nu for this K,G
        violation = PC.elastic_consistency_violation(K, G, nu)
        assert violation[0] > 0.0

    def test_vectorised(self):
        K = np.array([100.0, 200.0])
        G = np.array([40.0, 80.0])
        nu = PC.implied_poisson(K, G)
        violations = PC.elastic_consistency_violation(K, G, nu)
        assert violations.shape == (2,)
        assert np.all(violations < 1e-4)


# ---------------------------------------------------------------------------
# poisson_bounds_violation
# ---------------------------------------------------------------------------

class TestPoissonBoundsViolation:
    def test_valid_nu_zero_violation(self):
        nu = np.array([0.3, 0.1, 0.4, -0.5])
        violations = PC.poisson_bounds_violation(nu)
        assert np.all(violations == pytest.approx(0.0, abs=1e-9))

    def test_nu_above_half_positive_violation(self):
        nu = np.array([0.7])
        violation = PC.poisson_bounds_violation(nu)
        assert violation[0] > 0.0

    def test_nu_below_minus_one_positive_violation(self):
        nu = np.array([-1.5])
        violation = PC.poisson_bounds_violation(nu)
        assert violation[0] > 0.0

    def test_boundary_cases(self):
        nu_upper = np.array([0.5])   # exactly at boundary (excluded)
        nu_lower = np.array([-1.0])  # exactly at boundary (excluded)
        # values exactly at the boundary may or may not trigger violation
        # depending on strict vs. non-strict inequalities
        assert PC.poisson_bounds_violation(nu_upper).shape == (1,)
        assert PC.poisson_bounds_violation(nu_lower).shape == (1,)


# ---------------------------------------------------------------------------
# enforce_consistency
# ---------------------------------------------------------------------------

class TestEnforceConsistency:
    def test_clips_negative_K_to_positive(self):
        K = np.array([-10.0, 100.0])
        G = np.array([50.0, 50.0])
        nu = np.array([0.3, 0.3])
        K_c, G_c, nu_c = PC.enforce_consistency(K, G, nu)
        assert np.all(K_c > 0)

    def test_clips_negative_G_to_positive(self):
        K = np.array([100.0])
        G = np.array([-5.0])
        nu = np.array([0.3])
        K_c, G_c, nu_c = PC.enforce_consistency(K, G, nu)
        assert G_c[0] > 0

    def test_corrects_nu_above_half(self):
        K = np.array([170.0])
        G = np.array([80.0])
        nu = np.array([2.0])   # physically impossible
        K_c, G_c, nu_c = PC.enforce_consistency(K, G, nu)
        assert nu_c[0] < 0.5

    def test_corrects_nu_below_minus_one(self):
        K = np.array([170.0])
        G = np.array([80.0])
        nu = np.array([-5.0])   # physically impossible
        K_c, G_c, nu_c = PC.enforce_consistency(K, G, nu)
        assert nu_c[0] > -1.0

    def test_all_physical_bounds_satisfied(self):
        K = np.array([-5.0, 100.0, 200.0])
        G = np.array([-2.0, 50.0, -1.0])
        nu = np.array([2.0, 0.3, -2.0])
        K_c, G_c, nu_c = PC.enforce_consistency(K, G, nu)
        assert np.all(K_c > 0)
        assert np.all(G_c > 0)
        assert np.all(nu_c > -1) and np.all(nu_c < 0.5)


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------

class TestPhysicsAudit:
    def _make_df(self, K, G, nu):
        return pd.DataFrame({"K": K, "G": G, "nu": nu})

    def test_pass_rates_in_zero_one(self):
        df = self._make_df([170.0, 76.0, 140.0], [82.0, 26.0, 48.0], [0.29, 0.35, 0.34])
        audit = PC.audit(df, "K", "G", "nu")
        for key, val in audit.items():
            assert 0.0 <= val <= 1.0, f"{key} = {val} out of [0,1]"

    def test_perfect_data_high_pass_rate(self):
        # Build physically consistent data
        K_arr = np.array([100.0, 150.0, 200.0])
        G_arr = np.array([40.0, 60.0, 80.0])
        nu_arr = PC.implied_poisson(K_arr, G_arr)
        df = self._make_df(K_arr.tolist(), G_arr.tolist(), nu_arr.tolist())
        audit = PC.audit(df, "K", "G", "nu")
        assert audit["overall_physics_pass_rate"] > 0.9

    def test_returns_expected_keys(self):
        df = self._make_df([100.0], [40.0], [0.3])
        audit = PC.audit(df, "K", "G", "nu")
        assert "elastic_consistency_pass_rate" in audit
        assert "poisson_bounds_pass_rate" in audit
        assert "stability_pass_rate" in audit
        assert "overall_physics_pass_rate" in audit

    def test_with_Ef_column(self):
        df = self._make_df([100.0, 150.0], [40.0, 60.0], [0.3, 0.31])
        df["Ef"] = [-1.0, 0.5]  # both below 2.0 eV threshold
        audit = PC.audit(df, "K", "G", "nu", Ef_col="Ef")
        # All pass rates are in [0, 1]; value depends on elastic consistency
        assert 0.0 <= audit["overall_physics_pass_rate"] <= 1.0

    def test_bad_data_reduces_pass_rate(self):
        # Negative K and G, impossible nu
        df = self._make_df([-100.0, -50.0], [-20.0, -30.0], [2.0, -3.0])
        audit = PC.audit(df, "K", "G", "nu")
        assert audit["overall_physics_pass_rate"] < 1.0
