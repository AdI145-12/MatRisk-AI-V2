"""
test_features.py — Extended tests for Magpie-lite feature engineering.

Covers: parse_formula, magpie_lite_features, build_magpie_feature_frame,
        ELEMENT_PROPERTIES constants.
"""
import numpy as np
import pandas as pd
import pytest

import matrisk_ai as mr


# ---------------------------------------------------------------------------
# parse_formula
# ---------------------------------------------------------------------------

class TestParseFormula:
    def test_binary_oxide(self):
        comp = mr.parse_formula("Fe2O3")
        assert comp["Fe"] == pytest.approx(2.0)
        assert comp["O"] == pytest.approx(3.0)

    def test_single_element_no_number(self):
        assert mr.parse_formula("Cu") == {"Cu": 1.0}

    def test_fractional_stoichiometry(self):
        comp = mr.parse_formula("Fe0.5Ni0.5")
        assert comp["Fe"] == pytest.approx(0.5)
        assert comp["Ni"] == pytest.approx(0.5)

    def test_ternary_alloy(self):
        comp = mr.parse_formula("Ta3Au3H2")
        assert comp["Ta"] == pytest.approx(3.0)
        assert comp["Au"] == pytest.approx(3.0)
        assert comp["H"] == pytest.approx(2.0)

    def test_returns_dict(self):
        result = mr.parse_formula("Al2O3")
        assert isinstance(result, dict)

    def test_empty_string_returns_empty_or_no_error(self):
        # Should not raise; may return empty dict
        result = mr.parse_formula("")
        assert isinstance(result, dict)

    def test_unknown_element_still_parses(self):
        # Elements not in ELEMENT_PROPERTIES but valid formula tokens
        comp = mr.parse_formula("Xe")
        assert "Xe" in comp

    def test_total_counts_positive(self):
        comp = mr.parse_formula("Fe3C")
        total = sum(comp.values())
        assert total == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# magpie_lite_features
# ---------------------------------------------------------------------------

class TestMagpiteLiteFeatures:
    EXPECTED_FEATURE_KEYS = [
        "magpie_mean_atomic_mass", "magpie_std_atomic_mass",
        "magpie_min_atomic_mass", "magpie_max_atomic_mass",
        "magpie_range_atomic_mass",
        "magpie_mean_electronegativity", "magpie_n_elements",
        "magpie_mean_atomic_fraction",
    ]

    def test_returns_dict(self):
        feats = mr.magpie_lite_features("Fe2O3")
        assert isinstance(feats, dict)

    def test_all_values_finite(self):
        feats = mr.magpie_lite_features("NiAl")
        assert all(np.isfinite(v) for v in feats.values())

    def test_expected_keys_present(self):
        feats = mr.magpie_lite_features("Cu3Au")
        for key in self.EXPECTED_FEATURE_KEYS:
            assert key in feats, f"Missing feature: {key}"

    def test_n_elements_correct(self):
        feats = mr.magpie_lite_features("Fe2O3")
        assert feats["magpie_n_elements"] == pytest.approx(2.0)

    def test_single_element_std_is_zero(self):
        feats = mr.magpie_lite_features("Fe")
        # std of a single-element composition should be 0
        assert feats["magpie_std_atomic_mass"] == pytest.approx(0.0, abs=1e-9)

    def test_different_formulas_give_different_features(self):
        fe = mr.magpie_lite_features("Fe")
        al = mr.magpie_lite_features("Al")
        assert fe != al

    def test_unknown_formula_returns_zeros_not_nan(self):
        feats = mr.magpie_lite_features("Xx")  # unknown element
        assert all(np.isfinite(v) for v in feats.values())

    def test_mean_fraction_single_element(self):
        feats = mr.magpie_lite_features("Cu")
        assert feats["magpie_mean_atomic_fraction"] == pytest.approx(1.0)

    def test_mean_fraction_binary(self):
        feats = mr.magpie_lite_features("FeCo")
        assert feats["magpie_mean_atomic_fraction"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# build_magpie_feature_frame
# ---------------------------------------------------------------------------

class TestBuildMagpieFeatureFrame:
    def test_returns_dataframe(self):
        formulas = pd.Series(["Fe2O3", "Al2O3", "TiO2"])
        result = mr.build_magpie_feature_frame(formulas)
        assert isinstance(result, pd.DataFrame)

    def test_correct_number_of_rows(self):
        formulas = pd.Series(["Fe2O3", "Al2O3", "TiO2", "NiAl"])
        result = mr.build_magpie_feature_frame(formulas)
        assert len(result) == 4

    def test_no_nan_values(self):
        formulas = pd.Series(["Fe2O3", "Cu3Au", "WC", "SiC"])
        result = mr.build_magpie_feature_frame(formulas)
        assert not result.isnull().any().any()

    def test_preserves_index(self):
        formulas = pd.Series(["Fe", "Al"], index=[10, 20])
        result = mr.build_magpie_feature_frame(formulas)
        assert list(result.index) == [10, 20]


# ---------------------------------------------------------------------------
# ELEMENT_PROPERTIES table
# ---------------------------------------------------------------------------

class TestElementProperties:
    def test_iron_present(self):
        assert "Fe" in mr.ELEMENT_PROPERTIES

    def test_copper_atomic_mass(self):
        # Cu: Z=29, mass=63.546
        props = mr.ELEMENT_PROPERTIES["Cu"]
        assert props[1] == pytest.approx(63.546, rel=1e-3)

    def test_all_values_are_tuples_of_length_7(self):
        for el, props in mr.ELEMENT_PROPERTIES.items():
            assert len(props) == 7, f"{el}: expected 7 properties"

    def test_electronegativity_noble_gas_is_zero(self):
        # Noble gases (He, Ne, Ar) have EN=0 in Pauling scale
        assert mr.ELEMENT_PROPERTIES["He"][2] == pytest.approx(0.0)
