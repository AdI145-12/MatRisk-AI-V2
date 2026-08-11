"""
test_data_loaders.py — Tests for MatRiskDataLoader.

Uses monkeypatching to test loader behavior without the real datasets.
Also validates schema requirements (required columns, parse_dates, sort order).
"""
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path

import matrisk_ai as mr


# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------

class TestDataPaths:
    def test_data_dir_is_path(self):
        assert isinstance(mr.DATA_DIR, Path)

    def test_output_dir_is_path(self):
        assert isinstance(mr.OUTPUT_DIR, Path)

    def test_output_dir_exists(self):
        """OUTPUT_DIR should be created on import."""
        assert mr.OUTPUT_DIR.exists()

    def test_dataset_paths_are_under_data_dir(self):
        for ds_path in [mr.DS1_MATERIAL_PROPERTIES, mr.DS2_COMMODITY_PRICES,
                        mr.DS3_INFRASTRUCTURE_BRIDGES, mr.DS4_CROSSDOMAIN_FEATURES,
                        mr.DS5_ELEMENT_PRICES, mr.DS6_HISTORICAL_FAILURES]:
            assert ds_path.parent == mr.DATA_DIR


# ---------------------------------------------------------------------------
# MatRiskDataLoader — validate schema assertions
# ---------------------------------------------------------------------------

class TestMatRiskDataLoaderSchemaAssertions:
    """
    These tests verify that the loaders enforce the documented column requirements.
    We patch pd.read_csv to inject our own DataFrames.
    """

    def _make_ds1_minimal(self):
        return pd.DataFrame({
            "formula": ["Fe2O3"], "bulk_modulus_GPa": [170.0],
            "shear_modulus_GPa": [80.0], "poisson_ratio": [0.29],
        })

    def test_load_material_properties_passes_with_required_columns(self):
        mock_df = self._make_ds1_minimal()
        with patch("pandas.read_csv", return_value=mock_df):
            result = mr.MatRiskDataLoader.load_material_properties()
        assert isinstance(result, pd.DataFrame)

    def test_load_material_properties_fails_without_formula(self):
        mock_df = pd.DataFrame({"bulk_modulus_GPa": [170.0], "shear_modulus_GPa": [80.0],
                                "poisson_ratio": [0.29]})
        with patch("pandas.read_csv", return_value=mock_df):
            with pytest.raises(AssertionError):
                mr.MatRiskDataLoader.load_material_properties()

    def test_load_material_properties_fails_without_bulk_modulus(self):
        mock_df = pd.DataFrame({
            "formula": ["Fe2O3"], "shear_modulus_GPa": [80.0], "poisson_ratio": [0.29]
        })
        with patch("pandas.read_csv", return_value=mock_df):
            with pytest.raises(AssertionError):
                mr.MatRiskDataLoader.load_material_properties()

    def test_load_commodity_prices_returns_sorted(self, synthetic_ds2):
        with patch("pandas.read_csv", return_value=synthetic_ds2.copy()):
            result = mr.MatRiskDataLoader.load_commodity_prices()
        # Check sorted by commodity then date
        for commodity in result["commodity"].unique():
            dates = result[result["commodity"] == commodity]["date"].values
            assert list(dates) == sorted(dates), f"{commodity} dates not sorted"

    def test_load_crossdomain_features_returns_sorted(self, synthetic_ds4):
        with patch("pandas.read_csv", return_value=synthetic_ds4.copy()):
            result = mr.MatRiskDataLoader.load_crossdomain_features()
        for commodity in result["commodity"].unique():
            dates = result[result["commodity"] == commodity]["date"].values
            assert list(dates) == sorted(dates)

    def test_load_infrastructure_bridges_returns_dataframe(self, synthetic_ds3):
        with patch("pandas.read_csv", return_value=synthetic_ds3.copy()):
            result = mr.MatRiskDataLoader.load_infrastructure_bridges()
        assert isinstance(result, pd.DataFrame)

    def test_load_element_prices_returns_dataframe(self, synthetic_ds5):
        with patch("pandas.read_csv", return_value=synthetic_ds5.copy()):
            result = mr.MatRiskDataLoader.load_element_prices()
        assert isinstance(result, pd.DataFrame)

    def test_load_historical_failures_returns_dataframe(self, synthetic_ds6):
        with patch("pandas.read_csv", return_value=synthetic_ds6.copy()):
            result = mr.MatRiskDataLoader.load_historical_failures()
        assert isinstance(result, pd.DataFrame)


# ---------------------------------------------------------------------------
# Banner / utility functions
# ---------------------------------------------------------------------------

class TestBannerUtility:
    def test_banner_does_not_raise(self, capsys):
        mr._banner("TEST BANNER")
        captured = capsys.readouterr()
        assert "TEST BANNER" in captured.out

    def test_banner_uses_equals_signs(self, capsys):
        mr._banner("CHECK")
        captured = capsys.readouterr()
        assert "=" * 10 in captured.out


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

class TestModuleConstants:
    def test_formula_token_regex_matches_elements(self):
        import re
        pattern = mr._FORMULA_TOKEN
        matches = pattern.findall("Fe2O3")
        assert ("Fe", "2") in matches
        assert ("O", "3") in matches

    def test_data_dir_name_is_correct(self):
        assert mr.DATA_DIR.name == "matrisk_extracted"

    def test_output_dir_name_is_correct(self):
        assert mr.OUTPUT_DIR.name == "matrisk_outputs"
