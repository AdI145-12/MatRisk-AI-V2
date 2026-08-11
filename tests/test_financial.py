"""
test_financial.py — Tests for financial analytics modules.

Covers:
- CommoditySignalEngine.prepare(), ablation_study() structure
- InsuranceCatastropheModel.fit_and_simulate() with synthetic failures
- ESGModule.carbon_intensity_summary(), substitution_impact(), green_bond_eligibility()
- BacktestResult and CatModelResult dataclasses

Uses synthetic DataFrames from conftest.py — no real datasets required.
"""
import numpy as np
import pandas as pd
import pytest

import matrisk_ai as mr


# ---------------------------------------------------------------------------
# CommoditySignalEngine
# ---------------------------------------------------------------------------

class TestCommoditySignalEngine:
    def test_prepare_returns_merged_df(self, synthetic_ds2, synthetic_ds4):
        engine = mr.CommoditySignalEngine()
        merged = engine.prepare(synthetic_ds2, synthetic_ds4)
        assert isinstance(merged, pd.DataFrame)
        assert len(merged) > 0

    def test_prepare_adds_fwd_return_column(self, synthetic_ds2, synthetic_ds4):
        engine = mr.CommoditySignalEngine()
        merged = engine.prepare(synthetic_ds2, synthetic_ds4)
        assert "fwd_return_21d" in merged.columns

    def test_prepare_adds_interaction_term(self, synthetic_ds2, synthetic_ds4):
        engine = mr.CommoditySignalEngine()
        merged = engine.prepare(synthetic_ds2, synthetic_ds4)
        assert "mqi_x_term_spread" in merged.columns

    def test_merged_stored_in_engine(self, synthetic_ds2, synthetic_ds4):
        engine = mr.CommoditySignalEngine()
        engine.prepare(synthetic_ds2, synthetic_ds4)
        assert engine.merged is not None

    def test_traditional_features_list_not_empty(self):
        assert len(mr.CommoditySignalEngine.TRADITIONAL_FEATURES) > 0

    def test_material_features_list_not_empty(self):
        assert len(mr.CommoditySignalEngine.MATERIAL_FEATURES) > 0

    def test_ablation_study_returns_dataframe(self, synthetic_ds2, synthetic_ds4):
        engine = mr.CommoditySignalEngine()
        engine.prepare(synthetic_ds2, synthetic_ds4)
        result = engine.ablation_study(commodity="Steel_HRC")
        assert isinstance(result, pd.DataFrame)

    def test_ablation_study_has_expected_columns(self, synthetic_ds2, synthetic_ds4):
        engine = mr.CommoditySignalEngine()
        engine.prepare(synthetic_ds2, synthetic_ds4)
        result = engine.ablation_study(commodity="Steel_HRC")
        for col in ["variant", "sharpe", "hit_rate", "max_drawdown", "cum_return"]:
            assert col in result.columns

    def test_ablation_study_has_three_variants(self, synthetic_ds2, synthetic_ds4):
        engine = mr.CommoditySignalEngine()
        engine.prepare(synthetic_ds2, synthetic_ds4)
        result = engine.ablation_study(commodity="Steel_HRC")
        assert len(result) == 3

    def test_ablation_hit_rate_in_zero_one(self, synthetic_ds2, synthetic_ds4):
        engine = mr.CommoditySignalEngine()
        engine.prepare(synthetic_ds2, synthetic_ds4)
        result = engine.ablation_study(commodity="Steel_HRC")
        assert result["hit_rate"].between(0.0, 1.0).all()


# ---------------------------------------------------------------------------
# BacktestResult dataclass
# ---------------------------------------------------------------------------

class TestBacktestResult:
    def test_dataclass_creation(self):
        br = mr.BacktestResult(
            sharpe=1.2, hit_rate=0.55, max_drawdown=-0.08,
            cum_return=0.35, equity_curve=pd.Series(dtype=float)
        )
        assert br.sharpe == pytest.approx(1.2)
        assert br.hit_rate == pytest.approx(0.55)

    def test_empty_equity_curve_allowed(self):
        br = mr.BacktestResult(0, 0, 0, 0, pd.Series(dtype=float))
        assert len(br.equity_curve) == 0


# ---------------------------------------------------------------------------
# InsuranceCatastropheModel
# ---------------------------------------------------------------------------

class TestInsuranceCatastropheModel:
    def test_fit_returns_cat_model_result(self, synthetic_ds6):
        cat = mr.InsuranceCatastropheModel()
        result = cat.fit_and_simulate(synthetic_ds6, verbose=False)
        assert isinstance(result, mr.CatModelResult)

    def test_lambda_positive(self, synthetic_ds6):
        cat = mr.InsuranceCatastropheModel()
        result = cat.fit_and_simulate(synthetic_ds6, verbose=False)
        assert result.lambda_per_year > 0

    def test_expected_loss_positive(self, synthetic_ds6):
        cat = mr.InsuranceCatastropheModel()
        result = cat.fit_and_simulate(synthetic_ds6, verbose=False, n_years=1000)
        assert result.expected_annual_loss >= 0.0

    def test_var99_geq_var95(self, synthetic_ds6):
        cat = mr.InsuranceCatastropheModel()
        result = cat.fit_and_simulate(synthetic_ds6, verbose=False, n_years=1000)
        assert result.var_99 >= result.var_95

    def test_tvar995_geq_var99(self, synthetic_ds6):
        cat = mr.InsuranceCatastropheModel()
        result = cat.fit_and_simulate(synthetic_ds6, verbose=False, n_years=1000)
        assert result.tvar_995 >= result.var_99

    def test_simulated_losses_correct_length(self, synthetic_ds6):
        cat = mr.InsuranceCatastropheModel()
        n_years = 500
        result = cat.fit_and_simulate(synthetic_ds6, verbose=False, n_years=n_years)
        assert len(result.simulated_losses) == n_years

    def test_filter_by_structure_type(self, synthetic_ds6):
        cat = mr.InsuranceCatastropheModel()
        result = cat.fit_and_simulate(synthetic_ds6, structure_type="Bridge", verbose=False, n_years=500)
        assert isinstance(result, mr.CatModelResult)

    def test_cat_result_has_all_fields(self, synthetic_ds6):
        cat = mr.InsuranceCatastropheModel()
        result = cat.fit_and_simulate(synthetic_ds6, verbose=False, n_years=500)
        assert hasattr(result, "lambda_per_year")
        assert hasattr(result, "severity_mu")
        assert hasattr(result, "severity_sigma")
        assert hasattr(result, "expected_annual_loss")
        assert hasattr(result, "var_95")
        assert hasattr(result, "var_99")
        assert hasattr(result, "tvar_995")
        assert hasattr(result, "simulated_losses")


# ---------------------------------------------------------------------------
# ESGModule
# ---------------------------------------------------------------------------

class TestESGModule:
    def test_carbon_intensity_summary_returns_df(self, synthetic_ds4):
        esg = mr.ESGModule()
        summary = esg.carbon_intensity_summary(synthetic_ds4)
        assert isinstance(summary, pd.DataFrame)

    def test_carbon_intensity_summary_has_required_columns(self, synthetic_ds4):
        esg = mr.ESGModule()
        summary = esg.carbon_intensity_summary(synthetic_ds4)
        for col in ["commodity", "carbon_intensity_virgin", "carbon_intensity_recycled",
                    "carbon_reduction_pct"]:
            assert col in summary.columns

    def test_carbon_reduction_pct_reasonable(self, synthetic_ds4):
        esg = mr.ESGModule()
        summary = esg.carbon_intensity_summary(synthetic_ds4)
        # Reduction pct can be negative if recycled > virgin (edge case)
        # but should be finite
        assert not summary["carbon_reduction_pct"].isnull().any()

    def test_substitution_impact_returns_dict(self, synthetic_ds4):
        esg = mr.ESGModule()
        result = esg.substitution_impact(synthetic_ds4, "Steel_HRC", tonnage=1000.0)
        assert isinstance(result, dict)

    def test_substitution_impact_has_required_keys(self, synthetic_ds4):
        esg = mr.ESGModule()
        result = esg.substitution_impact(synthetic_ds4, "Steel_HRC")
        for key in ["commodity", "tonnage", "co2_saved_kg",
                    "additional_cost_usd", "cost_per_tonne_co2_avoided"]:
            assert key in result

    def test_substitution_impact_co2_is_finite(self, synthetic_ds4):
        esg = mr.ESGModule()
        result = esg.substitution_impact(synthetic_ds4, "Copper")
        assert np.isfinite(result["co2_saved_kg"])

    def test_green_bond_eligible_when_thresholds_met(self):
        esg = mr.ESGModule()
        assert esg.green_bond_eligibility(esg_score_improvement=1.0, carbon_reduction_pct=25.0) is True

    def test_green_bond_not_eligible_low_reduction(self):
        esg = mr.ESGModule()
        assert esg.green_bond_eligibility(esg_score_improvement=1.0, carbon_reduction_pct=10.0) is False

    def test_green_bond_not_eligible_no_esg_improvement(self):
        esg = mr.ESGModule()
        assert esg.green_bond_eligibility(esg_score_improvement=0.0, carbon_reduction_pct=30.0) is False

    def test_green_bond_not_eligible_negative_esg(self):
        esg = mr.ESGModule()
        assert esg.green_bond_eligibility(esg_score_improvement=-1.0, carbon_reduction_pct=30.0) is False
