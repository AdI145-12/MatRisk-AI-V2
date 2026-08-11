"""
test_credit.py — Tests for InfrastructureCreditRiskModel.

Uses synthetic DS3/DS6 DataFrames — no real datasets required.
The model is fit on small data (30 bridges, 50 failures) to keep runtime short.
"""
import numpy as np
import pandas as pd
import pytest

import matrisk_ai as mr


# ---------------------------------------------------------------------------
# InfrastructureCreditRiskModel — fit + portfolio
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fitted_credit_model(synthetic_ds3, synthetic_ds6):
    """Fit a credit model once for all tests in this module."""
    model = mr.InfrastructureCreditRiskModel()
    result = model.fit(synthetic_ds3, synthetic_ds6, verbose=False)
    return model, result, synthetic_ds3


class TestInfrastructureCreditRiskModelFit:
    def test_returns_credit_risk_result(self, synthetic_ds3, synthetic_ds6):
        model = mr.InfrastructureCreditRiskModel()
        result = model.fit(synthetic_ds3, synthetic_ds6, verbose=False)
        assert isinstance(result, mr.CreditRiskResult)

    def test_concordance_index_in_range(self, synthetic_ds3, synthetic_ds6):
        model = mr.InfrastructureCreditRiskModel()
        result = model.fit(synthetic_ds3, synthetic_ds6, verbose=False)
        assert 0.0 <= result.concordance_index <= 1.0

    def test_portfolio_has_required_columns(self, synthetic_ds3, synthetic_ds6):
        model = mr.InfrastructureCreditRiskModel()
        result = model.fit(synthetic_ds3, synthetic_ds6, verbose=False)
        for col in ["bridge_id", "PD_5y", "PD_10y", "LGD", "EAD_M",
                    "EL_5y_M", "EL_10y_M", "risk_grade"]:
            assert col in result.portfolio.columns

    def test_portfolio_pd_in_zero_one(self, synthetic_ds3, synthetic_ds6):
        model = mr.InfrastructureCreditRiskModel()
        result = model.fit(synthetic_ds3, synthetic_ds6, verbose=False)
        assert result.portfolio["PD_5y"].between(0.0, 1.0).all()
        assert result.portfolio["PD_10y"].between(0.0, 1.0).all()

    def test_portfolio_lgd_in_zero_one(self, synthetic_ds3, synthetic_ds6):
        model = mr.InfrastructureCreditRiskModel()
        result = model.fit(synthetic_ds3, synthetic_ds6, verbose=False)
        assert result.portfolio["LGD"].between(0.0, 1.0).all()

    def test_portfolio_el_nonnegative(self, synthetic_ds3, synthetic_ds6):
        model = mr.InfrastructureCreditRiskModel()
        result = model.fit(synthetic_ds3, synthetic_ds6, verbose=False)
        assert (result.portfolio["EL_5y_M"] >= 0).all()
        assert (result.portfolio["EL_10y_M"] >= 0).all()

    def test_pd_10y_geq_pd_5y(self, synthetic_ds3, synthetic_ds6):
        """10-year PD should be >= 5-year PD (monotonicity)."""
        model = mr.InfrastructureCreditRiskModel()
        result = model.fit(synthetic_ds3, synthetic_ds6, verbose=False)
        assert (result.portfolio["PD_10y"] >= result.portfolio["PD_5y"] - 1e-6).all()

    def test_risk_grade_categories(self, synthetic_ds3, synthetic_ds6):
        model = mr.InfrastructureCreditRiskModel()
        result = model.fit(synthetic_ds3, synthetic_ds6, verbose=False)
        valid_grades = {"Investment Grade", "Speculative Grade", "High Risk"}
        actual_grades = set(result.portfolio["risk_grade"].dropna().unique())
        assert actual_grades.issubset(valid_grades)

    def test_lgd_table_populated(self, synthetic_ds3, synthetic_ds6):
        model = mr.InfrastructureCreditRiskModel()
        model.fit(synthetic_ds3, synthetic_ds6, verbose=False)
        assert len(model.lgd_table) > 0


class TestInfrastructureCreditRiskModelScoreSingle:
    def test_score_single_asset_returns_dict(self, synthetic_ds3, synthetic_ds6):
        model = mr.InfrastructureCreditRiskModel()
        model.fit(synthetic_ds3, synthetic_ds6, verbose=False)
        asset_row = synthetic_ds3.iloc[0]
        scored = model.score_single_asset(asset_row)
        assert isinstance(scored, dict)

    def test_score_single_asset_keys(self, synthetic_ds3, synthetic_ds6):
        model = mr.InfrastructureCreditRiskModel()
        model.fit(synthetic_ds3, synthetic_ds6, verbose=False)
        asset_row = synthetic_ds3.iloc[0]
        scored = model.score_single_asset(asset_row)
        for key in ["PD_5y", "LGD", "EAD_M", "EL_5y_M"]:
            assert key in scored

    def test_score_pd_in_range(self, synthetic_ds3, synthetic_ds6):
        model = mr.InfrastructureCreditRiskModel()
        model.fit(synthetic_ds3, synthetic_ds6, verbose=False)
        asset_row = synthetic_ds3.iloc[0]
        scored = model.score_single_asset(asset_row)
        assert 0.0 <= scored["PD_5y"] <= 1.0

    def test_el_5y_m_nonnegative(self, synthetic_ds3, synthetic_ds6):
        model = mr.InfrastructureCreditRiskModel()
        model.fit(synthetic_ds3, synthetic_ds6, verbose=False)
        asset_row = synthetic_ds3.iloc[0]
        scored = model.score_single_asset(asset_row)
        assert scored["EL_5y_M"] >= 0.0


# ---------------------------------------------------------------------------
# CreditRiskResult dataclass
# ---------------------------------------------------------------------------

class TestCreditRiskResultDataclass:
    def test_creation(self):
        dummy_portfolio = pd.DataFrame({"bridge_id": ["BR001"], "PD_5y": [0.1]})
        result = mr.CreditRiskResult(
            concordance_index=0.72,
            portfolio=dummy_portfolio,
        )
        assert result.concordance_index == pytest.approx(0.72)
        assert len(result.portfolio) == 1
