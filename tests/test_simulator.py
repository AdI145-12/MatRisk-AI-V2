"""
test_simulator.py — Tests for MatRisk Lab game engine.

Covers: ScoringEngine, ScenarioEvent, SCENARIO_LIBRARY,
        InfrastructureAssetState, CommodityPositionState, MatRiskLabGame.

Uses the fitted credit model fixture + synthetic DS3/DS2 for the game engine.
"""
import numpy as np
import pandas as pd
import pytest

import matrisk_ai as mr


# ---------------------------------------------------------------------------
# ScoringEngine
# ---------------------------------------------------------------------------

class TestScoringEngine:
    def test_init_all_zero_scores(self):
        se = mr.ScoringEngine()
        assert all(v == 0 for v in se.scores.values())

    def test_total_is_zero_initially(self):
        se = mr.ScoringEngine()
        assert se.total == 0

    def test_score_portfolio_return_full_marks(self):
        se = mr.ScoringEngine()
        pts = se.score_portfolio_return(player_return=0.15, ai_benchmark_return=0.10)
        assert pts == 250

    def test_score_portfolio_return_near_benchmark(self):
        se = mr.ScoringEngine()
        pts = se.score_portfolio_return(player_return=0.10, ai_benchmark_return=0.10)
        assert pts == 190

    def test_score_portfolio_return_negative(self):
        se = mr.ScoringEngine()
        pts = se.score_portfolio_return(player_return=-0.05, ai_benchmark_return=0.10)
        assert pts == 0

    def test_score_portfolio_return_underperform(self):
        se = mr.ScoringEngine()
        pts = se.score_portfolio_return(player_return=0.05, ai_benchmark_return=0.10)
        assert pts == 90

    def test_score_risk_management_full_marks(self):
        se = mr.ScoringEngine()
        pts = se.score_risk_management(sharpe=1.5, max_drawdown=-0.10)
        assert pts == 250

    def test_score_risk_management_negative_sharpe(self):
        se = mr.ScoringEngine()
        pts = se.score_risk_management(sharpe=-0.5, max_drawdown=-0.50)
        assert pts == 0

    def test_score_risk_management_mid_range(self):
        se = mr.ScoringEngine()
        pts = se.score_risk_management(sharpe=0.6, max_drawdown=-0.20)
        assert pts == 180

    def test_score_material_science_perfect(self):
        se = mr.ScoringEngine()
        pts = se.score_material_science(correct_responses=5, total_scenarios=5)
        assert pts == 250

    def test_score_material_science_zero(self):
        se = mr.ScoringEngine()
        pts = se.score_material_science(correct_responses=0, total_scenarios=5)
        assert pts == 0

    def test_score_material_science_partial(self):
        se = mr.ScoringEngine()
        pts = se.score_material_science(correct_responses=3, total_scenarios=5)
        assert pts == 150

    def test_score_insurance_esg_full_marks(self):
        se = mr.ScoringEngine()
        pts = se.score_insurance_esg(loss_ratio_actual_vs_expected=1.0, esg_improved=True)
        assert pts == 250

    def test_score_insurance_esg_no_esg(self):
        se = mr.ScoringEngine()
        pts = se.score_insurance_esg(loss_ratio_actual_vs_expected=1.0, esg_improved=False)
        assert pts == 165

    def test_total_accumulates_correctly(self):
        se = mr.ScoringEngine()
        se.score_portfolio_return(0.15, 0.10)
        se.score_risk_management(1.5, -0.10)
        se.score_material_science(5, 5)
        se.score_insurance_esg(1.0, True)
        assert se.total == 1000

    def test_total_max_is_1000(self):
        se = mr.ScoringEngine()
        se.score_portfolio_return(1.0, 0.5)     # 250
        se.score_risk_management(2.0, -0.05)    # 250
        se.score_material_science(10, 10)       # 250
        se.score_insurance_esg(1.0, True)       # 250
        assert se.total == 1000


# ---------------------------------------------------------------------------
# ScenarioEvent and SCENARIO_LIBRARY
# ---------------------------------------------------------------------------

class TestScenarioLibrary:
    def test_library_not_empty(self):
        assert len(mr.SCENARIO_LIBRARY) > 0

    def test_all_values_are_scenario_events(self):
        for key, val in mr.SCENARIO_LIBRARY.items():
            assert isinstance(val, mr.ScenarioEvent), f"{key} is not a ScenarioEvent"

    def test_rare_earth_crisis_present(self):
        assert "rare_earth_crisis" in mr.SCENARIO_LIBRARY

    def test_steel_quality_shift_present(self):
        assert "steel_quality_shift" in mr.SCENARIO_LIBRARY

    def test_scenario_has_required_fields(self):
        for key, sc in mr.SCENARIO_LIBRARY.items():
            assert sc.name, f"{key}: name must be non-empty"
            assert sc.material_trigger, f"{key}: material_trigger must be non-empty"
            assert sc.optimal_response, f"{key}: optimal_response must be non-empty"

    def test_price_shock_pct_values_finite(self):
        for key, sc in mr.SCENARIO_LIBRARY.items():
            for commodity, shock in sc.price_shock_pct.items():
                assert np.isfinite(shock), f"{key}/{commodity}: shock must be finite"


# ---------------------------------------------------------------------------
# InfrastructureAssetState + CommodityPositionState dataclasses
# ---------------------------------------------------------------------------

class TestDataclasses:
    def test_infrastructure_asset_state_creation(self):
        asset = mr.InfrastructureAssetState(
            asset_id="BR001", asset_type="Beam", material="Steel (A36)",
            loan_outstanding_M=50.0, condition_rating=7,
            insurance_premium_K_yr=200.0, rul_years=30.0,
        )
        assert asset.asset_id == "BR001"
        assert asset.rul_years == pytest.approx(30.0)

    def test_commodity_position_state_creation(self):
        pos = mr.CommodityPositionState(commodity="Steel_HRC", position=100.0,
                                         entry_price=500.0, pnl=0.0)
        assert pos.commodity == "Steel_HRC"
        assert pos.position == pytest.approx(100.0)

    def test_commodity_position_default_zero(self):
        pos = mr.CommodityPositionState(commodity="Copper")
        assert pos.position == 0.0
        assert pos.entry_price == 0.0
        assert pos.pnl == 0.0


# ---------------------------------------------------------------------------
# MatRiskLabGame — run_campaign_level with fitted credit model
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def game_setup():
    """Session-scoped game setup — builds its own synthetic data."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(2)
    n = 30
    materials = ["Steel (A36)", "Reinforced Concrete", "Prestressed Concrete",
                 "Steel (A588 Weathering)", "Timber"]
    bridge_types = ["Beam", "Arch", "Suspension", "Truss"]
    corrosion_envs = ["Marine", "Urban", "Rural", "Industrial"]
    ds3 = pd.DataFrame({
        "bridge_id": [f"BR{i:04d}" for i in range(n)],
        "bridge_type": rng.choice(bridge_types, n),
        "material": rng.choice(materials, n),
        "location": [f"City_{i % 5}" for i in range(n)],
        "age_years": rng.uniform(5, 80, n),
        "condition_rating": rng.integers(1, 10, n),
        "corrosion_rate_mm_yr": rng.uniform(0.01, 0.5, n),
        "adt": rng.integers(100, 50000, n),
        "remaining_thickness_mm": rng.uniform(5, 30, n),
        "original_thickness_mm": rng.uniform(25, 40, n),
        "fatigue_cycles_millions": rng.uniform(0.1, 10.0, n),
        "corrosion_environment": rng.choice(corrosion_envs, n),
        "loan_outstanding_M": rng.uniform(1, 100, n),
        "insurance_premium_K_yr": rng.uniform(50, 500, n),
        "structurally_deficient": rng.choice([0, 1], n, p=[0.7, 0.3]),
        "last_inspection_date": pd.date_range("2018-01-01", periods=n, freq="ME"),
    })

    rng2 = np.random.default_rng(5)
    n_f = 50
    ds6 = pd.DataFrame({
        "failure_id": [f"F{i:04d}" for i in range(n_f)],
        "material": rng2.choice(materials, n_f),
        "structure_type": rng2.choice(["Bridge", "Building", "Pipeline", "Power Plant"], n_f),
        "event_year": rng2.integers(2000, 2023, n_f),
        "repair_cost_USD": rng2.lognormal(11, 1.5, n_f),
        "loss_ratio": np.clip(rng2.beta(2, 5, n_f), 0.05, 1.0),
        "failure_mode": rng2.choice(["corrosion", "fatigue", "overload", "impact"], n_f),
    })

    rng3 = np.random.default_rng(1)
    commodities = ["Steel_HRC", "Aluminium", "Copper"]
    dates = pd.date_range("2020-01-01", periods=50, freq="B")
    rows = []
    for c in commodities:
        prices = 100 * np.cumprod(1 + rng3.normal(0, 0.01, len(dates)))
        for i, d in enumerate(dates):
            close = prices[i]
            rows.append({"date": d, "commodity": c, "close": close,
                         "open": close, "high": close, "low": close, "volume": 1000})
    ds2 = pd.DataFrame(rows).sort_values(["commodity", "date"]).reset_index(drop=True)

    credit_model = mr.InfrastructureCreditRiskModel()
    credit_model.fit(ds3, ds6, verbose=False)
    game = mr.MatRiskLabGame(credit_model, ds3, ds2, seed=99)
    return game, credit_model, ds3, ds2


class TestMatRiskLabGame:
    def test_run_campaign_level_returns_dict(self, game_setup):
        game, credit_model, ds3, ds2 = game_setup
        game.scoring = mr.ScoringEngine()
        result = game.run_campaign_level(level=1, n_assets=2, n_commodities=1, verbose=False)
        assert isinstance(result, dict)

    def test_result_has_required_keys(self, game_setup):
        game, credit_model, ds3, ds2 = game_setup
        game.scoring = mr.ScoringEngine()
        result = game.run_campaign_level(level=1, n_assets=2, n_commodities=1, verbose=False)
        for key in ["level", "player_return", "ai_return", "scores", "total_score"]:
            assert key in result

    def test_total_score_in_valid_range(self, game_setup):
        game, credit_model, ds3, ds2 = game_setup
        game.scoring = mr.ScoringEngine()
        result = game.run_campaign_level(level=1, n_assets=2, n_commodities=1, verbose=False)
        assert 0 <= result["total_score"] <= 1000

    def test_avg_pd_in_zero_one(self, game_setup):
        game, credit_model, ds3, ds2 = game_setup
        game.scoring = mr.ScoringEngine()
        result = game.run_campaign_level(level=1, n_assets=2, n_commodities=1, verbose=False)
        assert 0.0 <= result["avg_portfolio_PD_5y"] <= 1.0

    def test_scores_dict_has_four_categories(self, game_setup):
        game, credit_model, ds3, ds2 = game_setup
        game.scoring = mr.ScoringEngine()
        result = game.run_campaign_level(level=1, n_assets=2, n_commodities=1, verbose=False)
        assert len(result["scores"]) == 4
