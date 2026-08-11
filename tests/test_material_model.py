"""
test_material_model.py — Tests for MaterialPropertyModel.

Uses small synthetic data and conftest's tiny_material_model fixture.
We do NOT retrain on full DS1 in unit tests — only validate the interface,
featurisation, prediction outputs, and physics consistency.
"""
import numpy as np
import pandas as pd
import pytest

import matrisk_ai as mr


class TestMaterialPropertyModelTargets:
    def test_targets_match_benchmarks(self):
        model_targets = set(mr.MaterialPropertyModel.TARGETS)
        benchmark_targets = set(mr.MaterialPropertyModel.BENCHMARK_MAE.keys())
        assert model_targets == benchmark_targets

    def test_targets_list_has_four_properties(self):
        assert len(mr.MaterialPropertyModel.TARGETS) == 4

    def test_expected_targets_present(self):
        expected = {"formation_energy_per_atom_eV", "band_gap_eV",
                    "bulk_modulus_GPa", "shear_modulus_GPa"}
        assert expected == set(mr.MaterialPropertyModel.TARGETS)

    def test_benchmark_mae_all_positive(self):
        for prop, mae in mr.MaterialPropertyModel.BENCHMARK_MAE.items():
            assert mae > 0, f"{prop} benchmark MAE must be positive"


class TestMaterialPropertyModelInit:
    def test_init_empty_models(self):
        model = mr.MaterialPropertyModel()
        assert model.models == {}

    def test_init_empty_feature_cols(self):
        model = mr.MaterialPropertyModel()
        assert model.feature_cols == []


class TestMaterialPropertyModelFitPredict:
    """Tests using the session-scoped tiny_material_model fixture."""

    def test_fit_returns_material_model_results(self, tiny_material_model):
        # Just verify the fixture worked — no refit needed
        model, ds1 = tiny_material_model
        assert isinstance(model, mr.MaterialPropertyModel)

    def test_models_populated_after_fit(self, tiny_material_model):
        model, ds1 = tiny_material_model
        for target in mr.MaterialPropertyModel.TARGETS:
            assert target in model.models

    def test_feature_cols_populated_after_fit(self, tiny_material_model):
        model, ds1 = tiny_material_model
        assert len(model.feature_cols) > 0

    def test_predict_returns_dataframe(self, tiny_material_model):
        model, ds1 = tiny_material_model
        preds = model.predict(ds1.head(5))
        assert isinstance(preds, pd.DataFrame)

    def test_predict_has_correct_columns(self, tiny_material_model):
        model, ds1 = tiny_material_model
        preds = model.predict(ds1.head(3))
        for col in mr.MaterialPropertyModel.TARGETS:
            assert col in preds.columns

    def test_predict_bulk_modulus_positive(self, tiny_material_model):
        model, ds1 = tiny_material_model
        preds = model.predict(ds1.head(5))
        assert (preds["bulk_modulus_GPa"] > 0).all()

    def test_predict_shear_modulus_positive(self, tiny_material_model):
        model, ds1 = tiny_material_model
        preds = model.predict(ds1.head(5))
        assert (preds["shear_modulus_GPa"] > 0).all()

    def test_predict_poisson_ratio_implied_physical_range(self, tiny_material_model):
        model, ds1 = tiny_material_model
        preds = model.predict(ds1.head(5))
        assert "poisson_ratio_implied" in preds.columns
        assert (preds["poisson_ratio_implied"] > -1.0).all()
        assert (preds["poisson_ratio_implied"] < 0.5).all()

    def test_predict_from_composition_returns_series(self, tiny_material_model):
        model, ds1 = tiny_material_model
        comp = {"Fe": 0.5, "Ni": 0.5}
        pred = model.predict_from_composition(comp, crystal_system="cubic", category="Alloy")
        assert isinstance(pred, pd.Series)

    def test_predict_from_composition_has_all_targets(self, tiny_material_model):
        model, ds1 = tiny_material_model
        comp = {"Al": 0.7, "Ti": 0.3}
        pred = model.predict_from_composition(comp)
        for target in mr.MaterialPropertyModel.TARGETS:
            assert target in pred.index

    def test_predict_same_composition_returns_same_result(self, tiny_material_model):
        model, ds1 = tiny_material_model
        comp = {"Fe": 0.6, "Cr": 0.4}
        pred1 = model.predict_from_composition(comp)
        pred2 = model.predict_from_composition(comp)
        assert pred1["bulk_modulus_GPa"] == pytest.approx(pred2["bulk_modulus_GPa"])


class TestMaterialModelResults:
    def test_dataclass_creation(self):
        import pandas as pd
        result = mr.MaterialModelResults(
            mae={"bulk_modulus_GPa": 12.0, "shear_modulus_GPa": 10.0,
                 "band_gap_eV": 0.4, "formation_energy_per_atom_eV": 0.04},
            benchmark_target=mr.MaterialPropertyModel.BENCHMARK_MAE,
            physics_audit={"overall_physics_pass_rate": 0.97},
            feature_importance=pd.DataFrame({"feature": ["f1"], "importance": [0.5]})
        )
        assert result.mae["bulk_modulus_GPa"] == pytest.approx(12.0)
