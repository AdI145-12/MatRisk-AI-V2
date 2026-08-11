"""
test_gan.py — Tests for CostConstrainedInverseDesigner.

Uses the session-scoped tiny_material_model fixture so the surrogate model
is already trained — we only test the GAN-lite generation loop here.
Generation uses small populations/generations to keep runtime short.
"""
import numpy as np
import pandas as pd
import pytest

import matrisk_ai as mr


@pytest.fixture(scope="session")
def designer(tiny_material_model):
    """Session-scoped designer — builds its own synthetic element prices."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(4)
    elements = ["Fe", "Al", "Cu", "Ti", "Ni", "Cr", "Co", "Mn", "V", "Mo"]
    dates = pd.date_range("2020-01-01", periods=24, freq="ME")
    rows = []
    for el in elements:
        base_price = rng.uniform(1.0, 100.0)
        for d in dates:
            rows.append({
                "date": d, "element": el,
                "price_usd_per_kg": base_price * (1 + rng.normal(0, 0.05)),
            })
    ds5 = pd.DataFrame(rows)
    model, _ = tiny_material_model
    return mr.CostConstrainedInverseDesigner(model, ds5)


class TestCostConstrainedInverseDesigner:
    def test_returns_dataframe(self, designer):
        result = designer.generate(
            target_properties={"bulk_modulus_GPa": (100, 200)},
            cost_budget_per_kg=20.0,
            element_pool=["Fe", "Al", "Ti", "Cr"],
            population=10, generations=5, top_k=3, verbose=False,
        )
        assert isinstance(result, pd.DataFrame)

    def test_returns_top_k_rows(self, designer):
        top_k = 3
        result = designer.generate(
            target_properties={"bulk_modulus_GPa": (100, 200)},
            cost_budget_per_kg=20.0,
            element_pool=["Fe", "Al", "Ti"],
            population=10, generations=5, top_k=top_k, verbose=False,
        )
        assert len(result) == top_k

    def test_has_required_columns(self, designer):
        result = designer.generate(
            target_properties={"bulk_modulus_GPa": (100, 200)},
            cost_budget_per_kg=20.0,
            population=10, generations=5, verbose=False,
        )
        for col in ["composition", "fitness_score", "predicted_bulk_modulus_GPa",
                    "cost_usd_per_kg", "physically_valid", "within_budget"]:
            assert col in result.columns

    def test_physically_valid_column_is_bool(self, designer):
        result = designer.generate(
            target_properties={"bulk_modulus_GPa": (100, 200)},
            cost_budget_per_kg=20.0,
            population=10, generations=5, verbose=False,
        )
        assert result["physically_valid"].dtype == bool

    def test_within_budget_column_is_bool(self, designer):
        result = designer.generate(
            target_properties={"bulk_modulus_GPa": (100, 200)},
            cost_budget_per_kg=20.0,
            population=10, generations=5, verbose=False,
        )
        assert result["within_budget"].dtype == bool

    def test_fitness_scores_descending(self, designer):
        result = designer.generate(
            target_properties={"bulk_modulus_GPa": (100, 200)},
            cost_budget_per_kg=20.0,
            population=10, generations=5, verbose=False,
        )
        scores = result["fitness_score"].values
        assert np.all(scores[:-1] >= scores[1:]), "Fitness scores should be descending"

    def test_cost_column_positive(self, designer):
        result = designer.generate(
            target_properties={"bulk_modulus_GPa": (100, 200)},
            cost_budget_per_kg=20.0,
            population=10, generations=5, verbose=False,
        )
        assert (result["cost_usd_per_kg"] >= 0).all()

    def test_composition_cost_calculation(self, designer):
        comp = {"Fe": 0.5, "Al": 0.5}
        cost = designer._composition_cost(comp)
        assert cost > 0

    def test_random_composition_fractions_sum_to_one(self, designer):
        rng = np.random.default_rng(99)
        comp = designer._random_composition(["Fe", "Al", "Ti"], n_active=3, rng=rng)
        assert abs(sum(comp.values()) - 1.0) < 1e-9

    def test_mutate_preserves_positive_fractions(self, designer):
        rng = np.random.default_rng(77)
        comp = {"Fe": 0.6, "Al": 0.4}
        mutated = designer._mutate(comp, ["Fe", "Al", "Ti", "Cr"], rng)
        assert all(v > 0 for v in mutated.values())

    def test_mutate_fractions_sum_to_one(self, designer):
        rng = np.random.default_rng(77)
        comp = {"Fe": 0.6, "Al": 0.4}
        mutated = designer._mutate(comp, ["Fe", "Al", "Ti", "Cr"], rng)
        assert abs(sum(mutated.values()) - 1.0) < 1e-9

    def test_multiple_targets(self, designer):
        result = designer.generate(
            target_properties={
                "bulk_modulus_GPa": (150, 200),
                "shear_modulus_GPa": (60, 100),
            },
            cost_budget_per_kg=15.0,
            population=10, generations=5, verbose=False,
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
