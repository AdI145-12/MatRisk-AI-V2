"""
conftest.py — shared pytest fixtures for MatRisk AI test suite.

All fixtures use SMALL synthetic DataFrames so that:
- No DS1-DS6 datasets are required (safe for CI on a clean checkout)
- Tests run in seconds (no model training on large data)
- Each fixture is independently representative of the real data schema
"""
import numpy as np
import pandas as pd
import pytest

import matrisk_ai as mr


# ---------------------------------------------------------------------------
# Synthetic DS1 — Material properties (small, stratifiable)
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_ds1() -> pd.DataFrame:
    """20-row synthetic material properties DataFrame (DS1 schema)."""
    rng = np.random.default_rng(0)
    n = 20
    crystal_systems = ["cubic", "hexagonal", "tetragonal", "orthorhombic"]
    categories = ["Alloy", "Oxide", "Ceramic", "Pure Metal"]
    formulas = [
        "Fe2O3", "Al2O3", "TiO2", "CrN", "NiAl", "Cu3Au", "FeCo",
        "MnSi", "V2O5", "MoS2", "ZnO", "CoFe2O4", "BaTiO3", "SiC",
        "WC", "TiN", "AlN", "CuZn", "FeNi", "CrMn",
    ]
    df = pd.DataFrame({
        "formula": formulas[:n],
        "crystal_system": rng.choice(crystal_systems, n),
        "category": rng.choice(categories, n),
        "spacegroup_number": rng.integers(1, 230, n),
        "n_elements": rng.integers(1, 4, n),
        "nsites": rng.integers(2, 16, n),
        "volume_A3": rng.uniform(30, 200, n),
        "density_g_cm3": rng.uniform(2.0, 12.0, n),
        "formation_energy_per_atom_eV": rng.uniform(-4.0, 0.5, n),
        "band_gap_eV": rng.uniform(0.0, 6.0, n),
        "bulk_modulus_GPa": rng.uniform(50, 300, n),
        "shear_modulus_GPa": rng.uniform(20, 150, n),
        "poisson_ratio": rng.uniform(0.1, 0.45, n),
    })
    return df


# ---------------------------------------------------------------------------
# Synthetic DS2 — Commodity prices
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_ds2() -> pd.DataFrame:
    """Synthetic commodity price time series (DS2 schema)."""
    rng = np.random.default_rng(1)
    commodities = ["Steel_HRC", "Aluminium", "Copper"]
    dates = pd.date_range("2020-01-01", periods=50, freq="B")
    rows = []
    for c in commodities:
        prices = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(dates)))
        for i, d in enumerate(dates):
            close = prices[i]
            rows.append({
                "date": d, "commodity": c, "close": close,
                "open": close * (1 + rng.normal(0, 0.002)),
                "high": close * (1 + abs(rng.normal(0, 0.005))),
                "low": close * (1 - abs(rng.normal(0, 0.005))),
                "volume": rng.integers(1000, 100000),
                "daily_return": rng.normal(0, 0.01),
                "return_5d": rng.normal(0, 0.02),
                "return_21d": rng.normal(0, 0.04),
                "volatility_5d_ann": abs(rng.normal(0.15, 0.05)),
                "volatility_21d_ann": abs(rng.normal(0.18, 0.05)),
                "volatility_63d_ann": abs(rng.normal(0.20, 0.05)),
                "bollinger_z": rng.normal(0, 1),
                "rsi_14": rng.uniform(20, 80),
                "macd": rng.normal(0, 0.5),
                "macd_signal": rng.normal(0, 0.4),
                "momentum_10d": rng.normal(0, 0.02),
                "momentum_21d": rng.normal(0, 0.04),
                "term_spread": rng.normal(0.02, 0.01),
            })
    return pd.DataFrame(rows).sort_values(["commodity", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Synthetic DS3 — Infrastructure bridges
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_ds3() -> pd.DataFrame:
    """Synthetic bridge dataset (DS3 schema)."""
    rng = np.random.default_rng(2)
    n = 30
    materials = ["Steel (A36)", "Reinforced Concrete", "Prestressed Concrete",
                 "Steel (A588 Weathering)", "Timber"]
    bridge_types = ["Beam", "Arch", "Suspension", "Truss"]
    corrosion_envs = ["Marine", "Urban", "Rural", "Industrial"]
    df = pd.DataFrame({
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
    return df


# ---------------------------------------------------------------------------
# Synthetic DS4 — Cross-domain features
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_ds4() -> pd.DataFrame:
    """Synthetic cross-domain feature dataset (DS4 schema)."""
    rng = np.random.default_rng(3)
    commodities = ["Steel_HRC", "Aluminium", "Copper"]
    dates = pd.date_range("2020-01-01", periods=50, freq="B")
    rows = []
    for c in commodities:
        for d in dates:
            rows.append({
                "date": d, "commodity": c,
                "mqi": rng.uniform(0.3, 0.9),
                "mqi_5d_trend": rng.normal(0, 0.01),
                "mqi_21d_trend": rng.normal(0, 0.02),
                "mqi_63d_trend": rng.normal(0, 0.03),
                "supply_disruption_prob": rng.uniform(0, 0.5),
                "substitution_elasticity": rng.uniform(0.1, 0.9),
                "green_premium_per_kg": rng.uniform(0.0, 2.0),
                "herfindahl_index": rng.uniform(0.1, 0.9),
                "carbon_intensity_virgin": rng.uniform(1.0, 10.0),
                "carbon_intensity_recycled": rng.uniform(0.3, 3.0),
            })
    return pd.DataFrame(rows).sort_values(["commodity", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Synthetic DS5 — Element prices
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_ds5() -> pd.DataFrame:
    """Synthetic element price dataset (DS5 schema)."""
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
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Synthetic DS6 — Historical failures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_ds6() -> pd.DataFrame:
    """Synthetic historical failure dataset (DS6 schema)."""
    rng = np.random.default_rng(5)
    n = 50
    materials = ["Steel (A36)", "Reinforced Concrete", "Prestressed Concrete",
                 "Steel (A588 Weathering)", "Timber"]
    structure_types = ["Bridge", "Building", "Pipeline", "Power Plant"]
    df = pd.DataFrame({
        "failure_id": [f"F{i:04d}" for i in range(n)],
        "material": rng.choice(materials, n),
        "structure_type": rng.choice(structure_types, n),
        "event_year": rng.integers(2000, 2023, n),
        "repair_cost_USD": rng.lognormal(11, 1.5, n),   # realistic USD range
        "loss_ratio": np.clip(rng.beta(2, 5, n), 0.05, 1.0),
        "failure_mode": rng.choice(["corrosion", "fatigue", "overload", "impact"], n),
    })
    return df


# ---------------------------------------------------------------------------
# Minimal MaterialPropertyModel (fit on small synthetic data, cached)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def tiny_material_model():
    """
    A MaterialPropertyModel fit on a 20-row synthetic dataset.
    Fit is done once per session and shared across all tests that need it.
    n_splits=2 to match the small dataset size.
    """
    rng = np.random.default_rng(0)
    n = 20
    crystal_systems = ["cubic", "hexagonal", "tetragonal", "orthorhombic"]
    categories = ["Alloy", "Oxide", "Ceramic", "Pure Metal"]
    formulas = [
        "Fe2O3", "Al2O3", "TiO2", "CrN", "NiAl", "Cu3Au", "FeCo",
        "MnSi", "V2O5", "MoS2", "ZnO", "CoFe2O4", "BaTiO3", "SiC",
        "WC", "TiN", "AlN", "CuZn", "FeNi", "CrMn",
    ]
    ds1 = pd.DataFrame({
        "formula": formulas[:n],
        "crystal_system": list(crystal_systems) * (n // len(crystal_systems)) + crystal_systems[:(n % len(crystal_systems))],
        "category": rng.choice(categories, n),
        "spacegroup_number": rng.integers(1, 230, n),
        "n_elements": rng.integers(1, 4, n),
        "nsites": rng.integers(2, 16, n),
        "volume_A3": rng.uniform(30, 200, n),
        "density_g_cm3": rng.uniform(2.0, 12.0, n),
        "formation_energy_per_atom_eV": rng.uniform(-4.0, 0.5, n),
        "band_gap_eV": rng.uniform(0.0, 6.0, n),
        "bulk_modulus_GPa": rng.uniform(50, 300, n),
        "shear_modulus_GPa": rng.uniform(20, 150, n),
        "poisson_ratio": rng.uniform(0.1, 0.45, n),
    })
    model = mr.MaterialPropertyModel()
    model.fit(ds1, n_splits=2, verbose=False)
    return model, ds1
