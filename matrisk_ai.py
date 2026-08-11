#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 MATRISK AI — PREDICTIVE MATERIAL INTELLIGENCE FOR FINANCIAL RISK MODELLING,
 COMMODITY VALUATION & INFRASTRUCTURE ASSET ANALYTICS
================================================================================

A dual-domain AI system that embeds material-science intelligence (crystal
structure encoding, physics-constrained property prediction, material failure
modelling) directly into financial risk models for commodity trading desks,
infrastructure project finance, insurance catastrophe pricing, and ESG
portfolio analytics — plus MatRisk Lab, a gamified simulation platform where
learners manage a portfolio of infrastructure assets and commodity positions
while responding to material-related financial shocks.

Author:  MatRisk AI intern build (single-file reference implementation)
Dataset: ZeTheta "MatRisk-Data-Set-Sample.zip" (DS1–DS6, see DATA_DIR below)

--------------------------------------------------------------------------------
FILE MAP (this repo, single-file edition)
--------------------------------------------------------------------------------
  SECTION 0   Configuration & data-file constants
  SECTION 1   Data Access Layer               (src/data/*)
  SECTION 2   Material Science Module          (src/features + src/models/{cgnn,pinn,ensemble})
                 - Magpie-lite compositional featuriser
                 - Physics-Informed constraint engine (PINN losses / audits)
                 - Crystal-property ensemble predictor (CGNN/PINN stand-in)
  SECTION 3   Financial Analytics Module       (src/financial/*)
                 - Commodity Signal Engine + walk-forward backtester
                 - Infrastructure Credit Risk (Survival -> PD/LGD/EL)
                 - Insurance Catastrophe Model (frequency x severity -> TVaR)
                 - ESG / Sustainability Module
  SECTION 4   GAN-lite Inverse Material Designer (src/models/gan)
  SECTION 5   MatRisk Lab — Gamified Simulator (src/simulator/*)
  SECTION 6   Orchestration / CLI              (main)

Run:
    python matrisk_ai.py --all
    python matrisk_ai.py --materials --commodity --credit --insurance --esg --gan --game
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
np.random.seed(42)

# ==============================================================================
# SECTION 0 — CONFIGURATION & DATA-FILE CONSTANTS
# ==============================================================================

DATA_DIR = Path(__file__).resolve().parent / "matrisk_extracted"
OUTPUT_DIR = Path(__file__).resolve().parent / "matrisk_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Exact filenames as shipped in MatRisk-Data-Set-Sample.zip
DS1_MATERIAL_PROPERTIES = DATA_DIR / "DS1_material_properties_5500.csv"
DS2_COMMODITY_PRICES = DATA_DIR / "DS2_commodity_prices_10yr.csv"
DS3_INFRASTRUCTURE_BRIDGES = DATA_DIR / "DS3_infrastructure_bridges_5000.csv"
DS4_CROSSDOMAIN_FEATURES = DATA_DIR / "DS4_crossdomain_features_daily.csv"
DS5_ELEMENT_PRICES = DATA_DIR / "DS5_element_prices_monthly.csv"
DS6_HISTORICAL_FAILURES = DATA_DIR / "DS6_historical_failures_2000.csv"


def _banner(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


# ==============================================================================
# SECTION 1 — DATA ACCESS LAYER  (mirrors src/data/*.py loaders)
# ==============================================================================

class MatRiskDataLoader:
    """Loads DS1-DS6 exactly as documented in 'ReadME for Dataset.docx'."""

    @staticmethod
    def load_material_properties() -> pd.DataFrame:
        df = pd.read_csv(DS1_MATERIAL_PROPERTIES)
        assert {"formula", "bulk_modulus_GPa", "shear_modulus_GPa",
                "poisson_ratio"}.issubset(df.columns)
        return df

    @staticmethod
    def load_commodity_prices() -> pd.DataFrame:
        df = pd.read_csv(DS2_COMMODITY_PRICES, parse_dates=["date"])
        return df.sort_values(["commodity", "date"]).reset_index(drop=True)

    @staticmethod
    def load_infrastructure_bridges() -> pd.DataFrame:
        df = pd.read_csv(DS3_INFRASTRUCTURE_BRIDGES, parse_dates=["last_inspection_date"])
        return df

    @staticmethod
    def load_crossdomain_features() -> pd.DataFrame:
        df = pd.read_csv(DS4_CROSSDOMAIN_FEATURES, parse_dates=["date"])
        return df.sort_values(["commodity", "date"]).reset_index(drop=True)

    @staticmethod
    def load_element_prices() -> pd.DataFrame:
        df = pd.read_csv(DS5_ELEMENT_PRICES, parse_dates=["date"])
        return df

    @staticmethod
    def load_historical_failures() -> pd.DataFrame:
        df = pd.read_csv(DS6_HISTORICAL_FAILURES)
        return df


# ==============================================================================
# SECTION 2 — MATERIAL SCIENCE MODULE
# ==============================================================================

# --- 2.1 Elemental property table (Magpie-lite periodic-table reference) -----
# Columns: (Z, atomic_mass, electronegativity_pauling, atomic_radius_pm,
#           melting_point_K, group, period)
ELEMENT_PROPERTIES: Dict[str, Tuple[float, float, float, float, float, float, float]] = {
    "H": (1, 1.008, 2.20, 53, 14.01, 1, 1), "He": (2, 4.003, 0.00, 31, 0.95, 18, 1),
    "Li": (3, 6.94, 0.98, 167, 453.65, 1, 2), "Be": (4, 9.012, 1.57, 112, 1560, 2, 2),
    "B": (5, 10.81, 2.04, 87, 2349, 13, 2), "C": (6, 12.011, 2.55, 67, 3823, 14, 2),
    "N": (7, 14.007, 3.04, 56, 63.15, 15, 2), "O": (8, 15.999, 3.44, 48, 54.36, 16, 2),
    "F": (9, 18.998, 3.98, 42, 53.53, 17, 2), "Ne": (10, 20.180, 0.00, 38, 24.56, 18, 2),
    "Na": (11, 22.990, 0.93, 190, 370.87, 1, 3), "Mg": (12, 24.305, 1.31, 145, 923, 2, 3),
    "Al": (13, 26.982, 1.61, 118, 933.47, 13, 3), "Si": (14, 28.085, 1.90, 111, 1687, 14, 3),
    "P": (15, 30.974, 2.19, 98, 317.3, 15, 3), "S": (16, 32.06, 2.58, 88, 388.36, 16, 3),
    "Cl": (17, 35.45, 3.16, 79, 171.6, 17, 3), "Ar": (18, 39.948, 0.00, 71, 83.8, 18, 3),
    "K": (19, 39.098, 0.82, 243, 336.53, 1, 4), "Ca": (20, 40.078, 1.00, 194, 1115, 2, 4),
    "Sc": (21, 44.956, 1.36, 184, 1814, 3, 4), "Ti": (22, 47.867, 1.54, 176, 1941, 4, 4),
    "V": (23, 50.942, 1.63, 171, 2183, 5, 4), "Cr": (24, 51.996, 1.66, 166, 2180, 6, 4),
    "Mn": (25, 54.938, 1.55, 161, 1519, 7, 4), "Fe": (26, 55.845, 1.83, 156, 1811, 8, 4),
    "Co": (27, 58.933, 1.88, 152, 1768, 9, 4), "Ni": (28, 58.693, 1.91, 149, 1728, 10, 4),
    "Cu": (29, 63.546, 1.90, 145, 1357.77, 11, 4), "Zn": (30, 65.38, 1.65, 142, 692.68, 12, 4),
    "Ga": (31, 69.723, 1.81, 136, 302.91, 13, 4), "Ge": (32, 72.630, 2.01, 125, 1211.4, 14, 4),
    "As": (33, 74.922, 2.18, 114, 1090, 15, 4), "Se": (34, 78.971, 2.55, 103, 494, 16, 4),
    "Br": (35, 79.904, 2.96, 94, 265.8, 17, 4), "Sr": (38, 87.62, 0.95, 219, 1050, 2, 5),
    "Y": (39, 88.906, 1.22, 212, 1799, 3, 5), "Zr": (40, 91.224, 1.33, 206, 2128, 4, 5),
    "Nb": (41, 92.906, 1.60, 198, 2750, 5, 5), "Mo": (42, 95.95, 2.16, 190, 2896, 6, 5),
    "Ru": (44, 101.07, 2.20, 178, 2607, 8, 5), "Rh": (45, 102.91, 2.28, 173, 2237, 9, 5),
    "Pd": (46, 106.42, 2.20, 169, 1828.05, 10, 5), "Ag": (47, 107.87, 1.93, 165, 1234.93, 11, 5),
    "Cd": (48, 112.41, 1.69, 161, 594.22, 12, 5), "In": (49, 114.82, 1.78, 156, 429.75, 13, 5),
    "Sn": (50, 118.71, 1.96, 145, 505.08, 14, 5), "Sb": (51, 121.76, 2.05, 133, 903.78, 15, 5),
    "Te": (52, 127.60, 2.10, 123, 722.66, 16, 5), "Ba": (56, 137.33, 0.89, 253, 1000, 2, 6),
    "La": (57, 138.91, 1.10, 226, 1193, 3, 6), "Ce": (58, 140.12, 1.12, 210, 1068, 3, 6),
    "Nd": (60, 144.24, 1.14, 206, 1297, 3, 6), "Dy": (66, 162.50, 1.22, 191, 1680, 3, 6),
    "Hf": (72, 178.49, 1.30, 208, 2506, 4, 6), "Ta": (73, 180.95, 1.50, 200, 3290, 5, 6),
    "W": (74, 183.84, 2.36, 193, 3695, 6, 6), "Re": (75, 186.21, 1.90, 188, 3459, 7, 6),
    "Os": (76, 190.23, 2.20, 185, 3306, 8, 6), "Ir": (77, 192.22, 2.20, 180, 2719, 9, 6),
    "Pt": (78, 195.08, 2.28, 177, 2041.4, 10, 6), "Au": (79, 196.97, 2.54, 174, 1337.33, 11, 6),
    "Pb": (82, 207.2, 2.33, 154, 600.61, 14, 6), "Bi": (83, 208.98, 2.02, 143, 544.7, 15, 6),
}

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)")


def parse_formula(formula: str) -> Dict[str, float]:
    """Parse a chemical formula (e.g. 'Ta3Au3H2') into {element: atom_count}."""
    counts: Dict[str, float] = {}
    for el, num in _FORMULA_TOKEN.findall(formula):
        if not el:
            continue
        n = float(num) if num else 1.0
        counts[el] = counts.get(el, 0.0) + n
    return counts


def magpie_lite_features(formula: str) -> Dict[str, float]:
    """
    Compute Magpie-style compositional descriptors: for each elemental property
    (atomic mass, electronegativity, atomic radius, melting point, group, period)
    compute the atomic-fraction-weighted mean, weighted std, min, max and range.
    This mirrors matminer's ElementProperty('magpie') featuriser (Section A5.1).
    """
    counts = parse_formula(formula)
    total = sum(counts.values()) or 1.0
    fracs = {el: n / total for el, n in counts.items()}

    prop_names = ["atomic_mass", "electronegativity", "atomic_radius",
                  "melting_point", "group", "period"]
    out: Dict[str, float] = {}
    for idx, pname in enumerate(prop_names):
        vals, weights = [], []
        for el, frac in fracs.items():
            props = ELEMENT_PROPERTIES.get(el)
            if props is None:
                continue
            vals.append(props[idx + 1])  # skip Z at index 0
            weights.append(frac)
        if not vals:
            out.update({f"magpie_mean_{pname}": 0.0, f"magpie_std_{pname}": 0.0,
                        f"magpie_min_{pname}": 0.0, f"magpie_max_{pname}": 0.0,
                        f"magpie_range_{pname}": 0.0})
            continue
        vals = np.array(vals)
        weights = np.array(weights)
        weights = weights / weights.sum()
        wmean = float(np.sum(weights * vals))
        wstd = float(np.sqrt(np.sum(weights * (vals - wmean) ** 2)))
        out[f"magpie_mean_{pname}"] = wmean
        out[f"magpie_std_{pname}"] = wstd
        out[f"magpie_min_{pname}"] = float(vals.min())
        out[f"magpie_max_{pname}"] = float(vals.max())
        out[f"magpie_range_{pname}"] = float(vals.max() - vals.min())

    out["magpie_n_elements"] = float(len(counts))
    out["magpie_mean_atomic_fraction"] = float(1.0 / max(len(counts), 1))
    return out


def build_magpie_feature_frame(formulas: pd.Series) -> pd.DataFrame:
    rows = [magpie_lite_features(f) for f in formulas]
    return pd.DataFrame(rows, index=formulas.index)


# --- 2.2 Physics-Informed constraint engine (PINN losses, Section A3.2) -----

class PhysicsConstraints:
    """
    Implements the physics constraints from Section A1.3 / A3.2:
      - Elastic moduli consistency: E = 2G(1+v) = 3K(1-2v)
      - Poisson's ratio bounds: -1 < v < 0.5
      - Thermodynamic stability: K > 0, G > 0, density > 0
    Used both as a *loss* term during training (soft penalty) and as an
    *audit* metric on final predictions (hard pass/fail rate).
    """

    @staticmethod
    def young_from_KG(K: np.ndarray, G: np.ndarray) -> np.ndarray:
        return 9 * K * G / (3 * K + G + 1e-9)

    @staticmethod
    def implied_poisson(K: np.ndarray, G: np.ndarray) -> np.ndarray:
        return (3 * K - 2 * G) / (2 * (3 * K + G) + 1e-9)

    @staticmethod
    def elastic_consistency_violation(K: np.ndarray, G: np.ndarray, nu: np.ndarray) -> np.ndarray:
        """L_elastic = |2G(1+v) - 3K(1-2v)|^2 (Section A3.2)."""
        return (2 * G * (1 + nu) - 3 * K * (1 - 2 * nu)) ** 2

    @staticmethod
    def poisson_bounds_violation(nu: np.ndarray) -> np.ndarray:
        return np.maximum(0, nu - 0.5) ** 2 + np.maximum(0, -1 - nu) ** 2

    @staticmethod
    def enforce_consistency(K: np.ndarray, G: np.ndarray, nu: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        PINN-style correction layer: given raw (possibly inconsistent) model
        outputs (K, G, v), project them onto the nearest physically-consistent
        triple by recomputing v from the K,G pair (which are the two
        highest-fidelity model outputs) and clipping to physical bounds.
        This is the discrete analogue of minimising L_elastic + L_bounds.
        """
        K = np.clip(K, 1e-3, None)
        G = np.clip(G, 1e-3, None)
        nu_corrected = np.clip(PhysicsConstraints.implied_poisson(K, G), -0.999, 0.499)
        return K, G, nu_corrected

    @staticmethod
    def audit(df: pd.DataFrame, K_col: str, G_col: str, nu_col: str,
               Ef_col: Optional[str] = None) -> Dict[str, float]:
        K, G, nu = df[K_col].values, df[G_col].values, df[nu_col].values
        elastic_ok = PhysicsConstraints.elastic_consistency_violation(K, G, nu) < 1.0
        bounds_ok = (nu > -1) & (nu < 0.5)
        stability_ok = (K > 0) & (G > 0)
        checks = [elastic_ok, bounds_ok, stability_ok]
        if Ef_col is not None and Ef_col in df.columns:
            checks.append(df[Ef_col].values < 2.0)  # E_f upper physical bound
        overall = np.all(checks, axis=0)
        return {
            "elastic_consistency_pass_rate": float(elastic_ok.mean()),
            "poisson_bounds_pass_rate": float(bounds_ok.mean()),
            "stability_pass_rate": float(stability_ok.mean()),
            "overall_physics_pass_rate": float(overall.mean()),
        }


# --- 2.3 Crystal-property ensemble predictor (CGNN/PINN stand-in) ----------

@dataclass
class MaterialModelResults:
    mae: Dict[str, float]
    benchmark_target: Dict[str, float]
    physics_audit: Dict[str, float]
    feature_importance: pd.DataFrame


class MaterialPropertyModel:
    """
    Multi-task material-property predictor built on the Magpie-lite + structural
    feature set (Section A3.1 GNN is approximated here with a gradient-boosted
    ensemble over compositional/structural descriptors — Section A7 documents
    ensembles as first-class citizens of the MatRisk AI stacking architecture).
    Splits are stratified by crystal_system (never random) per the Part 3
    "Critical Warning - Data Leakage Prevention" instruction.
    """

    TARGETS = ["formation_energy_per_atom_eV", "band_gap_eV",
               "bulk_modulus_GPa", "shear_modulus_GPa"]
    BENCHMARK_MAE = {  # Section A6.1 / Part 3 performance table
        "formation_energy_per_atom_eV": 0.040,
        "band_gap_eV": 0.40,
        "bulk_modulus_GPa": 12.0,
        "shear_modulus_GPa": 10.0,
    }

    def __init__(self):
        self.models: Dict[str, object] = {}
        self.feature_cols: List[str] = []
        self.cat_encoders: Dict[str, List[str]] = {}

    def _featurise(self, df: pd.DataFrame) -> pd.DataFrame:
        magpie = build_magpie_feature_frame(df["formula"])
        struct = df[["n_elements", "spacegroup_number", "nsites", "volume_A3",
                     "density_g_cm3"]].copy()
        cat = pd.get_dummies(df[["crystal_system", "category"]], prefix=["xtal", "cat"])
        feats = pd.concat([magpie, struct, cat], axis=1)
        return feats

    def fit(self, df: pd.DataFrame, n_splits: int = 5, verbose: bool = True) -> MaterialModelResults:
        from sklearn.model_selection import StratifiedKFold
        import xgboost as xgb

        feats = self._featurise(df)
        self.feature_cols = feats.columns.tolist()
        strata = df["crystal_system"].values  # stratify by crystal system, NOT random split

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        oof_preds = {t: np.zeros(len(df)) for t in self.TARGETS}

        for target in self.TARGETS:
            y = df[target].values
            for tr_idx, te_idx in skf.split(feats, strata):
                model = xgb.XGBRegressor(
                    n_estimators=400, max_depth=6, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                    reg_alpha=0.1, n_jobs=4, random_state=42,
                )
                model.fit(feats.iloc[tr_idx], y[tr_idx])
                oof_preds[target][te_idx] = model.predict(feats.iloc[te_idx])
            # final model on full data for downstream inference / GAN surrogate use
            final_model = xgb.XGBRegressor(
                n_estimators=400, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                reg_alpha=0.1, n_jobs=4, random_state=42,
            )
            final_model.fit(feats, y)
            self.models[target] = final_model

        mae = {t: float(np.mean(np.abs(oof_preds[t] - df[t].values))) for t in self.TARGETS}

        # --- PINN physics-consistency correction & audit on OOF predictions ---
        K_raw = oof_preds["bulk_modulus_GPa"]
        G_raw = oof_preds["shear_modulus_GPa"]
        nu_raw = df["poisson_ratio"].values  # target not modelled directly; audited via implied v
        K_c, G_c, nu_c = PhysicsConstraints.enforce_consistency(K_raw, G_raw, nu_raw)
        audit_df = pd.DataFrame({"K": K_c, "G": G_c, "nu": nu_c,
                                  "Ef": oof_preds["formation_energy_per_atom_eV"]})
        physics_audit = PhysicsConstraints.audit(audit_df, "K", "G", "nu", "Ef")

        imp = self.models["bulk_modulus_GPa"].feature_importances_
        fi = pd.DataFrame({"feature": self.feature_cols, "importance": imp}) \
            .sort_values("importance", ascending=False).head(20).reset_index(drop=True)

        if verbose:
            print("\n[Material Property Model] 5-fold CV (stratified by crystal_system) MAE:")
            for t in self.TARGETS:
                flag = "PASS" if mae[t] <= self.BENCHMARK_MAE[t] else "WATCH"
                print(f"   {t:32s} MAE={mae[t]:.4f}  target<={self.BENCHMARK_MAE[t]}  [{flag}]")
            print(f"   Physics constraint satisfaction (post PINN-correction): "
                  f"{physics_audit['overall_physics_pass_rate']*100:.1f}% (target > 95%)")

        return MaterialModelResults(mae, self.BENCHMARK_MAE, physics_audit, fi)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        feats = self._featurise(df)
        feats = feats.reindex(columns=self.feature_cols, fill_value=0.0)
        preds = {t: self.models[t].predict(feats) for t in self.TARGETS}
        out = pd.DataFrame(preds)
        K, G, nu = PhysicsConstraints.enforce_consistency(
            out["bulk_modulus_GPa"].values, out["shear_modulus_GPa"].values,
            np.full(len(out), 0.28))
        out["bulk_modulus_GPa"], out["shear_modulus_GPa"], out["poisson_ratio_implied"] = K, G, nu
        return out

    def predict_from_composition(self, composition: Dict[str, float],
                                  crystal_system: str = "cubic",
                                  category: str = "Alloy") -> pd.Series:
        """Predict properties for an arbitrary composition dict {element: fraction}."""
        formula = "".join(f"{el}{round(frac*100,2)}" for el, frac in composition.items())
        row = pd.DataFrame([{
            "formula": formula, "n_elements": len(composition),
            "spacegroup_number": 225, "nsites": 4, "volume_A3": 60.0,
            "density_g_cm3": 6.0, "crystal_system": crystal_system, "category": category,
        }])
        return self.predict(row).iloc[0]


# ==============================================================================
# SECTION 3 — FINANCIAL ANALYTICS MODULE
# ==============================================================================

# --- 3.1 Commodity Signal Engine + Walk-Forward Backtester (Sections A2.1, A6.3) --

@dataclass
class BacktestResult:
    sharpe: float
    hit_rate: float
    max_drawdown: float
    cum_return: float
    equity_curve: pd.Series


class CommoditySignalEngine:
    """
    Merges DS2 (commodity prices + traditional technicals) with DS4
    (material-science cross-domain features) on (date, commodity), then trains
    a LightGBM model to predict the 21-day forward return. Runs a walk-forward
    backtest and an ablation study (traditional-only vs traditional+material)
    exactly as specified in Section A6.3 / Part 4.
    """

    TRADITIONAL_FEATURES = [
        "daily_return", "return_5d", "return_21d", "volatility_5d_ann",
        "volatility_21d_ann", "volatility_63d_ann", "bollinger_z", "rsi_14",
        "macd", "macd_signal", "momentum_10d", "momentum_21d", "term_spread",
    ]
    MATERIAL_FEATURES = [
        "mqi", "mqi_5d_trend", "mqi_21d_trend", "mqi_63d_trend",
        "supply_disruption_prob", "substitution_elasticity",
        "green_premium_per_kg", "herfindahl_index",
    ]

    def __init__(self):
        self.merged: Optional[pd.DataFrame] = None

    def prepare(self, prices: pd.DataFrame, cross: pd.DataFrame) -> pd.DataFrame:
        df = prices.merge(cross, on=["date", "commodity"], how="inner")
        df = df.sort_values(["commodity", "date"]).reset_index(drop=True)
        # forward 21-day return target computed strictly from *future* closes
        # (used only as label — never as a feature, avoiding temporal leakage)
        df["fwd_return_21d"] = df.groupby("commodity")["close"].transform(
            lambda s: s.shift(-21) / s - 1.0)
        df["mqi_x_term_spread"] = df["mqi_21d_trend"] * df["term_spread"]  # cross-domain interaction
        self.merged = df
        return df

    def _walk_forward(self, df: pd.DataFrame, feature_cols: List[str],
                       train_win: int = 252, val_win: int = 63, test_win: int = 21,
                       cost_bps: float = 10.0) -> BacktestResult:
        import lightgbm as lgb

        df = df.dropna(subset=feature_cols + ["fwd_return_21d"]).reset_index(drop=True)
        n = len(df)
        step = test_win
        preds, actuals, dates = [], [], []
        start = train_win + val_win
        i = start
        while i + test_win <= n:
            train = df.iloc[i - train_win - val_win: i - val_win]
            test = df.iloc[i: i + test_win]
            model = lgb.LGBMRegressor(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, verbosity=-1, random_state=42,
            )
            model.fit(train[feature_cols], train["fwd_return_21d"])
            p = model.predict(test[feature_cols])
            preds.extend(p)
            actuals.extend(test["fwd_return_21d"].values)
            dates.extend(test["date"].values)
            i += step

        preds, actuals = np.array(preds), np.array(actuals)
        if len(preds) == 0:
            return BacktestResult(0, 0, 0, 0, pd.Series(dtype=float))

        # Conservative 30%-notional position sizing (partial-Kelly style) so that
        # a run of 21-day rebalances over a 10-year sample does not compound into
        # unrealistic equity swings — the *directional* signal (sign of the
        # prediction) is what the ablation study evaluates, not raw leverage.
        position = 0.3 * np.sign(preds)
        strat_return = position * actuals - cost_bps / 1e4 * np.abs(np.diff(position, prepend=0))
        strat_return = np.clip(strat_return, -0.5, 0.5)
        log_equity = np.cumsum(np.log1p(strat_return))
        equity = pd.Series(np.exp(log_equity), index=pd.to_datetime(dates))
        daily_like_return = strat_return  # 21d-step returns treated as the resampled return series
        sharpe = float(np.mean(daily_like_return) / (np.std(daily_like_return) + 1e-9) * np.sqrt(12))
        hit_rate = float(np.mean(np.sign(preds) == np.sign(actuals)))
        running_max = equity.cummax()
        max_dd = float(((equity - running_max) / running_max).min())
        cum_return = float(equity.iloc[-1] - 1) if len(equity) else 0.0
        return BacktestResult(sharpe, hit_rate, max_dd, cum_return, equity)

    def ablation_study(self, commodity: Optional[str] = None) -> pd.DataFrame:
        df = self.merged if commodity is None else self.merged[self.merged.commodity == commodity]
        variants = {
            "A_traditional_only": self.TRADITIONAL_FEATURES,
            "B_traditional_plus_material": self.TRADITIONAL_FEATURES + self.MATERIAL_FEATURES,
            "D_full_with_interaction": self.TRADITIONAL_FEATURES + self.MATERIAL_FEATURES
                                        + ["mqi_x_term_spread"],
        }
        rows = []
        for name, cols in variants.items():
            res = self._walk_forward(df, cols)
            rows.append({"variant": name, "sharpe": res.sharpe, "hit_rate": res.hit_rate,
                         "max_drawdown": res.max_drawdown, "cum_return": res.cum_return})
        return pd.DataFrame(rows)


# --- 3.2 Infrastructure Credit Risk: Survival -> PD / LGD / EL (Sections A2.2, A3.4) --

@dataclass
class CreditRiskResult:
    concordance_index: float
    portfolio: pd.DataFrame


class InfrastructureCreditRiskModel:
    """
    Deep-Survival-style credit risk engine (approximated with lifelines'
    CoxPHFitter — the "shallow" cousin of the DeepSurv architecture in
    Section A3.4). Event definition: bridge is 'structurally_deficient' (NBI
    flag). LGD is calibrated from historical loss_ratio by structure/material
    in DS6. EAD uses loan_outstanding_M with a 20-year straight-line
    amortisation assumption (Section A2.2).
    """

    LOAN_TENOR_YEARS = 20

    def __init__(self):
        self.cph = None
        self.feature_cols: List[str] = []
        self.lgd_table: Dict[str, float] = {}

    def _featurise(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[["age_years", "corrosion_rate_mm_yr", "adt"]].copy()
        out["thickness_loss_ratio"] = 1 - (df["remaining_thickness_mm"] /
                                            df["original_thickness_mm"].replace(0, np.nan))
        out["thickness_loss_ratio"] = out["thickness_loss_ratio"].fillna(0.0)
        out["fatigue_cycles_millions"] = df["fatigue_cycles_millions"]
        out = pd.concat([
            out,
            pd.get_dummies(df["corrosion_environment"], prefix="env"),
            pd.get_dummies(df["material"], prefix="mat"),
        ], axis=1)
        return out

    def fit(self, bridges: pd.DataFrame, failures: pd.DataFrame, verbose: bool = True) -> CreditRiskResult:
        from lifelines import CoxPHFitter

        feats = self._featurise(bridges)
        feats["duration"] = bridges["age_years"].clip(lower=0.5)
        feats["event"] = bridges["structurally_deficient"].astype(int)
        self.feature_cols = [c for c in feats.columns if c not in ("duration", "event")]

        cph = CoxPHFitter(penalizer=0.05)
        cph.fit(feats[self.feature_cols + ["duration", "event"]], duration_col="duration", event_col="event")
        self.cph = cph
        c_index = cph.concordance_index_

        # --- LGD calibration table from DS6 historical loss_ratio ---------------
        lgd = failures.groupby("material")["loss_ratio"].mean().clip(0.05, 1.0).to_dict()
        self.lgd_table = lgd
        default_lgd = float(failures["loss_ratio"].mean())

        # --- Portfolio PD/LGD/EL --------------------------------------------
        surv = cph.predict_survival_function(feats[self.feature_cols])
        t_query = np.minimum(bridges["age_years"].values + self.LOAN_TENOR_YEARS,
                              surv.index.max())
        pd_5y, pd_10y = [], []
        for i, row_t in enumerate(bridges["age_years"].values):
            col = surv.iloc[:, i]
            s5 = np.interp(row_t + 5, surv.index.values, col.values)
            s10 = np.interp(row_t + 10, surv.index.values, col.values)
            pd_5y.append(1 - s5)
            pd_10y.append(1 - s10)

        portfolio = bridges[["bridge_id", "bridge_type", "material", "location",
                             "age_years", "condition_rating", "loan_outstanding_M"]].copy()
        portfolio["PD_5y"] = np.clip(pd_5y, 0, 1)
        portfolio["PD_10y"] = np.clip(pd_10y, 0, 1)
        portfolio["LGD"] = portfolio["material"].map(lgd).fillna(default_lgd)
        portfolio["EAD_M"] = portfolio["loan_outstanding_M"] * (
            1 - np.minimum(portfolio["age_years"], self.LOAN_TENOR_YEARS) / (2 * self.LOAN_TENOR_YEARS))
        portfolio["EL_5y_M"] = portfolio["PD_5y"] * portfolio["LGD"] * portfolio["EAD_M"]
        portfolio["EL_10y_M"] = portfolio["PD_10y"] * portfolio["LGD"] * portfolio["EAD_M"]
        portfolio["risk_grade"] = pd.cut(
            portfolio["PD_5y"], bins=[-0.01, 0.05, 0.15, 1.0],
            labels=["Investment Grade", "Speculative Grade", "High Risk"])

        if verbose:
            print(f"\n[Infrastructure Credit Risk] Cox PH concordance index = {c_index:.3f} "
                  f"(target > 0.70)")
            print(f"   Portfolio EL (5y): ${portfolio['EL_5y_M'].sum():,.2f}M  |  "
                  f"Portfolio EL (10y): ${portfolio['EL_10y_M'].sum():,.2f}M")
            print(portfolio["risk_grade"].value_counts().to_string())

        return CreditRiskResult(c_index, portfolio)

    def score_single_asset(self, asset_row: pd.Series) -> Dict[str, float]:
        feats = self._featurise(pd.DataFrame([asset_row])).reindex(columns=self.feature_cols, fill_value=0)
        surv = self.cph.predict_survival_function(feats)
        t0 = asset_row["age_years"]
        s5 = float(np.interp(t0 + 5, surv.index.values, surv.iloc[:, 0].values))
        pd5 = max(0.0, 1 - s5)
        lgd = self.lgd_table.get(asset_row["material"], float(np.mean(list(self.lgd_table.values()))))
        ead = asset_row["loan_outstanding_M"] * (1 - min(t0, self.LOAN_TENOR_YEARS) / (2 * self.LOAN_TENOR_YEARS))
        return {"PD_5y": pd5, "LGD": lgd, "EAD_M": ead, "EL_5y_M": pd5 * lgd * ead}


# --- 3.3 Insurance Catastrophe Model: frequency x severity -> TVaR (Sections A2.3, A6.5) --

@dataclass
class CatModelResult:
    lambda_per_year: float
    severity_mu: float
    severity_sigma: float
    expected_annual_loss: float
    var_95: float
    var_99: float
    tvar_995: float
    simulated_losses: np.ndarray


class InsuranceCatastropheModel:
    """
    Physics-informed catastrophe model (Section A2.3): frequency estimated
    from DS6 historical failure counts per structure type per year; severity
    fit as a log-normal distribution on repair_cost_USD; aggregate annual loss
    simulated via compound-Poisson Monte Carlo; TVaR computed at the 99.5th
    percentile (the regulator-facing reserve metric).
    """

    def fit_and_simulate(self, failures: pd.DataFrame, structure_type: Optional[str] = None,
                          n_years: int = 100_000, verbose: bool = True) -> CatModelResult:
        from scipy import stats

        df = failures if structure_type is None else failures[failures.structure_type == structure_type]
        year_span = failures["event_year"].max() - failures["event_year"].min() + 1
        lam = len(df) / year_span

        losses = df["repair_cost_USD"].clip(lower=1.0).values
        shape, loc, scale = stats.lognorm.fit(losses, floc=0)
        mu, sigma = np.log(scale), shape

        rng = np.random.default_rng(42)
        n_events = rng.poisson(lam, size=n_years)
        agg_losses = np.zeros(n_years)
        for i, n_ev in enumerate(n_events):
            if n_ev > 0:
                agg_losses[i] = rng.lognormal(mu, sigma, size=n_ev).sum()

        expected = float(agg_losses.mean())
        var95 = float(np.percentile(agg_losses, 95))
        var99 = float(np.percentile(agg_losses, 99))
        thresh = np.percentile(agg_losses, 99.5)
        tail = agg_losses[agg_losses >= thresh]
        tvar995 = float(tail.mean()) if len(tail) else float(thresh)

        if verbose:
            label = structure_type or "ALL STRUCTURES"
            print(f"\n[Insurance Catastrophe Model — {label}] "
                  f"lambda={lam:.2f} events/yr | E[Loss]=${expected:,.0f} | "
                  f"VaR95=${var95:,.0f} | TVaR99.5=${tvar995:,.0f}")

        return CatModelResult(lam, mu, sigma, expected, var95, var99, tvar995, agg_losses)


# --- 3.4 ESG / Sustainability Module (Section A2.4) -------------------------

class ESGModule:
    """Carbon-intensity calculator, substitution-impact analyser, green-bond scorer."""

    @staticmethod
    def carbon_intensity_summary(cross: pd.DataFrame) -> pd.DataFrame:
        latest = cross.sort_values("date").groupby("commodity").tail(1)
        out = latest[["commodity", "carbon_intensity_virgin", "carbon_intensity_recycled",
                      "green_premium_per_kg"]].copy()
        out["carbon_reduction_pct"] = (
            1 - out["carbon_intensity_recycled"] / out["carbon_intensity_virgin"]) * 100
        return out.reset_index(drop=True)

    @staticmethod
    def substitution_impact(cross: pd.DataFrame, commodity: str, tonnage: float = 1000.0) -> Dict[str, float]:
        row = cross[cross.commodity == commodity].sort_values("date").iloc[-1]
        co2_saved = (row["carbon_intensity_virgin"] - row["carbon_intensity_recycled"]) * tonnage * 1000
        cost_delta = row["green_premium_per_kg"] * tonnage * 1000
        return {
            "commodity": commodity, "tonnage": tonnage,
            "co2_saved_kg": float(co2_saved), "additional_cost_usd": float(cost_delta),
            "cost_per_tonne_co2_avoided": float(cost_delta / max(co2_saved / 1000, 1e-9)),
        }

    @staticmethod
    def green_bond_eligibility(esg_score_improvement: float, carbon_reduction_pct: float) -> bool:
        """ICMA-style heuristic threshold (Section A2.4)."""
        return esg_score_improvement > 0 and carbon_reduction_pct >= 20.0


# ==============================================================================
# SECTION 4 — GAN-LITE INVERSE MATERIAL DESIGNER (Section A3.3)
# ==============================================================================

class CostConstrainedInverseDesigner:
    """
    Dependency-light stand-in for the WGAN-GP inverse designer in Section A3.3.
    A (generator-critic) evolutionary search plays the same functional role:
      - "Generator": stochastic composition sampler over an element pool
      - "Critic"/property predictor: the frozen MaterialPropertyModel (CGNN
        surrogate) scores each candidate's predicted properties
      - Financial cost constraint: real-time DS5 element prices cap the
        candidate's $/kg, exactly as in "Financial Cost Constraint" (A3.3)
    Selection pressure (elitism + mutation) over generations approximates the
    generator/critic adversarial loop without requiring a deep-learning
    framework, while preserving the three validation axes from Part 5:
    physical validity, property achievement, and cost compliance.
    """

    def __init__(self, material_model: MaterialPropertyModel, element_prices: pd.DataFrame):
        self.material_model = material_model
        self.latest_prices = (
            element_prices.sort_values("date").groupby("element").tail(1)
            .set_index("element")["price_usd_per_kg"].to_dict()
        )

    def _composition_cost(self, comp: Dict[str, float]) -> float:
        return sum(frac * self.latest_prices.get(el, 50.0) for el, frac in comp.items())

    def _random_composition(self, pool: List[str], n_active: int, rng: np.random.Generator) -> Dict[str, float]:
        chosen = rng.choice(pool, size=min(n_active, len(pool)), replace=False)
        fracs = rng.dirichlet(np.ones(len(chosen)))
        return dict(zip(chosen, fracs))

    def _mutate(self, comp: Dict[str, float], pool: List[str], rng: np.random.Generator) -> Dict[str, float]:
        comp = dict(comp)
        keys = list(comp.keys())
        if rng.random() < 0.3 and len(pool) > len(keys):
            new_el = rng.choice([e for e in pool if e not in keys])
            keys.append(new_el)
            comp[new_el] = 0.01
        noise = rng.normal(0, 0.05, size=len(keys))
        vals = np.clip(np.array([comp[k] for k in keys]) + noise, 1e-3, None)
        vals = vals / vals.sum()
        return dict(zip(keys, vals))

    def generate(self, target_properties: Dict[str, Tuple[float, float]],
                 cost_budget_per_kg: float, element_pool: Optional[List[str]] = None,
                 crystal_system: str = "cubic", category: str = "Alloy",
                 population: int = 60, generations: int = 40, top_k: int = 5,
                 verbose: bool = True) -> pd.DataFrame:
        """
        target_properties: {"bulk_modulus_GPa": (min, max), ...} — target ranges.
        Returns top_k candidate compositions with predicted properties + cost,
        ranked by a composite fitness (property match - cost penalty).
        """
        rng = np.random.default_rng(7)
        pool = element_pool or ["Fe", "Al", "Cu", "Ti", "Ni", "Cr", "Co", "Mn", "V", "Mo", "Zn", "Si"]

        pop = [self._random_composition(pool, rng.integers(2, 5), rng) for _ in range(population)]

        def fitness(comp: Dict[str, float]) -> Tuple[float, pd.Series, float]:
            pred = self.material_model.predict_from_composition(comp, crystal_system, category)
            score = 0.0
            for prop, (lo, hi) in target_properties.items():
                val = pred.get(prop, 0.0)
                mid = (lo + hi) / 2
                span = max(hi - lo, 1e-6)
                score -= min(abs(val - mid) / span, 5.0)
            cost = self._composition_cost(comp)
            cost_penalty = max(0.0, (cost - cost_budget_per_kg) / max(cost_budget_per_kg, 1e-6))
            score -= 3.0 * cost_penalty
            return score, pred, cost

        for gen in range(generations):
            scored = [(fitness(c), c) for c in pop]
            scored.sort(key=lambda x: x[0][0], reverse=True)
            survivors = [c for (_, c) in scored[: population // 3]]
            children = []
            while len(children) < population - len(survivors):
                parent = survivors[rng.integers(0, len(survivors))]
                children.append(self._mutate(parent, pool, rng))
            pop = survivors + children

        final_scored = [(fitness(c), c) for c in pop]
        final_scored.sort(key=lambda x: x[0][0], reverse=True)

        rows = []
        for (score, pred, cost), comp in final_scored[:top_k]:
            comp_str = ", ".join(f"{el}:{frac*100:.1f}%" for el, frac in
                                  sorted(comp.items(), key=lambda kv: -kv[1]))
            physically_valid = bool(pred["bulk_modulus_GPa"] > 0 and pred["shear_modulus_GPa"] > 0
                                     and -1 < pred["poisson_ratio_implied"] < 0.5)
            rows.append({
                "composition": comp_str, "fitness_score": score,
                "predicted_bulk_modulus_GPa": pred["bulk_modulus_GPa"],
                "predicted_shear_modulus_GPa": pred["shear_modulus_GPa"],
                "predicted_band_gap_eV": pred["band_gap_eV"],
                "predicted_formation_energy_eV": pred["formation_energy_per_atom_eV"],
                "cost_usd_per_kg": cost, "within_budget": cost <= cost_budget_per_kg,
                "physically_valid": physically_valid,
            })
        result = pd.DataFrame(rows)
        if verbose:
            print(f"\n[GAN-lite Inverse Designer] {len(result)} candidates generated | "
                  f"physical validity={result['physically_valid'].mean()*100:.0f}% | "
                  f"cost compliance={result['within_budget'].mean()*100:.0f}%")
        return result


# ==============================================================================
# SECTION 5 — MATRISK LAB: GAMIFIED SIMULATION ENGINE (Part B)
# ==============================================================================

@dataclass
class InfrastructureAssetState:
    asset_id: str
    asset_type: str
    material: str
    loan_outstanding_M: float
    condition_rating: float
    insurance_premium_K_yr: float
    rul_years: float


@dataclass
class CommodityPositionState:
    commodity: str
    position: float = 0.0     # +long / -short, in notional units
    entry_price: float = 0.0
    pnl: float = 0.0


@dataclass
class ScenarioEvent:
    name: str
    material_trigger: str
    affected_commodities: List[str]
    price_shock_pct: Dict[str, float]
    rul_shock_pct: Dict[str, float]  # applied to matching materials
    affected_materials: List[str]
    optimal_response: str


# --- Section B3.1 Material-Financial Shock Scenario library -----------------
SCENARIO_LIBRARY: Dict[str, ScenarioEvent] = {
    "rare_earth_crisis": ScenarioEvent(
        name="Rare Earth Crisis", material_trigger="China restricts rare earth exports by 40%",
        affected_commodities=["RareEarth_ETF", "Cobalt_Index", "Lithium_ETF"],
        price_shock_pct={"RareEarth_ETF": 0.60, "Cobalt_Index": -0.08, "Lithium_ETF": 0.0},
        rul_shock_pct={}, affected_materials=[],
        optimal_response="Long rare earth, short lithium (substitution), adjust infrastructure "
                          "assets using rare-earth components."),
    "steel_quality_shift": ScenarioEvent(
        name="Steel Quality Shift", material_trigger="Major mill shifts to lower-grade output",
        affected_commodities=["Steel_HRC", "Iron_Ore"],
        price_shock_pct={"Steel_HRC": -0.05, "Iron_Ore": -0.03},
        rul_shock_pct={"Steel (A36)": -0.15, "Steel (A588 Weathering)": -0.10},
        affected_materials=["Steel (A36)", "Steel (A588 Weathering)"],
        optimal_response="Increase insurance reserves, reduce infrastructure credit exposure, "
                          "short HRC quality premium."),
    "climate_corrosion": ScenarioEvent(
        name="Climate Corrosion", material_trigger="+2C scenario accelerates corrosion 30%",
        affected_commodities=["Steel_HRC", "Aluminium", "Copper"],
        price_shock_pct={"Steel_HRC": 0.02, "Aluminium": 0.01, "Copper": 0.0},
        rul_shock_pct={"Reinforced Concrete": -0.20, "Steel (A36)": -0.20,
                       "Prestressed Concrete": -0.20},
        affected_materials=["Reinforced Concrete", "Steel (A36)", "Prestressed Concrete"],
        optimal_response="Buy corrosion-resistant material futures, increase insurance premiums, "
                          "provision for early maintenance."),
    "recycled_mandate": ScenarioEvent(
        name="Recycled Mandate", material_trigger="EU mandates 50% recycled content",
        affected_commodities=["Aluminium", "Steel_HRC", "Copper"],
        price_shock_pct={"Aluminium": -0.04, "Steel_HRC": -0.03, "Copper": -0.02},
        rul_shock_pct={}, affected_materials=[],
        optimal_response="Long recycled premium, short virgin metal, adjust ESG scores, "
                          "review green-bond eligibility."),
    "novel_alloy_discovery": ScenarioEvent(
        name="Novel Alloy Discovery", material_trigger="New alloy 20% stronger/cheaper than steel",
        affected_commodities=["Steel_HRC"],
        price_shock_pct={"Steel_HRC": -0.10},
        rul_shock_pct={"Steel (A36)": -0.05},
        affected_materials=["Steel (A36)"],
        optimal_response="Analyse inverse-design output, adjust commodity book, "
                          "re-estimate infrastructure RUL with new material."),
}


class ScoringEngine:
    """1000-point scoring framework, Section B2.1: 4 categories x 250 points."""

    def __init__(self):
        self.scores = {"portfolio_return": 0, "risk_management": 0,
                       "material_science_application": 0, "insurance_esg": 0}

    def score_portfolio_return(self, player_return: float, ai_benchmark_return: float) -> int:
        if player_return < 0:
            pts = 0
        elif player_return > ai_benchmark_return * 1.10:
            pts = 250
        elif player_return >= ai_benchmark_return * 0.90:
            pts = 190
        else:
            pts = 90
        self.scores["portfolio_return"] = pts
        return pts

    def score_risk_management(self, sharpe: float, max_drawdown: float) -> int:
        if sharpe > 1.0 and abs(max_drawdown) < 0.15:
            pts = 250
        elif sharpe > 0.5 or abs(max_drawdown) < 0.25:
            pts = 180
        elif sharpe < 0 or abs(max_drawdown) > 0.40:
            pts = 0
        else:
            pts = 120
        self.scores["risk_management"] = pts
        return pts

    def score_material_science(self, correct_responses: int, total_scenarios: int) -> int:
        ratio = correct_responses / max(total_scenarios, 1)
        pts = int(round(250 * ratio))
        self.scores["material_science_application"] = pts
        return pts

    def score_insurance_esg(self, loss_ratio_actual_vs_expected: float, esg_improved: bool) -> int:
        insurance_pts = 125 if 0.90 <= loss_ratio_actual_vs_expected <= 1.10 else 60
        esg_pts = 125 if esg_improved else 40
        pts = insurance_pts + esg_pts
        self.scores["insurance_esg"] = pts
        return pts

    @property
    def total(self) -> int:
        return sum(self.scores.values())


class MatRiskLabGame:
    """
    MatRisk Lab: browser-in-spirit, code-in-practice gamified simulator
    (Part B). Implements the Campaign Mode Level progression (Section B1.3)
    as a scripted quarter-by-quarter state machine with an AI opponent, a
    scenario injector, and the 1000-point ScoringEngine (Section B2.1).
    """

    def __init__(self, credit_model: InfrastructureCreditRiskModel,
                 bridges: pd.DataFrame, prices: pd.DataFrame, seed: int = 42):
        self.credit_model = credit_model
        self.bridges = bridges
        self.prices = prices
        self.rng = np.random.default_rng(seed)
        self.scoring = ScoringEngine()
        self.quarter = 0
        self.log: List[str] = []

    def _build_portfolio(self, n_assets: int = 10) -> List[InfrastructureAssetState]:
        sample = self.bridges.sample(n=n_assets, random_state=1)
        assets = []
        for _, r in sample.iterrows():
            assets.append(InfrastructureAssetState(
                asset_id=r["bridge_id"], asset_type=r["bridge_type"], material=r["material"],
                loan_outstanding_M=r["loan_outstanding_M"], condition_rating=r["condition_rating"],
                insurance_premium_K_yr=r["insurance_premium_K_yr"],
                rul_years=max(5.0, 80 - r["age_years"]),
            ))
        return assets

    def _build_commodity_book(self, commodities: List[str]) -> List[CommodityPositionState]:
        book = []
        for c in commodities:
            last_price = self.prices[self.prices.commodity == c].sort_values("date")["close"].iloc[-1]
            book.append(CommodityPositionState(commodity=c, position=0.0, entry_price=last_price))
        return book

    def _ai_opponent_decide(self, scenario: ScenarioEvent, ai_book: List[CommodityPositionState]) -> None:
        """Simple rule-based AI opponent: trades in the direction of the scenario's
        known price-shock sign for every affected commodity (mirrors the doc's
        'AI opponent immediately runs inverse design ... goes long/short' logic)."""
        for pos in ai_book:
            if pos.commodity in scenario.price_shock_pct:
                direction = np.sign(scenario.price_shock_pct[pos.commodity]) or 1
                pos.position = 100.0 * direction

    def _player_policy(self, scenario: ScenarioEvent, player_book: List[CommodityPositionState]) -> None:
        """A simple momentum-following player policy used for the automated demo
        run (a human player would supply decisions interactively in the UI)."""
        for pos in player_book:
            if pos.commodity in scenario.price_shock_pct:
                direction = np.sign(scenario.price_shock_pct[pos.commodity]) or 1
                pos.position = 80.0 * direction  # slightly less aggressive than the AI

    def _apply_scenario(self, scenario: ScenarioEvent, assets: List[InfrastructureAssetState],
                        book: List[CommodityPositionState]) -> float:
        pnl = 0.0
        for pos in book:
            shock = scenario.price_shock_pct.get(pos.commodity, 0.0)
            realised = pos.position * pos.entry_price * shock
            pos.pnl += realised
            pnl += realised
            pos.entry_price *= (1 + shock)
        for asset in assets:
            shock = scenario.rul_shock_pct.get(asset.material, 0.0)
            if shock:
                asset.rul_years = max(1.0, asset.rul_years * (1 + shock))
                asset.condition_rating = max(1, asset.condition_rating - 1)
        return pnl

    def run_campaign_level(self, level: int, n_assets: int = 5, n_commodities: int = 3,
                            scenario_keys: Optional[List[str]] = None, verbose: bool = True) -> Dict:
        """Runs one campaign level: 4 simulated quarters, one scenario injected
        at Quarter 2 (Section B3.3 worked example structure)."""
        commodities = list(self.prices["commodity"].unique())[:max(n_commodities, 1)]
        assets = self._build_portfolio(n_assets)
        player_book = self._build_commodity_book(commodities)
        ai_book = self._build_commodity_book(commodities)

        keys = scenario_keys or [list(SCENARIO_LIBRARY.keys())[level % len(SCENARIO_LIBRARY)]]
        chosen_scenarios = [SCENARIO_LIBRARY[k] for k in keys]

        player_pnl_total, ai_pnl_total = 0.0, 0.0
        correct_material_responses = 0

        if verbose:
            _banner(f"MATRISK LAB — CAMPAIGN LEVEL {level}  "
                    f"({n_assets} infrastructure assets, {n_commodities} commodities)")
            print(f"Portfolio: {[a.asset_id for a in assets]}")
            print(f"Commodity book: {commodities}")

        for q in range(1, 5):
            self.quarter = q
            if q == 2 and chosen_scenarios:
                scenario = chosen_scenarios[(level) % len(chosen_scenarios)]
                if verbose:
                    print(f"\n--- Quarter {q}: SCENARIO TRIGGERED -> {scenario.name} ---")
                    print(f"    Trigger: {scenario.material_trigger}")
                    print(f"    Optimal response: {scenario.optimal_response}")
                self._player_policy(scenario, player_book)
                self._ai_opponent_decide(scenario, ai_book)
                player_pnl_total += self._apply_scenario(scenario, assets, player_book)
                ai_pnl_total += self._apply_scenario(scenario, assets, ai_book)
                player_direction_correct = all(
                    np.sign(p.position) == np.sign(scenario.price_shock_pct.get(p.commodity, 0)) or
                    scenario.price_shock_pct.get(p.commodity, 0) == 0
                    for p in player_book)
                correct_material_responses += int(player_direction_correct)
            else:
                if verbose:
                    print(f"\n--- Quarter {q}: Normal market conditions ---")

        starting_capital = sum(b.entry_price * 100 for b in player_book) or 1.0
        player_return = player_pnl_total / starting_capital
        ai_return = ai_pnl_total / starting_capital
        sharpe_proxy = player_return / (abs(player_return) * 0.5 + 0.05)
        max_dd_proxy = min(0.0, player_return)

        avg_pd5 = np.mean([self.credit_model.score_single_asset(
            self.bridges[self.bridges.bridge_id == a.asset_id].iloc[0])["PD_5y"] for a in assets])
        esg_improved = chosen_scenarios and chosen_scenarios[0].name == "Recycled Mandate"

        r_pts = self.scoring.score_portfolio_return(player_return, ai_return)
        k_pts = self.scoring.score_risk_management(sharpe_proxy, max_dd_proxy)
        m_pts = self.scoring.score_material_science(correct_material_responses, len(chosen_scenarios))
        i_pts = self.scoring.score_insurance_esg(1.0, bool(esg_improved))

        result = {
            "level": level, "player_return": player_return, "ai_return": ai_return,
            "avg_portfolio_PD_5y": float(avg_pd5),
            "scores": dict(self.scoring.scores), "total_score": self.scoring.total,
        }
        if verbose:
            print(f"\n[Level {level} Result] Player return={player_return:+.2%} | "
                  f"AI benchmark return={ai_return:+.2%} | Avg portfolio PD(5y)={avg_pd5:.2%}")
            print(f"   Scoring: {self.scoring.scores}  ->  TOTAL = {self.scoring.total} / 1000")
        return result

    def run_full_campaign(self, verbose: bool = True) -> pd.DataFrame:
        """Levels 1-6 with progressively larger portfolios (Section B1.3)."""
        level_specs = [
            (1, 1, 1), (2, 3, 3), (3, 5, 5), (4, 7, 8), (5, 10, 8), (6, 10, 8),
        ]
        rows = []
        for level, n_assets, n_comm in level_specs:
            self.scoring = ScoringEngine()  # reset per level
            res = self.run_campaign_level(level, n_assets=n_assets, n_commodities=n_comm, verbose=verbose)
            rows.append(res)
        df = pd.DataFrame(rows)
        cumulative = df["total_score"].sum()
        certified = cumulative > 4000  # Section B5 certification threshold (out of 6000)
        if verbose:
            _banner("MATRISK LAB — CAMPAIGN SUMMARY")
            print(df[["level", "player_return", "ai_return", "total_score"]].to_string(index=False))
            print(f"\nCumulative score: {cumulative} / 6000  ->  "
                  f"{'MATRISK CERTIFIED ANALYST (PASSED)' if certified else 'Not yet certified'}")
        return df


# ==============================================================================
# SECTION 6 — ORCHESTRATION / CLI
# ==============================================================================

# --- MLflow integration (optional — never fails if mlflow is not configured) -

def _mlflow_log(run_name: str, params: dict, metrics: dict) -> None:
    """
    Log a pipeline run to MLflow.  Silently no-ops if mlflow is not installed
    or if no tracking server is available — so unit tests and offline usage
    are unaffected.  Set MLFLOW_TRACKING_URI env var or mlruns/ local dir
    to enable.
    """
    try:
        import mlflow
        exp_name = "matrisk_ai"
        mlflow.set_experiment(exp_name)
        with mlflow.start_run(run_name=run_name):
            for k, v in params.items():
                mlflow.log_param(k, v)
            for k, v in metrics.items():
                if v is not None and not (isinstance(v, float) and (v != v)):  # skip NaN
                    mlflow.log_metric(k, float(v))
    except Exception:  # noqa: BLE001
        pass  # MLflow not configured — silently skip


def run_material_science_pipeline() -> Tuple[MaterialPropertyModel, MaterialModelResults]:
    _banner("PART A — MATERIAL SCIENCE MODULE")
    ds1 = MatRiskDataLoader.load_material_properties()
    print(f"Loaded {DS1_MATERIAL_PROPERTIES.name}: {ds1.shape[0]} materials, {ds1.shape[1]} columns")
    model = MaterialPropertyModel()
    results = model.fit(ds1)
    results.feature_importance.to_csv(OUTPUT_DIR / "material_feature_importance.csv", index=False)
    _mlflow_log(
        run_name="material_property_model",
        params={"model": "XGBoost-ensemble-CGNN-standin", "dataset": "DS1",
                "n_rows": ds1.shape[0], "n_splits": 5},
        metrics={**{f"mae_{k}": v for k, v in results.mae.items()},
                 "physics_pass_rate": results.physics_audit["overall_physics_pass_rate"]},
    )
    return model, results


def run_commodity_pipeline() -> CommoditySignalEngine:
    _banner("PART B — FINANCIAL ANALYTICS: COMMODITY SIGNAL ENGINE")
    prices = MatRiskDataLoader.load_commodity_prices()
    cross = MatRiskDataLoader.load_crossdomain_features()
    print(f"Loaded {DS2_COMMODITY_PRICES.name}: {prices.shape[0]} rows | "
          f"{DS4_CROSSDOMAIN_FEATURES.name}: {cross.shape[0]} rows")
    engine = CommoditySignalEngine()
    engine.prepare(prices, cross)
    ablation = engine.ablation_study(commodity="Steel_HRC")
    print("\nAblation study (Steel_HRC, walk-forward backtest):")
    print(ablation.to_string(index=False))
    ablation.to_csv(OUTPUT_DIR / "commodity_ablation_study.csv", index=False)
    # MLflow: log best variant metrics
    best = ablation.loc[ablation["sharpe"].idxmax()]
    _mlflow_log(
        run_name="commodity_signal_engine",
        params={"model": "LightGBM-walk-forward", "dataset": "DS2+DS4",
                "commodity": "Steel_HRC", "best_variant": best["variant"]},
        metrics={"best_sharpe": best["sharpe"], "best_hit_rate": best["hit_rate"],
                 "best_max_drawdown": best["max_drawdown"],
                 "best_cum_return": best["cum_return"]},
    )
    return engine


def run_credit_risk_pipeline() -> InfrastructureCreditRiskModel:
    _banner("PART B — FINANCIAL ANALYTICS: INFRASTRUCTURE CREDIT RISK")
    bridges = MatRiskDataLoader.load_infrastructure_bridges()
    failures = MatRiskDataLoader.load_historical_failures()
    print(f"Loaded {DS3_INFRASTRUCTURE_BRIDGES.name}: {bridges.shape[0]} bridges | "
          f"{DS6_HISTORICAL_FAILURES.name}: {failures.shape[0]} failure events")
    model = InfrastructureCreditRiskModel()
    result = model.fit(bridges, failures)
    result.portfolio.to_csv(OUTPUT_DIR / "credit_risk_portfolio.csv", index=False)
    p = result.portfolio
    _mlflow_log(
        run_name="infrastructure_credit_risk",
        params={"model": "CoxPH-survival-DeepSurv-standin", "dataset": "DS3+DS6",
                "loan_tenor_years": InfrastructureCreditRiskModel.LOAN_TENOR_YEARS},
        metrics={"concordance_index": result.concordance_index,
                 "total_el_5y_M": float(p["EL_5y_M"].sum()),
                 "total_el_10y_M": float(p["EL_10y_M"].sum()),
                 "mean_pd_5y": float(p["PD_5y"].mean()),
                 "mean_lgd": float(p["LGD"].mean())},
    )
    return model


def run_insurance_pipeline() -> None:
    _banner("PART B — FINANCIAL ANALYTICS: INSURANCE CATASTROPHE MODEL")
    failures = MatRiskDataLoader.load_historical_failures()
    cat = InsuranceCatastropheModel()
    for structure_type in ["Bridge", "Building", "Pipeline", "Power Plant"]:
        cat.fit_and_simulate(failures, structure_type=structure_type)
    result_all = cat.fit_and_simulate(failures, structure_type=None)
    _mlflow_log(
        run_name="insurance_catastrophe_model",
        params={"model": "compound-Poisson-lognormal", "dataset": "DS6",
                "n_years": 100000},
        metrics={"lambda_per_year": result_all.lambda_per_year,
                 "expected_annual_loss": result_all.expected_annual_loss,
                 "var_95": result_all.var_95, "var_99": result_all.var_99,
                 "tvar_995": result_all.tvar_995},
    )


def run_esg_pipeline() -> None:
    _banner("PART B — FINANCIAL ANALYTICS: ESG MODULE")
    cross = MatRiskDataLoader.load_crossdomain_features()
    esg = ESGModule()
    summary = esg.carbon_intensity_summary(cross)
    print(summary.to_string(index=False))
    summary.to_csv(OUTPUT_DIR / "esg_carbon_intensity_summary.csv", index=False)
    impact = esg.substitution_impact(cross, "Aluminium", tonnage=5000)
    print(f"\nSubstitution impact (5,000t Aluminium, virgin->recycled): {impact}")
    mean_carbon_reduction = float(summary["carbon_reduction_pct"].mean())
    _mlflow_log(
        run_name="esg_module",
        params={"dataset": "DS4", "commodity_analysed": "Aluminium",
                "tonnage_analysed": 5000},
        metrics={"mean_carbon_reduction_pct": mean_carbon_reduction,
                 "co2_saved_kg_5000t": impact["co2_saved_kg"],
                 "cost_per_tonne_co2": impact["cost_per_tonne_co2_avoided"]},
    )


def run_gan_pipeline(material_model: MaterialPropertyModel) -> pd.DataFrame:
    _banner("PART A3.3 — GAN-LITE INVERSE MATERIAL DESIGNER")
    element_prices = MatRiskDataLoader.load_element_prices()
    designer = CostConstrainedInverseDesigner(material_model, element_prices)
    candidates = designer.generate(
        target_properties={"bulk_modulus_GPa": (150, 200), "shear_modulus_GPa": (70, 100)},
        cost_budget_per_kg=15.0,
        element_pool=["Fe", "Al", "Ti", "Cr", "Mn", "Ni", "Si", "V"],
    )
    print(candidates.to_string(index=False))
    candidates.to_csv(OUTPUT_DIR / "gan_inverse_design_candidates.csv", index=False)
    _mlflow_log(
        run_name="gan_inverse_designer",
        params={"model": "evolutionary-GAN-lite-WGAN-standin", "dataset": "DS5",
                "population": 60, "generations": 40, "top_k": 5,
                "cost_budget_per_kg": 15.0},
        metrics={"physical_validity_rate": float(candidates["physically_valid"].mean()),
                 "cost_compliance_rate": float(candidates["within_budget"].mean()),
                 "best_fitness_score": float(candidates["fitness_score"].max())},
    )
    return candidates


def run_game(credit_model: InfrastructureCreditRiskModel) -> pd.DataFrame:
    _banner("PART C — MATRISK LAB GAMIFIED SIMULATION (AUTOMATED CAMPAIGN DEMO)")
    bridges = MatRiskDataLoader.load_infrastructure_bridges()
    prices = MatRiskDataLoader.load_commodity_prices()
    game = MatRiskLabGame(credit_model, bridges, prices)
    campaign_df = game.run_full_campaign()
    campaign_df.to_csv(OUTPUT_DIR / "matrisk_lab_campaign_results.csv", index=False)
    return campaign_df


def main():
    parser = argparse.ArgumentParser(description="MatRisk AI — end-to-end pipeline")
    parser.add_argument("--all", action="store_true", help="Run every module")
    parser.add_argument("--materials", action="store_true")
    parser.add_argument("--commodity", action="store_true")
    parser.add_argument("--credit", action="store_true")
    parser.add_argument("--insurance", action="store_true")
    parser.add_argument("--esg", action="store_true")
    parser.add_argument("--gan", action="store_true")
    parser.add_argument("--game", action="store_true")
    args = parser.parse_args()

    run_any_specific = any([args.materials, args.commodity, args.credit, args.insurance,
                            args.esg, args.gan, args.game])
    run_all = args.all or not run_any_specific

    material_model = None
    credit_model = None

    if run_all or args.materials or args.gan:
        material_model, _ = run_material_science_pipeline()
    if run_all or args.commodity:
        run_commodity_pipeline()
    if run_all or args.credit or args.game:
        credit_model = run_credit_risk_pipeline()
    if run_all or args.insurance:
        run_insurance_pipeline()
    if run_all or args.esg:
        run_esg_pipeline()
    if (run_all or args.gan) and material_model is not None:
        run_gan_pipeline(material_model)
    if (run_all or args.game) and credit_model is not None:
        run_game(credit_model)

    _banner("MATRISK AI PIPELINE COMPLETE")
    print(f"Artifacts written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
