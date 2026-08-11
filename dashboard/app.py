"""
MatRisk AI — Professional Streamlit Dashboard (8 pages)
=========================================================

Pages:
  1. Executive Overview
  2. Material Intelligence
  3. Commodity Risk / Signals
  4. Infrastructure Credit Risk
  5. Insurance Catastrophe Risk
  6. ESG Analytics
  7. Inverse Material Design
  8. MatRisk Lab

Run from the repository root:
    streamlit run dashboard/app.py

All model logic lives in matrisk_ai.py — this file is a thin UI layer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Make matrisk_ai.py importable regardless of CWD
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matrisk_ai as mr  # noqa: E402

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MatRisk AI — Predictive Material Intelligence",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS for premium styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* Dark glassmorphism sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0f23 0%, #1a1a3e 100%);
}
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] .stRadio label {
    color: #e0e0ff !important;
}
/* Metric cards */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #1e1e4a 0%, #2d2d6e 100%);
    border: 1px solid rgba(100, 100, 255, 0.3);
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
}
div[data-testid="stMetric"] label {
    color: #a0a0ff !important;
    font-size: 0.8rem !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 1.6rem !important;
    font-weight: 700;
}
/* Header gradient */
.main-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 20px 30px;
    border-radius: 16px;
    margin-bottom: 24px;
    color: white;
}
.main-header h1 { color: white; margin: 0; font-size: 2rem; }
.main-header p { color: rgba(255,255,255,0.85); margin: 4px 0 0 0; }
/* Status badges */
.badge-pass {
    background: linear-gradient(135deg, #11998e, #38ef7d);
    color: white; padding: 2px 10px; border-radius: 20px;
    font-size: 0.75rem; font-weight: 600;
}
.badge-watch {
    background: linear-gradient(135deg, #f093fb, #f5576c);
    color: white; padding: 2px 10px; border-radius: 20px;
    font-size: 0.75rem; font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Cached data / model loaders
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _data_dir_ready() -> bool:
    return mr.DATA_DIR.exists() and mr.DS1_MATERIAL_PROPERTIES.exists()


@st.cache_resource(show_spinner="Training material property model...")
def get_material_model():
    ds1 = mr.MatRiskDataLoader.load_material_properties()
    model = mr.MaterialPropertyModel()
    results = model.fit(ds1, verbose=False)
    return model, results, ds1


@st.cache_resource(show_spinner="Preparing commodity signal engine...")
def get_commodity_engine():
    prices = mr.MatRiskDataLoader.load_commodity_prices()
    cross = mr.MatRiskDataLoader.load_crossdomain_features()
    engine = mr.CommoditySignalEngine()
    engine.prepare(prices, cross)
    return engine, prices, cross


@st.cache_resource(show_spinner="Training infrastructure credit risk model...")
def get_credit_model():
    bridges = mr.MatRiskDataLoader.load_infrastructure_bridges()
    failures = mr.MatRiskDataLoader.load_historical_failures()
    model = mr.InfrastructureCreditRiskModel()
    result = model.fit(bridges, failures, verbose=False)
    return model, result, bridges, failures


@st.cache_data(show_spinner=False)
def get_element_prices():
    return mr.MatRiskDataLoader.load_element_prices()


@st.cache_data(show_spinner=False)
def get_crossdomain_data():
    return mr.MatRiskDataLoader.load_crossdomain_features()


@st.cache_data(show_spinner="Running walk-forward ablation study...")
def run_ablation(_engine, commodity: str):
    return _engine.ablation_study(commodity=commodity)


@st.cache_data(show_spinner="Running catastrophe simulation...")
def run_cat_sim(structure_type_key: str, n_years: int = 50000):
    failures = mr.MatRiskDataLoader.load_historical_failures()
    cat = mr.InsuranceCatastropheModel()
    st_val = None if structure_type_key == "ALL" else structure_type_key
    return cat.fit_and_simulate(failures, structure_type=st_val, n_years=n_years, verbose=False)


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.markdown("""
<div style='text-align:center; padding: 8px 0 16px 0;'>
    <span style='font-size:2.5rem;'>⚗️</span><br>
    <span style='font-size:1.2rem; font-weight:700; color:#a0a0ff;'>MatRisk AI</span><br>
    <span style='font-size:0.72rem; color:#7070cc;'>Predictive Material Intelligence</span>
</div>
""", unsafe_allow_html=True)

PAGES = [
    "🏠 Executive Overview",
    "🔬 Material Intelligence",
    "📈 Commodity Risk / Signals",
    "🏗️ Infrastructure Credit Risk",
    "🌪️ Insurance Catastrophe Risk",
    "🌱 ESG Analytics",
    "🧬 Inverse Material Design",
    "🎮 MatRisk Lab",
]
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")

st.sidebar.divider()
st.sidebar.caption("**Data Status**")
data_ready = _data_dir_ready()
if data_ready:
    st.sidebar.success("✅ DS1–DS6 datasets ready")
else:
    st.sidebar.error("❌ Datasets not found")
    st.sidebar.caption(f"Expected in: `{mr.DATA_DIR}`")

st.sidebar.divider()
st.sidebar.caption(
    "MatRisk AI — Dual-domain system connecting material-science "
    "intelligence to financial risk modelling."
)

# ---------------------------------------------------------------------------
# Dataset missing warning (graceful degradation)
# ---------------------------------------------------------------------------
if not data_ready and page != PAGES[0]:
    st.markdown("""
<div class='main-header'>
    <h1>⚗️ MatRisk AI</h1>
    <p>Predictive Material Intelligence for Financial Risk Modelling</p>
</div>
""", unsafe_allow_html=True)
    st.error(
        f"**Datasets not found.** Expected in `{mr.DATA_DIR}`\n\n"
        "Please place DS1–DS6 CSV files in `matrisk_extracted/` next to `matrisk_ai.py`.\n\n"
        "See **README.md → Dataset section** for file names and format."
    )
    st.info("The **Executive Overview** page works without datasets and shows the system architecture.")
    st.stop()

# ===========================================================================
# PAGE 1 — EXECUTIVE OVERVIEW (works without datasets)
# ===========================================================================
if page == PAGES[0]:
    st.markdown("""
<div class='main-header'>
    <h1>⚗️ MatRisk AI — Executive Overview</h1>
    <p>Dual-domain AI system: Material Science Intelligence → Financial Risk Modelling</p>
</div>
""", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Datasets", "DS1–DS6", "6 sources")
    col2.metric("Materials Covered", "5,500", "DS1")
    col3.metric("Bridge Assets", "5,000", "DS3")

    col4, col5, col6 = st.columns(3)
    col4.metric("Commodity Price History", "10 Years", "DS2")
    col5.metric("Daily Cross-Domain Rows", "~18k", "DS4")
    col6.metric("Historical Failures", "2,000", "DS6")

    st.divider()
    st.subheader("🏛️ System Architecture")

    st.markdown("""
```mermaid
flowchart TD
    DS1[DS1 Material Properties] --> DL[Data Layer]
    DS2[DS2 Commodity Prices] --> DL
    DS3[DS3 Infrastructure Bridges] --> DL
    DS4[DS4 Cross-Domain Features] --> DL
    DS5[DS5 Element Prices] --> DL
    DS6[DS6 Historical Failures] --> DL

    DL --> MI[🔬 Material Intelligence\\nMagpie Featuriser + CGNN Stand-in]
    MI --> PC[⚙️ Physics Constraints\\nPINN Elastic Laws + Audit]
    PC --> CDL[Cross-Domain Feature Layer\\nMQI × Technical Signal Interaction]

    CDL --> CE[📈 Commodity Signal Engine\\nLightGBM Walk-Forward Backtest]
    CDL --> CR[🏗️ Credit Risk Model\\nCox-PH Survival → PD/LGD/EL]
    CDL --> IC[🌪️ Insurance Cat Model\\nCompound-Poisson → TVaR]
    CDL --> ESG[🌱 ESG Module\\nCarbon Intensity + Green Bond Scoring]
    CDL --> GAN[🧬 Inverse Designer\\nEvolutionary GAN-lite]

    CE --> DASH[🖥️ Dashboard + MatRisk Lab]
    CR --> DASH
    IC --> DASH
    ESG --> DASH
    GAN --> DASH
```
""")

    st.divider()
    st.subheader("📊 Module Summary")

    modules = [
        ("🔬 Material Intelligence", "Magpie-lite featuriser + gradient-boosted ensemble (CGNN stand-in). Predicts bulk modulus, shear modulus, band gap, formation energy.", "DS1"),
        ("⚙️ Physics Constraints", "PINN-style elastic consistency correction. Enforces E=2G(1+ν)=3K(1-2ν), -1<ν<0.5, K>0, G>0. Audits pass rate.", "DS1"),
        ("📈 Commodity Signals", "LightGBM walk-forward backtest over 10yr price history. Ablation: traditional-only vs traditional+material (MQI, supply disruption, green premium).", "DS2 + DS4"),
        ("🏗️ Credit Risk", "Cox-PH survival model → 5y/10y PD, LGD (calibrated from DS6), EAD, EL. Risk grade classification per bridge asset.", "DS3 + DS6"),
        ("🌪️ Insurance Cat", "Frequency-severity compound-Poisson Monte Carlo. TVaR at 99.5th percentile for reserve estimation.", "DS6"),
        ("🌱 ESG Analytics", "Carbon intensity (virgin vs recycled), substitution impact, ICMA-style green-bond eligibility.", "DS4"),
        ("🧬 Inverse Design", "Cost-constrained evolutionary search (GAN-lite). Targets property ranges with DS5 element price budget.", "DS5"),
        ("🎮 MatRisk Lab", "6-level campaign simulator. Gamified portfolio of infrastructure assets + commodity book. 1000-point scoring engine.", "DS2 + DS3"),
    ]
    for name, desc, datasets in modules:
        with st.expander(f"{name} — Datasets: {datasets}"):
            st.write(desc)

    st.divider()
    if data_ready:
        st.subheader("📁 Available Output Artifacts")
        output_dir = mr.OUTPUT_DIR
        if output_dir.exists():
            csv_files = list(output_dir.glob("*.csv"))
            if csv_files:
                for f in csv_files:
                    size_kb = f.stat().st_size / 1024
                    st.write(f"📄 `{f.name}` — {size_kb:.1f} KB")
            else:
                st.info("No output CSVs yet. Run `python matrisk_ai.py --all` or use the `make train` command.")
    else:
        st.info(
            "📂 Place DS1–DS6 CSV files in `matrisk_extracted/` to unlock all dashboard pages.\n\n"
            "Run: `python matrisk_ai.py --all` to generate output artifacts."
        )

# ===========================================================================
# PAGE 2 — MATERIAL INTELLIGENCE
# ===========================================================================
elif page == PAGES[1]:
    st.markdown("""
<div class='main-header'>
    <h1>🔬 Material Intelligence</h1>
    <p>CGNN/PINN stand-in: multi-property prediction with physics constraint enforcement</p>
</div>
""", unsafe_allow_html=True)

    model, results, ds1 = get_material_model()

    # --- Model performance
    st.subheader("📊 5-Fold CV Performance (stratified by crystal system)")
    perf_rows = []
    for target in model.TARGETS:
        perf_rows.append({
            "Property": target,
            "MAE (CV)": round(results.mae[target], 4),
            "Benchmark Target": results.benchmark_target[target],
            "Status": "✅ PASS" if results.mae[target] <= results.benchmark_target[target] else "⚠️ WATCH",
        })
    st.dataframe(pd.DataFrame(perf_rows), use_container_width=True, hide_index=True)

    pa = results.physics_audit
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Physics Pass Rate", f"{pa['overall_physics_pass_rate']*100:.1f}%", "target >95%")
    c2.metric("Elastic Consistency", f"{pa['elastic_consistency_pass_rate']*100:.1f}%")
    c3.metric("Poisson Bounds", f"{pa['poisson_bounds_pass_rate']*100:.1f}%")
    c4.metric("Thermodynamic Stability", f"{pa['stability_pass_rate']*100:.1f}%")

    st.divider()

    # --- Composition predictor
    col_left, col_right = st.columns([1, 2])
    with col_left:
        st.subheader("🧪 Predict Properties")
        formula = st.text_input("Chemical formula", value="Fe2O3",
                                  help="E.g. Fe2O3, NiAl, Cu3Au, BaTiO3")
        crystal_system = st.selectbox("Crystal system",
            ["cubic", "hexagonal", "tetragonal", "orthorhombic",
             "monoclinic", "triclinic", "trigonal"])
        category = st.selectbox("Category", ["Alloy", "Oxide", "Ceramic", "Pure Metal"])
        predict_clicked = st.button("⚡ Predict Properties", type="primary", use_container_width=True)

    with col_right:
        if predict_clicked:
            composition = mr.parse_formula(formula)
            if not composition:
                st.error("Could not parse formula. Try e.g. Fe2O3, NiAl.")
            else:
                total = sum(composition.values()) or 1.0
                comp_fracs = {el: n / total for el, n in composition.items()}
                pred = model.predict_from_composition(comp_fracs, crystal_system, category)

                st.subheader("Predicted Properties")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Bulk Modulus (GPa)", f"{pred['bulk_modulus_GPa']:.1f}")
                m2.metric("Shear Modulus (GPa)", f"{pred['shear_modulus_GPa']:.1f}")
                m3.metric("Band Gap (eV)", f"{pred['band_gap_eV']:.2f}")
                m4.metric("Formation Energy (eV/atom)", f"{pred['formation_energy_per_atom_eV']:.3f}")
                st.caption(f"Implied Poisson's ratio (PINN-corrected): {pred['poisson_ratio_implied']:.3f}")

                valid = (pred["bulk_modulus_GPa"] > 0 and pred["shear_modulus_GPa"] > 0
                         and -1 < pred["poisson_ratio_implied"] < 0.5)
                if valid:
                    st.success("✅ Physically valid — all elastic constraints satisfied")
                else:
                    st.error("❌ Fails physics constraints")

                st.subheader("5 Most Similar Materials (by crystal system + bulk modulus)")
                similar = ds1[ds1["crystal_system"] == crystal_system].copy()
                if not similar.empty:
                    similar["diff"] = (similar["bulk_modulus_GPa"] - pred["bulk_modulus_GPa"]).abs()
                    similar = similar.nsmallest(5, "diff")[
                        ["formula", "crystal_system", "category", "bulk_modulus_GPa",
                         "shear_modulus_GPa", "band_gap_eV", "formation_energy_per_atom_eV"]
                    ]
                    st.dataframe(similar, use_container_width=True, hide_index=True)
                else:
                    st.info("No materials with this crystal system in the sample dataset.")
        else:
            st.info("👈 Enter a composition and click **Predict Properties**.")

    st.divider()
    st.subheader("📊 Top 20 Feature Importances (bulk modulus model)")
    fi = results.feature_importance.set_index("feature")
    st.bar_chart(fi["importance"], height=350)

# ===========================================================================
# PAGE 3 — COMMODITY RISK / SIGNALS
# ===========================================================================
elif page == PAGES[2]:
    st.markdown("""
<div class='main-header'>
    <h1>📈 Commodity Risk / Signals</h1>
    <p>Traditional technicals + MatRisk material-science signals (MQI, supply disruption) — walk-forward backtest</p>
</div>
""", unsafe_allow_html=True)

    engine, prices, cross = get_commodity_engine()
    commodities = sorted(prices["commodity"].unique().tolist())
    commodity = st.selectbox("Select commodity", commodities,
                              index=commodities.index("Steel_HRC") if "Steel_HRC" in commodities else 0)

    price_df = prices[prices.commodity == commodity].sort_values("date").set_index("date")
    cross_df = cross[cross.commodity == commodity].sort_values("date").set_index("date")

    c1, c2, c3 = st.columns(3)
    if not price_df.empty:
        latest_price = price_df["close"].iloc[-1]
        price_1m_ago = price_df["close"].iloc[-22] if len(price_df) > 22 else price_df["close"].iloc[0]
        c1.metric("Latest Close", f"{latest_price:.2f}", f"{(latest_price/price_1m_ago - 1)*100:+.1f}% (1M)")
        c2.metric("Volatility (21d ann.)", f"{price_df.get('volatility_21d_ann', pd.Series([0.0])).iloc[-1]*100:.1f}%"
                  if "volatility_21d_ann" in price_df.columns else "N/A")
    if not cross_df.empty and "mqi" in cross_df.columns:
        c3.metric("Material Quality Index (MQI)", f"{cross_df['mqi'].iloc[-1]:.3f}")

    st.subheader(f"{commodity} — 10-Year Price History")
    st.line_chart(price_df["close"], height=200)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Material Quality Index (MQI) Trend")
        if "mqi" in cross_df.columns:
            st.line_chart(cross_df[["mqi", "mqi_21d_trend"]].dropna(), height=180)
        if not cross_df.empty:
            latest = cross_df.iloc[-1]
            m1, m2 = st.columns(2)
            m1.metric("Supply Disruption Prob", f"{latest.get('supply_disruption_prob', 0):.2f}")
            m2.metric("Herfindahl Index", f"{latest.get('herfindahl_index', 0):.2f}")

    with col2:
        st.subheader("Substitution & Green Premium")
        if "substitution_elasticity" in cross_df.columns:
            st.line_chart(cross_df[["substitution_elasticity"]].dropna(), height=180)
        if not cross_df.empty:
            latest = cross_df.iloc[-1]
            m1, m2 = st.columns(2)
            m1.metric("Subst. Elasticity", f"{latest.get('substitution_elasticity', 0):.2f}")
            m2.metric("Green Premium ($/kg)", f"{latest.get('green_premium_per_kg', 0):.2f}")

    st.divider()
    st.subheader("🔬 Ablation Study — Does the Material Signal Add Alpha?")
    st.caption(
        "Walk-forward LightGBM backtest comparing:\n"
        "- **A_traditional_only**: Standard technicals (RSI, MACD, Bollinger, momentum)\n"
        "- **B_traditional_plus_material**: + MQI, supply disruption, substitution elasticity, green premium\n"
        "- **D_full_with_interaction**: + MQI × term spread cross-domain interaction term"
    )
    if st.button("▶️ Run Ablation Study", type="primary"):
        with st.spinner("Running walk-forward backtest across rolling windows..."):
            ablation = run_ablation(engine, commodity)
        st.dataframe(ablation.style.format({
            "sharpe": "{:.3f}", "hit_rate": "{:.2%}",
            "max_drawdown": "{:.2%}", "cum_return": "{:.2%}"
        }), use_container_width=True, hide_index=True)
        st.subheader("Sharpe Ratio Comparison")
        st.bar_chart(ablation.set_index("variant")[["sharpe"]], height=280)
    else:
        st.info("Click **Run Ablation Study** to compare traditional vs. material-enhanced signals (~30-60s).")

# ===========================================================================
# PAGE 4 — INFRASTRUCTURE CREDIT RISK
# ===========================================================================
elif page == PAGES[3]:
    st.markdown("""
<div class='main-header'>
    <h1>🏗️ Infrastructure Credit Risk</h1>
    <p>Cox-PH survival model → PD / LGD / EL per bridge asset</p>
</div>
""", unsafe_allow_html=True)

    model, result, bridges, failures = get_credit_model()
    portfolio = result.portfolio

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cox PH Concordance Index", f"{result.concordance_index:.3f}", "target >0.70")
    c2.metric("Portfolio EL (5y)", f"${portfolio['EL_5y_M'].sum():,.1f}M")
    c3.metric("Portfolio EL (10y)", f"${portfolio['EL_10y_M'].sum():,.1f}M")
    c4.metric("# Bridge Assets", f"{len(portfolio):,}")

    # Risk grade distribution
    grade_counts = portfolio["risk_grade"].value_counts()
    st.divider()
    col_grades, col_el = st.columns(2)
    with col_grades:
        st.subheader("Risk Grade Distribution")
        grade_pct = (grade_counts / grade_counts.sum() * 100).round(1)
        for grade, pct in grade_pct.items():
            colour = {"Investment Grade": "🟢", "Speculative Grade": "🟡", "High Risk": "🔴"}.get(grade, "⚪")
            st.write(f"{colour} **{grade}**: {grade_counts[grade]:,} assets ({pct}%)")
    with col_el:
        st.subheader("Expected Loss Distribution (5y, $M)")
        el_hist = portfolio["EL_5y_M"].clip(upper=portfolio["EL_5y_M"].quantile(0.99))
        st.bar_chart(el_hist.value_counts(bins=20, sort=False), height=200)

    st.divider()
    st.subheader("Portfolio Risk Table (sample)")

    def _highlight_grade(row):
        colour = {"Investment Grade": "#1a3d1a", "Speculative Grade": "#3d3d1a",
                  "High Risk": "#3d1a1a"}.get(str(row.get("risk_grade", "")), "")
        return [f"background-color: {colour}; color: white"] * len(row)

    display_cols = ["bridge_id", "bridge_type", "material", "age_years",
                    "condition_rating", "PD_5y", "PD_10y", "LGD", "EL_5y_M", "risk_grade"]
    disp = portfolio[display_cols].head(50)
    st.dataframe(
        disp.style
            .apply(_highlight_grade, axis=1)
            .format({"PD_5y": "{:.1%}", "PD_10y": "{:.1%}", "LGD": "{:.1%}",
                     "EL_5y_M": "${:.3f}M", "age_years": "{:.0f}"}),
        use_container_width=True, hide_index=True,
    )

    st.divider()
    st.subheader("🔍 Per-Asset Survival Curve")
    bridge_id = st.selectbox("Select bridge", portfolio["bridge_id"].tolist())
    asset_row = bridges[bridges["bridge_id"] == bridge_id].iloc[0]
    feats = model._featurise(pd.DataFrame([asset_row])).reindex(columns=model.feature_cols, fill_value=0)
    surv = model.cph.predict_survival_function(feats)
    surv_df = pd.DataFrame({"Survival Probability": surv.iloc[:, 0].values}, index=surv.index)
    st.line_chart(surv_df, height=220)

    scored = model.score_single_asset(asset_row)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PD (5y)", f"{scored['PD_5y']:.1%}")
    c2.metric("LGD", f"{scored['LGD']:.1%}")
    c3.metric("EAD ($M)", f"{scored['EAD_M']:.1f}")
    c4.metric("EL 5y ($M)", f"{scored['EL_5y_M']:.3f}")

# ===========================================================================
# PAGE 5 — INSURANCE CATASTROPHE RISK
# ===========================================================================
elif page == PAGES[4]:
    st.markdown("""
<div class='main-header'>
    <h1>🌪️ Insurance Catastrophe Risk</h1>
    <p>Compound-Poisson frequency × log-normal severity → TVaR reserve metric</p>
</div>
""", unsafe_allow_html=True)

    structure_options = ["ALL", "Bridge", "Building", "Pipeline", "Power Plant"]
    col_s, col_n = st.columns([2, 1])
    with col_s:
        structure_type = st.selectbox("Structure type", structure_options)
    with col_n:
        n_years = st.select_slider("Simulation years", [10000, 50000, 100000], value=50000)

    if st.button("▶️ Run Catastrophe Simulation", type="primary"):
        with st.spinner(f"Simulating {n_years:,} years of annual aggregate losses..."):
            result = run_cat_sim(structure_type, n_years)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Event Frequency (λ/yr)", f"{result.lambda_per_year:.2f}")
        c2.metric("E[Annual Loss]", f"${result.expected_annual_loss:,.0f}")
        c3.metric("VaR 99%", f"${result.var_99:,.0f}")
        c4.metric("TVaR 99.5% (Reserve)", f"${result.tvar_995:,.0f}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Log-Normal Severity Parameters")
            st.metric("μ (log-scale)", f"{result.severity_mu:.3f}")
            st.metric("σ (log-scale)", f"{result.severity_sigma:.3f}")
            mean_sev = np.exp(result.severity_mu + result.severity_sigma ** 2 / 2)
            st.metric("Mean Severity ($)", f"{mean_sev:,.0f}")

        with col_b:
            st.subheader("VaR / TVaR Ladder")
            var_df = pd.DataFrame({
                "Percentile": ["VaR 95%", "VaR 99%", "TVaR 99.5% (Regulatory Reserve)"],
                "Annual Loss ($)": [result.var_95, result.var_99, result.tvar_995]
            })
            st.dataframe(var_df.style.format({"Annual Loss ($)": "${:,.0f}"}),
                         use_container_width=True, hide_index=True)

        st.subheader("Simulated Annual Loss Distribution (histogram)")
        loss_clip = np.clip(result.simulated_losses, 0, np.percentile(result.simulated_losses, 99.5))
        counts, bins = np.histogram(loss_clip, bins=80)
        hist_df = pd.DataFrame({"Annual Loss ($)": bins[:-1], "Frequency": counts}).set_index("Annual Loss ($)")
        st.bar_chart(hist_df, height=250)
    else:
        st.info("Select a structure type and click **Run Catastrophe Simulation**.")

# ===========================================================================
# PAGE 6 — ESG ANALYTICS
# ===========================================================================
elif page == PAGES[5]:
    st.markdown("""
<div class='main-header'>
    <h1>🌱 ESG Analytics</h1>
    <p>Carbon intensity, substitution impact, and green-bond eligibility</p>
</div>
""", unsafe_allow_html=True)

    cross = get_crossdomain_data()
    esg = mr.ESGModule()
    summary = esg.carbon_intensity_summary(cross)

    st.subheader("Carbon Intensity — Virgin vs. Recycled")
    st.dataframe(summary.style.format({
        "carbon_intensity_virgin": "{:.3f}",
        "carbon_intensity_recycled": "{:.3f}",
        "green_premium_per_kg": "${:.3f}",
        "carbon_reduction_pct": "{:.1f}%",
    }), use_container_width=True, hide_index=True)

    chart_df = summary.set_index("commodity")[
        ["carbon_intensity_virgin", "carbon_intensity_recycled"]
    ]
    st.bar_chart(chart_df, height=280)

    st.divider()
    col_esg1, col_esg2 = st.columns(2)

    with col_esg1:
        st.subheader("🔄 Substitution Impact Calculator")
        commodities = summary["commodity"].tolist()
        commodity = st.selectbox("Commodity", commodities, key="esg_commodity")
        tonnage = st.slider("Tonnage (tonnes)", 100, 20000, 5000, step=100)

        impact = esg.substitution_impact(cross, commodity, tonnage=tonnage)
        st.metric("CO₂ Saved (kg)", f"{impact['co2_saved_kg']:,.0f}")
        st.metric("Additional Cost ($)", f"{impact['additional_cost_usd']:,.0f}")
        st.metric("Cost per tonne CO₂ avoided ($)", f"{impact['cost_per_tonne_co2_avoided']:,.0f}")

    with col_esg2:
        st.subheader("💚 Green Bond Eligibility (ICMA Heuristic)")
        esg_improvement = st.number_input("ESG score improvement", value=1.0, step=0.5, min_value=-10.0)
        row = summary[summary["commodity"] == commodity].iloc[0]
        carbon_red = row["carbon_reduction_pct"]
        eligible = esg.green_bond_eligibility(esg_improvement, carbon_red)

        if eligible:
            st.success(f"✅ **ELIGIBLE** — Carbon reduction: {carbon_red:.1f}% (≥20% threshold)\n\n"
                       f"ESG improvement: {esg_improvement:+.1f}")
        else:
            st.warning(f"❌ **NOT ELIGIBLE** — Carbon reduction: {carbon_red:.1f}% (<20% threshold) "
                       f"or ESG improvement ≤0")

        st.divider()
        st.subheader("Eligibility Summary Across Commodities")
        elig_rows = []
        for _, r in summary.iterrows():
            elig_rows.append({
                "Commodity": r["commodity"],
                "Carbon Reduction %": round(r["carbon_reduction_pct"], 1),
                "Eligible (at ESG score +1)": "✅" if esg.green_bond_eligibility(1.0, r["carbon_reduction_pct"]) else "❌",
            })
        st.dataframe(pd.DataFrame(elig_rows), use_container_width=True, hide_index=True)

# ===========================================================================
# PAGE 7 — INVERSE MATERIAL DESIGN
# ===========================================================================
elif page == PAGES[6]:
    st.markdown("""
<div class='main-header'>
    <h1>🧬 Inverse Material Design</h1>
    <p>GAN-lite evolutionary search: set target properties + cost budget → generate candidate alloys</p>
</div>
""", unsafe_allow_html=True)

    model, _, _ = get_material_model()
    element_prices = get_element_prices()

    col_t, col_c = st.columns(2)
    with col_t:
        st.subheader("Target Properties")
        bulk_range = st.slider("Bulk modulus target (GPa)", 0, 400, (150, 200))
        shear_range = st.slider("Shear modulus target (GPa)", 0, 250, (70, 100))

    with col_c:
        st.subheader("Constraints & Search")
        cost_budget = st.slider("Cost budget ($/kg)", 1.0, 200.0, 15.0)
        elements = st.multiselect(
            "Element pool",
            ["Fe", "Al", "Ti", "Cr", "Mn", "Ni", "Si", "V", "Cu", "Co", "Mo", "Zn", "W", "Nb"],
            default=["Fe", "Al", "Ti", "Cr", "Mn", "Ni", "Si", "V"],
        )
        population = st.slider("Population size", 20, 100, 60)
        generations = st.slider("Generations", 10, 80, 40)

    if st.button("🚀 Generate Candidates", type="primary"):
        designer = mr.CostConstrainedInverseDesigner(model, element_prices)
        with st.spinner(f"Running evolutionary search ({generations} generations, pop={population})..."):
            candidates = designer.generate(
                target_properties={
                    "bulk_modulus_GPa": tuple(bulk_range),
                    "shear_modulus_GPa": tuple(shear_range),
                },
                cost_budget_per_kg=cost_budget,
                element_pool=elements or None,
                population=population,
                generations=generations,
                verbose=False,
            )

        st.subheader(f"Top {len(candidates)} Candidate Compositions")
        phys_rate = candidates["physically_valid"].mean() * 100
        cost_rate = candidates["within_budget"].mean() * 100
        c1, c2, c3 = st.columns(3)
        c1.metric("Candidates", len(candidates))
        c2.metric("Physically Valid", f"{phys_rate:.0f}%")
        c3.metric("Within Cost Budget", f"{cost_rate:.0f}%")

        def _flag(v):
            return "✅" if v else "❌"

        display = candidates.copy()
        display["physically_valid"] = display["physically_valid"].map(_flag)
        display["within_budget"] = display["within_budget"].map(_flag)
        st.dataframe(display.style.format({
            "fitness_score": "{:.3f}",
            "predicted_bulk_modulus_GPa": "{:.1f}",
            "predicted_shear_modulus_GPa": "{:.1f}",
            "predicted_band_gap_eV": "{:.2f}",
            "predicted_formation_energy_eV": "{:.3f}",
            "cost_usd_per_kg": "${:.2f}",
        }), use_container_width=True, hide_index=True)

        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            st.subheader("Property vs. Cost")
            st.scatter_chart(candidates, x="cost_usd_per_kg", y="predicted_bulk_modulus_GPa",
                             color="predicted_shear_modulus_GPa", height=250)
        with col_chart2:
            st.subheader("Bulk vs. Shear Modulus")
            st.scatter_chart(candidates, x="predicted_shear_modulus_GPa",
                             y="predicted_bulk_modulus_GPa", height=250)
    else:
        st.info("Set target properties and constraints, then click **Generate Candidates**.")

# ===========================================================================
# PAGE 8 — MATRISK LAB
# ===========================================================================
elif page == PAGES[7]:
    st.markdown("""
<div class='main-header'>
    <h1>🎮 MatRisk Lab</h1>
    <p>Gamified portfolio simulation: infrastructure assets + commodity book + material-science scenarios</p>
</div>
""", unsafe_allow_html=True)

    st.subheader("📚 Available Scenarios")
    for key, sc in mr.SCENARIO_LIBRARY.items():
        with st.expander(f"**{sc.name}** — `{key}`"):
            st.write(f"**Trigger:** {sc.material_trigger}")
            st.write(f"**Affected commodities:** {', '.join(sc.affected_commodities)}")
            shocks_str = ", ".join(f"{c}: {v:+.0%}" for c, v in sc.price_shock_pct.items())
            st.write(f"**Price shocks:** {shocks_str}")
            if sc.rul_shock_pct:
                rul_str = ", ".join(f"{m}: {v:+.0%}" for m, v in sc.rul_shock_pct.items())
                st.write(f"**RUL impact:** {rul_str}")
            st.info(f"**Optimal response:** {sc.optimal_response}")

    st.divider()
    st.subheader("🚀 Run Campaign Simulation")

    col_l, col_s = st.columns(2)
    with col_l:
        level = st.slider("Campaign level", 1, 6, 1)
        n_assets = st.slider("Portfolio assets", 1, 10, 3)
    with col_s:
        n_commodities = st.slider("Commodity positions", 1, 8, 3)
        scenario_key = st.selectbox("Inject scenario", list(mr.SCENARIO_LIBRARY.keys()))

    if st.button("▶️ Run Level", type="primary"):
        with st.spinner("Running campaign level simulation..."):
            model_cr, result_cr, bridges, _ = get_credit_model()
            prices = mr.MatRiskDataLoader.load_commodity_prices()
            game = mr.MatRiskLabGame(model_cr, bridges, prices, seed=42)
            level_result = game.run_campaign_level(
                level=level, n_assets=n_assets, n_commodities=n_commodities,
                scenario_keys=[scenario_key], verbose=False
            )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Score", f"{level_result['total_score']} / 1000")
        c2.metric("Player Return", f"{level_result['player_return']:+.2%}")
        c3.metric("AI Benchmark Return", f"{level_result['ai_return']:+.2%}")
        c4.metric("Avg Portfolio PD (5y)", f"{level_result['avg_portfolio_PD_5y']:.2%}")

        st.subheader("📊 Score Breakdown")
        scores = level_result["scores"]
        score_df = pd.DataFrame([
            {"Category": k.replace("_", " ").title(), "Points": v, "Max": 250}
            for k, v in scores.items()
        ])
        st.dataframe(score_df, use_container_width=True, hide_index=True)
        st.bar_chart(score_df.set_index("Category")["Points"], height=250)

        if level_result["total_score"] >= 800:
            st.success("🏆 Excellent performance! You outperformed the AI benchmark.")
        elif level_result["total_score"] >= 600:
            st.info("📈 Good performance. Review material science response for improvement.")
        else:
            st.warning("📉 Below benchmark. Study the scenario library and optimal responses.")

    st.divider()
    st.subheader("📋 Scoring Framework (Section B2.1 — 1000 points per level)")
    scoring_info = pd.DataFrame([
        ("Portfolio Return", 250, "Relative to AI benchmark return"),
        ("Risk Management", 250, "Sharpe ratio + maximum drawdown"),
        ("Material Science Application", 250, "Correct scenario response rate"),
        ("Insurance + ESG", 250, "Loss ratio accuracy + ESG score improvement"),
    ], columns=["Category", "Max Points", "Description"])
    st.dataframe(scoring_info, use_container_width=True, hide_index=True)
