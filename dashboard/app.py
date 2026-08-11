"""
MatRisk AI — Streamlit Dashboard (Part 6 deliverable)

5 pages, each wired directly into the classes already defined in matrisk_ai.py
(no logic is duplicated here — the dashboard is a thin UI layer over the
existing MaterialPropertyModel / CommoditySignalEngine /
InfrastructureCreditRiskModel / CostConstrainedInverseDesigner / ESGModule):

  1. Material Property Explorer  -> MaterialPropertyModel
  2. Commodity Signal Dashboard  -> CommoditySignalEngine
  3. Infrastructure Risk Scorer  -> InfrastructureCreditRiskModel
  4. Inverse Material Designer   -> CostConstrainedInverseDesigner
  5. ESG Impact Analyser         -> ESGModule

Run from the repository root with:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Make matrisk_ai.py (repo root) importable regardless of the CWD Streamlit
# was launched from.
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matrisk_ai as mr  # noqa: E402  (import must follow sys.path fix)

st.set_page_config(
    page_title="MatRisk AI Dashboard",
    page_icon="🧪",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Cached data / model loaders — each pipeline is fit ONCE per session and
# reused across page switches (fitting is the expensive part; predicting/
# scoring from an already-fit model is cheap).
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _data_dir_ready() -> bool:
    return mr.DATA_DIR.exists() and mr.DS1_MATERIAL_PROPERTIES.exists()


@st.cache_resource(show_spinner="Training material property model (CGNN/PINN stand-in)...")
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


@st.cache_resource(show_spinner="Training infrastructure credit risk model (Cox PH survival)...")
def get_credit_model():
    bridges = mr.MatRiskDataLoader.load_infrastructure_bridges()
    failures = mr.MatRiskDataLoader.load_historical_failures()
    model = mr.InfrastructureCreditRiskModel()
    result = model.fit(bridges, failures, verbose=False)
    return model, result, bridges, failures


@st.cache_data(show_spinner=False)
def get_element_prices():
    return mr.MatRiskDataLoader.load_element_prices()


@st.cache_data(show_spinner="Running walk-forward ablation study (this can take a minute)...")
def run_ablation(_engine, commodity: str):
    return _engine.ablation_study(commodity=commodity)


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

st.sidebar.title("🧪 MatRisk AI")
st.sidebar.caption("Predictive material intelligence for financial risk")

PAGES = [
    "1. Material Property Explorer",
    "2. Commodity Signal Dashboard",
    "3. Infrastructure Risk Scorer",
    "4. Inverse Material Designer",
    "5. ESG Impact Analyser",
]
page = st.sidebar.radio("Navigate", PAGES)

if not _data_dir_ready():
    st.error(
        f"DS1-DS6 sample data not found under `{mr.DATA_DIR}`.\n\n"
        "Unzip `MatRisk-Data-Set-Sample.zip` into a `matrisk_extracted/` "
        "folder next to `matrisk_ai.py` before launching the dashboard "
        "(see README.md 'Setup')."
    )
    st.stop()

# ===========================================================================
# PAGE 1 — MATERIAL PROPERTY EXPLORER
# ===========================================================================
if page == PAGES[0]:
    st.header("🔬 Material Property Explorer")
    st.caption(
        "Enter a composition, get CGNN-style multi-property predictions with "
        "physics-consistency correction, and compare against similar materials."
    )

    model, results, ds1 = get_material_model()

    col_left, col_right = st.columns([1, 2])

    with col_left:
        st.subheader("Composition")
        formula = st.text_input("Chemical formula", value="Fe2O3")
        crystal_system = st.selectbox(
            "Crystal system",
            ["cubic", "hexagonal", "tetragonal", "orthorhombic",
             "monoclinic", "triclinic", "trigonal"],
        )
        category = st.selectbox("Category", ["Alloy", "Oxide", "Ceramic", "Pure Metal"])
        predict_clicked = st.button("Predict properties", type="primary")

    with col_right:
        if predict_clicked:
            composition = mr.parse_formula(formula)
            total = sum(composition.values()) or 1.0
            comp_fracs = {el: n / total for el, n in composition.items()}
            pred = model.predict_from_composition(comp_fracs, crystal_system, category)

            st.subheader("Predicted properties")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Bulk modulus (GPa)", f"{pred['bulk_modulus_GPa']:.1f}")
            m2.metric("Shear modulus (GPa)", f"{pred['shear_modulus_GPa']:.1f}")
            m3.metric("Band gap (eV)", f"{pred['band_gap_eV']:.2f}")
            m4.metric("Formation energy (eV/atom)", f"{pred['formation_energy_per_atom_eV']:.3f}")
            st.caption(f"Implied Poisson's ratio (physics-corrected): {pred['poisson_ratio_implied']:.3f}")

            valid = (pred["bulk_modulus_GPa"] > 0 and pred["shear_modulus_GPa"] > 0
                     and -1 < pred["poisson_ratio_implied"] < 0.5)
            st.success("✅ Physically valid") if valid else st.error("❌ Fails physics constraints")

            st.subheader("5 most similar materials in DS1 (same crystal system)")
            similar = ds1[ds1["crystal_system"] == crystal_system].copy()
            if not similar.empty:
                similar["bulk_modulus_diff"] = (similar["bulk_modulus_GPa"] - pred["bulk_modulus_GPa"]).abs()
                similar = similar.nsmallest(5, "bulk_modulus_diff")[
                    ["formula", "crystal_system", "category", "bulk_modulus_GPa",
                     "shear_modulus_GPa", "band_gap_eV", "formation_energy_per_atom_eV"]
                ]
                st.dataframe(similar, use_container_width=True, hide_index=True)
            else:
                st.info("No materials with this crystal system in the sample dataset.")
        else:
            st.info("Enter a composition on the left and click **Predict properties**.")

    st.divider()
    st.subheader("Model performance (5-fold CV, stratified by crystal system)")
    perf_rows = []
    for target in model.TARGETS:
        perf_rows.append({
            "property": target,
            "MAE": round(results.mae[target], 4),
            "benchmark_target": results.benchmark_target[target],
            "status": "PASS" if results.mae[target] <= results.benchmark_target[target] else "WATCH",
        })
    st.dataframe(pd.DataFrame(perf_rows), use_container_width=True, hide_index=True)
    st.caption(
        f"Physics constraint satisfaction: "
        f"{results.physics_audit['overall_physics_pass_rate']*100:.1f}% (target > 95%)"
    )

    st.subheader("Top 20 feature importances (SHAP-style, bulk modulus model)")
    fi = results.feature_importance.set_index("feature")
    st.bar_chart(fi["importance"])

# ===========================================================================
# PAGE 2 — COMMODITY SIGNAL DASHBOARD
# ===========================================================================
elif page == PAGES[1]:
    st.header("📈 Commodity Signal Dashboard")
    st.caption(
        "Traditional technicals + MatRisk material-science signals (MQI, "
        "supply disruption probability), with a walk-forward ablation study."
    )

    engine, prices, cross = get_commodity_engine()
    commodities = sorted(prices["commodity"].unique().tolist())
    commodity = st.selectbox("Commodity", commodities,
                              index=commodities.index("Steel_HRC") if "Steel_HRC" in commodities else 0)

    price_df = prices[prices.commodity == commodity].sort_values("date").set_index("date")
    cross_df = cross[cross.commodity == commodity].sort_values("date").set_index("date")

    st.subheader(f"{commodity} — price history")
    st.line_chart(price_df["close"])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Material Quality Index (MQI)")
        if "mqi" in cross_df.columns:
            st.line_chart(cross_df["mqi"])
        latest = cross_df.iloc[-1] if not cross_df.empty else None
        if latest is not None:
            st.metric("Supply disruption probability", f"{latest.get('supply_disruption_prob', 0):.2f}")
    with col2:
        st.subheader("Substitution elasticity")
        if "substitution_elasticity" in cross_df.columns:
            st.line_chart(cross_df["substitution_elasticity"])
        if latest is not None:
            st.metric("Green premium ($/kg)", f"{latest.get('green_premium_per_kg', 0):.2f}")

    st.divider()
    st.subheader("Ablation study — does the material signal add alpha?")
    st.caption(
        "Compares walk-forward Sharpe ratio for traditional-only features vs. "
        "traditional + material-science features vs. the full model with the "
        "cross-domain interaction term. First run trains multiple LightGBM "
        "models across rolling windows — may take ~30-60s."
    )
    if st.button("Run ablation study", type="primary"):
        ablation = run_ablation(engine, commodity)
        st.dataframe(ablation, use_container_width=True, hide_index=True)
        st.bar_chart(ablation.set_index("variant")["sharpe"])
    else:
        st.info("Click **Run ablation study** to backtest traditional vs. material-enhanced signals.")

# ===========================================================================
# PAGE 3 — INFRASTRUCTURE RISK SCORER
# ===========================================================================
elif page == PAGES[2]:
    st.header("🏗️ Infrastructure Risk Scorer")
    st.caption("Survival-model-based PD / LGD / EL for the infrastructure loan portfolio.")

    model, result, bridges, failures = get_credit_model()
    portfolio = result.portfolio

    st.metric("Cox PH concordance index", f"{result.concordance_index:.3f}", help="Target > 0.70")

    m1, m2, m3 = st.columns(3)
    m1.metric("Portfolio EL (5y)", f"${portfolio['EL_5y_M'].sum():,.2f}M")
    m2.metric("Portfolio EL (10y)", f"${portfolio['EL_10y_M'].sum():,.2f}M")
    m3.metric("# Assets", f"{len(portfolio):,}")

    st.subheader("Portfolio risk table")

    def _highlight_grade(row):
        colour = {"Investment Grade": "#d4f7d4", "Speculative Grade": "#fff3c4",
                  "High Risk": "#f8d0d0"}.get(row["risk_grade"], "white")
        return [f"background-color: {colour}"] * len(row)

    st.dataframe(
        portfolio.style.apply(_highlight_grade, axis=1),
        use_container_width=True, hide_index=True,
    )

    st.subheader("Per-asset survival curve")
    bridge_id = st.selectbox("Select bridge", portfolio["bridge_id"].tolist())
    asset_row = bridges[bridges["bridge_id"] == bridge_id].iloc[0]

    feats = model._featurise(pd.DataFrame([asset_row])).reindex(columns=model.feature_cols, fill_value=0)
    surv = model.cph.predict_survival_function(feats)
    surv_df = pd.DataFrame({"survival_probability": surv.iloc[:, 0].values}, index=surv.index)
    st.line_chart(surv_df)

    scored = model.score_single_asset(asset_row)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PD (5y)", f"{scored['PD_5y']:.1%}")
    c2.metric("LGD", f"{scored['LGD']:.1%}")
    c3.metric("EAD ($M)", f"{scored['EAD_M']:.1f}")
    c4.metric("EL 5y ($M)", f"{scored['EL_5y_M']:.3f}")

# ===========================================================================
# PAGE 4 — INVERSE MATERIAL DESIGNER
# ===========================================================================
elif page == PAGES[3]:
    st.header("🧬 Inverse Material Designer")
    st.caption(
        "GAN-lite (evolutionary generator/critic loop): set target properties "
        "and a $/kg cost budget, and generate candidate alloy compositions."
    )

    model, _, _ = get_material_model()
    element_prices = get_element_prices()

    col1, col2 = st.columns(2)
    with col1:
        bulk_range = st.slider("Target bulk modulus (GPa)", 0, 400, (150, 200))
        shear_range = st.slider("Target shear modulus (GPa)", 0, 250, (70, 100))
    with col2:
        cost_budget = st.slider("Cost budget ($/kg)", 1.0, 100.0, 15.0)
        elements = st.multiselect(
            "Element pool",
            ["Fe", "Al", "Ti", "Cr", "Mn", "Ni", "Si", "V", "Cu", "Co", "Mo", "Zn"],
            default=["Fe", "Al", "Ti", "Cr", "Mn", "Ni", "Si", "V"],
        )

    if st.button("Generate candidates", type="primary"):
        designer = mr.CostConstrainedInverseDesigner(model, element_prices)
        with st.spinner("Running evolutionary search (40 generations)..."):
            candidates = designer.generate(
                target_properties={
                    "bulk_modulus_GPa": bulk_range,
                    "shear_modulus_GPa": shear_range,
                },
                cost_budget_per_kg=cost_budget,
                element_pool=elements or None,
                verbose=False,
            )
        st.subheader("Top 5 candidate compositions")

        def _flag(v):
            return "✅" if v else "❌"

        display = candidates.copy()
        display["physically_valid"] = display["physically_valid"].map(_flag)
        display["within_budget"] = display["within_budget"].map(_flag)
        st.dataframe(display, use_container_width=True, hide_index=True)

        st.subheader("Property vs. cost")
        st.scatter_chart(candidates, x="cost_usd_per_kg", y="predicted_bulk_modulus_GPa")
    else:
        st.info("Set targets and click **Generate candidates**.")

# ===========================================================================
# PAGE 5 — ESG IMPACT ANALYSER
# ===========================================================================
elif page == PAGES[4]:
    st.header("🌱 ESG Impact Analyser")
    st.caption("Carbon-intensity comparison, substitution impact, and green-bond eligibility.")

    _, _, cross = get_commodity_engine()
    esg = mr.ESGModule()

    st.subheader("Carbon intensity — virgin vs. recycled")
    summary = esg.carbon_intensity_summary(cross)
    st.dataframe(summary, use_container_width=True, hide_index=True)
    chart_df = summary.set_index("commodity")[["carbon_intensity_virgin", "carbon_intensity_recycled"]]
    st.bar_chart(chart_df)

    st.divider()
    st.subheader("Substitution impact calculator")
    commodities = summary["commodity"].tolist()
    commodity = st.selectbox("Commodity", commodities)
    tonnage = st.slider("Tonnage", 100, 20000, 5000, step=100)

    impact = esg.substitution_impact(cross, commodity, tonnage=tonnage)
    c1, c2, c3 = st.columns(3)
    c1.metric("CO₂ saved (kg)", f"{impact['co2_saved_kg']:,.0f}")
    c2.metric("Additional cost ($)", f"{impact['additional_cost_usd']:,.0f}")
    c3.metric("Cost per tonne CO₂ avoided ($)", f"{impact['cost_per_tonne_co2_avoided']:,.0f}")

    st.divider()
    st.subheader("Green bond eligibility (ICMA-style heuristic)")
    esg_improvement = st.number_input("Portfolio ESG score improvement", value=1.0, step=0.5)
    row = summary[summary["commodity"] == commodity].iloc[0]
    eligible = esg.green_bond_eligibility(esg_improvement, row["carbon_reduction_pct"])
    if eligible:
        st.success(f"✅ Eligible — carbon reduction {row['carbon_reduction_pct']:.1f}% (>= 20% threshold)")
    else:
        st.warning(f"❌ Not eligible — carbon reduction {row['carbon_reduction_pct']:.1f}% (< 20% threshold)")
