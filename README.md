# MatRisk AI — Predictive Material Intelligence for Financial Risk Modelling

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![CI](https://img.shields.io/github/actions/workflow/status/your-org/matrisk-ai/ci.yml?label=CI)
![Coverage](https://img.shields.io/badge/Coverage-≥80%25-brightgreen)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-ff4b4b?logo=streamlit)
![MLflow](https://img.shields.io/badge/Tracking-MLflow-blue)

**A dual-domain AI system that embeds material-science intelligence directly into financial risk models.**

[Overview](#overview) · [Architecture](#architecture) · [Quick Start](#quick-start) · [Dashboard](#dashboard) · [Testing](#testing) · [Docker](#docker) · [Documentation](#documentation)

</div>

---

## Overview

MatRisk AI bridges two traditionally siloed domains — **material science** and **quantitative finance** — into a single, unified risk intelligence platform.

**Problem Statement**: Commodity trading desks, infrastructure project finance teams, insurance actuaries, and ESG portfolio managers all bear financial exposure to material-science risk (corrosion, fatigue, substitution, structural failure) — yet they have no systematic way to quantify or model this exposure.

MatRisk AI solves this by:

1. **Predicting material properties** (elastic moduli, band gap, formation energy) from chemical composition using Magpie-style compositional features + gradient-boosted ensemble (CGNN stand-in)
2. **Enforcing physics constraints** (elastic law consistency, Poisson ratio bounds, thermodynamic stability) via a PINN-style correction and audit layer
3. **Generating a Material Quality Index (MQI)** that cross-pollinates with commodity price signals to improve walk-forward backtesting alpha
4. **Scoring infrastructure credit risk** (PD/LGD/EL) via a Cox-PH survival model calibrated on 5,000 bridge assets and 2,000 historical failure events
5. **Modelling insurance catastrophe risk** (TVaR at 99.5th percentile) via compound-Poisson / log-normal frequency–severity simulation
6. **Analysing ESG impact** — carbon intensity, green-bond eligibility (ICMA-style), substitution impact
7. **Inverse-designing materials** (GAN-lite evolutionary search) that satisfy target property ranges within a financial cost budget
8. **Simulating all of the above** in a gamified 6-level campaign (**MatRisk Lab**) with a 1000-point scoring engine

---

## Architecture

```mermaid
flowchart TD
    DS1[DS1: Material Properties\n5,500 compounds] --> DL[Data Access Layer\nMatRiskDataLoader]
    DS2[DS2: Commodity Prices\n10yr daily] --> DL
    DS3[DS3: Infrastructure Bridges\n5,000 assets] --> DL
    DS4[DS4: Cross-Domain Features\n~18k daily rows] --> DL
    DS5[DS5: Element Prices\nmonthly] --> DL
    DS6[DS6: Historical Failures\n2,000 events] --> DL

    DL --> MI["🔬 Material Intelligence\nMagpie-lite Featuriser\n+ XGBoost CGNN stand-in"]
    MI --> PC["⚙️ Physics Constraints\nPINN elastic laws\nPoisson bounds audit"]
    PC --> CDL["Cross-Domain Feature Layer\nMQI × Technical Signal"]

    CDL --> CE["📈 Commodity Signal Engine\nLightGBM walk-forward\nAblation study"]
    CDL --> CR["🏗️ Infrastructure Credit Risk\nCox-PH Survival\nPD / LGD / EL"]
    CDL --> IC["🌪️ Insurance Cat Model\nCompound-Poisson\nTVaR 99.5%"]
    CDL --> ESG["🌱 ESG Module\nCarbon intensity\nGreen bond scoring"]
    CDL --> GAN["🧬 Inverse Designer\nGAN-lite evolutionary\nCost-constrained"]

    CE --> DASH["🖥️ Streamlit Dashboard\n8 pages"]
    CR --> DASH
    IC --> DASH
    ESG --> DASH
    GAN --> DASH
    DASH --> LAB["🎮 MatRisk Lab\n6-level campaign\n1000-point scoring"]
```

---

## Features

| Module | Brief Reference | Implementation | Dataset |
|---|---|---|---|
| Magpie-lite featuriser | A1, A5.1 | Compositional descriptors (mean/std/min/max/range × 6 properties) | DS1 |
| Physics constraints (PINN) | A3.2 | Elastic consistency, Poisson bounds, thermodynamic stability | DS1 |
| Material property predictor | A3.1, A7 | 5-fold stratified CV XGBoost ensemble | DS1 |
| Commodity signal engine | A2.1, A6.3 | LightGBM walk-forward, ablation A/B/D study | DS2 + DS4 |
| Infrastructure credit risk | A2.2, A3.4 | Cox-PH survival → PD/LGD/EL, risk grade | DS3 + DS6 |
| Insurance catastrophe model | A2.3, A6.5 | Compound-Poisson MC → TVaR at 99.5th percentile | DS6 |
| ESG analytics | A2.4 | Carbon intensity, substitution impact, green-bond eligibility | DS4 |
| GAN-lite inverse designer | A3.3 | Evolutionary generator/critic with financial cost constraint | DS5 |
| MatRisk Lab | Part B | 6-level campaign, scenario injection, 1000-pt scoring | DS2 + DS3 |

---

## Repository Structure

```
matrisk-ai/
├── matrisk_ai.py                   # Canonical single-file implementation
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── Makefile                        # Build automation
├── docker-compose.yml              # Docker orchestration
├── pytest.ini                      # Test configuration
├── .gitignore                      # Git ignore rules
├── .dockerignore                   # Docker ignore rules
│
├── .github/workflows/ci.yml        # GitHub Actions CI
│
├── matrisk_extracted/              # ← NOT committed (gitignored, mount via Docker)
│   ├── DS1_material_properties_5500.csv
│   ├── DS2_commodity_prices_10yr.csv
│   ├── DS3_infrastructure_bridges_5000.csv
│   ├── DS4_crossdomain_features_daily.csv
│   ├── DS5_element_prices_monthly.csv
│   └── DS6_historical_failures_2000.csv
│
├── matrisk_outputs/                # ← Generated by pipeline (gitignored)
│   ├── material_feature_importance.csv
│   ├── commodity_ablation_study.csv
│   ├── credit_risk_portfolio.csv
│   ├── esg_carbon_intensity_summary.csv
│   ├── gan_inverse_design_candidates.csv
│   └── matrisk_lab_campaign_results.csv
│
├── src/                            # Modular re-exports from matrisk_ai.py
│   ├── data/         → MatRiskDataLoader, data paths
│   ├── features/     → parse_formula, magpie_lite_features
│   ├── models/
│   │   ├── cgnn/     → MaterialPropertyModel
│   │   ├── pinn/     → PhysicsConstraints
│   │   ├── gan/      → CostConstrainedInverseDesigner
│   │   ├── survival/ → InfrastructureCreditRiskModel
│   │   └── ensemble/ → MaterialPropertyModel (stacking role)
│   ├── financial/    → CommoditySignalEngine, InsuranceCatastropheModel, ESGModule
│   ├── simulator/    → MatRiskLabGame, ScoringEngine, SCENARIO_LIBRARY
│   └── dashboard/    → (placeholder; dashboard lives in dashboard/)
│
├── dashboard/
│   └── app.py                      # 8-page Streamlit dashboard
│
├── tests/
│   ├── conftest.py                 # Shared synthetic fixtures (no real datasets needed)
│   ├── test_smoke.py               # Import + config sanity
│   ├── test_features.py            # Magpie featuriser
│   ├── test_physics.py             # PhysicsConstraints engine
│   ├── test_material_model.py      # MaterialPropertyModel
│   ├── test_financial.py           # CommoditySignalEngine, InsuranceCatastropheModel, ESGModule
│   ├── test_credit.py              # InfrastructureCreditRiskModel
│   ├── test_gan.py                 # CostConstrainedInverseDesigner
│   ├── test_simulator.py           # ScoringEngine, MatRiskLabGame
│   └── test_data_loaders.py        # MatRiskDataLoader, paths, schema
│
├── configs/
│   └── default.yaml                # Model hyperparameters and paths
│
├── docker/
│   ├── Dockerfile.api              # Pipeline container
│   └── Dockerfile.dashboard        # Dashboard container
│
└── docs/
    └── technical_report.md         # 20-page technical report
```

---

## Datasets

> **Important**: The six datasets are **not committed to Git** (they are gitignored). Place them in `matrisk_extracted/` before running the pipeline.

| # | File | Rows | Description |
|---|---|---|---|
| DS1 | `DS1_material_properties_5500.csv` | 5,500 | Material compositions, crystal structure, elastic moduli, band gaps, formation energies |
| DS2 | `DS2_commodity_prices_10yr.csv` | ~25k | Daily OHLCV + 13 technical indicators for 5+ commodities, 10-year history |
| DS3 | `DS3_infrastructure_bridges_5000.csv` | 5,000 | Bridge assets: material, age, corrosion, condition rating, loan outstanding |
| DS4 | `DS4_crossdomain_features_daily.csv` | ~18k | Daily cross-domain signals: MQI, supply disruption, substitution elasticity, carbon intensity |
| DS5 | `DS5_element_prices_monthly.csv` | ~240 | Monthly element prices (USD/kg) for 10 common elements |
| DS6 | `DS6_historical_failures_2000.csv` | 2,000 | Historical structural failure events: repair cost, loss ratio, failure mode |

---

## Installation

```bash
# Clone repository
git clone https://github.com/your-org/matrisk-ai.git
cd matrisk-ai

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Linux/macOS
venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
# or:
make install
```

---

## Quick Start

### 1. Place datasets

```
matrisk_extracted/
  DS1_material_properties_5500.csv
  DS2_commodity_prices_10yr.csv
  DS3_infrastructure_bridges_5000.csv
  DS4_crossdomain_features_daily.csv
  DS5_element_prices_monthly.csv
  DS6_historical_failures_2000.csv
```

### 2. Verify datasets

```bash
make data
```

### 3. Run the full pipeline

```bash
python matrisk_ai.py --all
# or:
make train
```

### 4. Run individual modules

```bash
python matrisk_ai.py --materials    # material property model + physics audit
python matrisk_ai.py --commodity    # commodity signal engine + ablation study
python matrisk_ai.py --credit       # infrastructure credit risk (PD/LGD/EL)
python matrisk_ai.py --insurance    # catastrophe frequency × severity → TVaR
python matrisk_ai.py --esg          # carbon intensity / substitution / green bonds
python matrisk_ai.py --gan          # cost-constrained inverse material designer
python matrisk_ai.py --game         # MatRisk Lab campaign simulation (Levels 1-6)
```

---

## Dashboard

Launch the 8-page Streamlit dashboard:

```bash
streamlit run dashboard/app.py
# or:
make dashboard
```

Open [http://localhost:8501](http://localhost:8501).

**Pages:**

| # | Page | Description |
|---|---|---|
| 1 | 🏠 Executive Overview | Architecture diagram, output artefacts, module summary |
| 2 | 🔬 Material Intelligence | 5-fold CV performance, composition predictor, feature importance |
| 3 | 📈 Commodity Risk / Signals | Price history, MQI trend, walk-forward ablation study |
| 4 | 🏗️ Infrastructure Credit Risk | Portfolio PD/LGD/EL table, per-asset survival curve |
| 5 | 🌪️ Insurance Catastrophe Risk | Frequency-severity simulation, VaR/TVaR ladder, loss histogram |
| 6 | 🌱 ESG Analytics | Carbon intensity, substitution impact, green-bond eligibility |
| 7 | 🧬 Inverse Material Design | Evolutionary search, candidate compositions, property vs. cost chart |
| 8 | 🎮 MatRisk Lab | Scenario library, campaign level runner, 1000-point score breakdown |

> The dashboard **gracefully explains when datasets are missing** rather than crashing.

---

## Docker

```bash
# Build both images
docker compose build
# or: make docker-build

# Run full pipeline (writes CSVs to ./matrisk_outputs/)
docker compose run --rm pipeline
# or: make docker-pipeline

# Start dashboard (http://localhost:8501)
docker compose up dashboard
# or: make docker-dashboard

# Run everything
docker compose up
# or: make docker

# Stop all services
docker compose down
```

> **Dataset mounting**: Datasets are mounted read-only via `./matrisk_extracted:/app/matrisk_extracted:ro`. They are never copied into the Docker image.

---

## Testing

```bash
# Full test suite with coverage
pytest tests/ -v --cov=matrisk_ai --cov-report=term-missing
# or:
make test

# Fast smoke tests only (no model training)
make test-fast

# Syntax check
make check-syntax
```

**Test design**: All tests use small synthetic DataFrames from `tests/conftest.py` — no real datasets required. Safe for CI on a clean checkout.

**Coverage targets**: ≥80% (target) / ≥60% (hard minimum)

---

## CI/CD

GitHub Actions runs on every push and pull request to `main`:

1. ✅ Syntax + import check (`py_compile`, `import matrisk_ai`)
2. ✅ Flake8 critical errors (`E9, F63, F7, F82`)
3. ✅ Flake8 style (informational, non-blocking)
4. ✅ Black formatting check (informational, non-blocking)
5. ✅ pytest with coverage

Workflow: [`.github/workflows/ci.yml`](.github/workflows/ci.yml)

---

## Make Commands

| Command | Description |
|---|---|
| `make install` | Install Python dependencies |
| `make lint` | Run flake8 + black check |
| `make test` | Run pytest with coverage |
| `make test-fast` | Run smoke tests only |
| `make data` | Verify DS1–DS6 are present |
| `make train` | Run full pipeline |
| `make dashboard` | Launch Streamlit dashboard |
| `make docker` | Build + run Docker compose |
| `make docker-build` | Build Docker images |
| `make docker-pipeline` | Run pipeline container |
| `make mlflow-ui` | Launch MLflow UI on port 5000 |
| `make check-syntax` | Python syntax check |
| `make clean` | Remove caches and test artefacts |
| `make all` | install + lint + test + train |
| `make help` | Show all targets |

---

## Model Methodology

### Material Property Prediction (Section A3.1)
- **Features**: Magpie-lite compositional descriptors — for each of 6 elemental properties (atomic mass, electronegativity, atomic radius, melting point, group, period), compute the atomic-fraction-weighted mean, std, min, max, range. Plus structural features (spacegroup, nsites, volume, density) and crystal-system dummies.
- **Model**: XGBoost ensemble with 5-fold stratified-by-crystal-system cross-validation
- **Stand-in for**: Full Crystal Graph Neural Network (CGNN, Section A3.1) — honest caveat documented throughout

### Physics Constraints (Section A3.2)
- **Laws enforced**: Elastic consistency `2G(1+ν) = 3K(1-2ν)`, Poisson bounds `-1 < ν < 0.5`, thermodynamic stability `K > 0, G > 0`
- **Usage**: (1) Soft penalty during training, (2) Hard pass/fail audit on predictions, (3) PINN-style correction layer that projects outputs onto physically consistent triples

### Commodity Signal Engine (Section A2.1, A6.3)
- **Model**: LightGBM regressor predicting 21-day forward return
- **Training**: Walk-forward with 252-day train, 63-day validation, 21-day test windows
- **Position sizing**: Conservative 30% notional (partial-Kelly style)
- **Ablation**: A (traditional only) vs B (+ MQI signals) vs D (+ cross-domain interaction)

### Infrastructure Credit Risk (Section A2.2, A3.4)
- **Model**: lifelines `CoxPHFitter` (stand-in for DeepSurv, Section A3.4)
- **Features**: Age, corrosion rate, ADT, thickness loss ratio, fatigue cycles, environment dummies, material dummies
- **Event**: `structurally_deficient` flag (NBI standard)
- **Outputs**: PD(5y), PD(10y), LGD (calibrated from DS6 loss ratios), EAD (straight-line amortisation), EL = PD × LGD × EAD

### Insurance Catastrophe Model (Section A2.3, A6.5)
- **Frequency**: Poisson(λ) where λ = events/year from DS6
- **Severity**: Log-normal fitted to DS6 `repair_cost_USD`
- **Aggregate**: Compound-Poisson Monte Carlo (100k year simulations)
- **Reserve metric**: TVaR at 99.5th percentile

### GAN-lite Inverse Designer (Section A3.3)
- **Stand-in for**: WGAN-GP (Section A3.3) — honest caveat
- **Generator**: Stochastic composition sampler over element pool
- **Critic**: Frozen MaterialPropertyModel (CGNN surrogate) scores predictions
- **Financial constraint**: DS5 element prices cap candidate $/kg budget
- **Selection**: Elitism + mutation over configurable generations

---

## Results

> Results are computed from real DS1–DS6 datasets. Run `python matrisk_ai.py --all` to regenerate.

Output CSVs are written to `matrisk_outputs/`:
- `material_feature_importance.csv` — top 20 Magpie feature importances
- `commodity_ablation_study.csv` — Sharpe/hit-rate comparison across signal variants
- `credit_risk_portfolio.csv` — per-bridge PD/LGD/EL/risk-grade
- `esg_carbon_intensity_summary.csv` — carbon reduction % per commodity
- `gan_inverse_design_candidates.csv` — top 5 candidate alloy compositions
- `matrisk_lab_campaign_results.csv` — 6-level campaign scores

---

## Limitations

- **CGNN**: XGBoost ensemble over compositional features is a practical stand-in; a true graph neural network would encode bond topology and crystal symmetry more faithfully.
- **PINN**: The physics constraint is a hard projection (clipping + re-computation) rather than a true physics-informed loss during neural network training.
- **GAN**: The evolutionary generator/critic loop approximates WGAN-GP without requiring a deep-learning framework. Diversity of generated candidates is limited vs. true GAN latent space.
- **Credit model**: lifelines CoxPH is a shallow stand-in for DeepSurv; non-linear risk stratification may be under-captured.
- **Dataset size**: DS1 is a 5,500-row sample. Property-prediction MAE may not clear the literature benchmarks on this sample; full Materials Project data (~180k compounds) would substantially improve accuracy.
- **Synthetic cross-domain signals**: DS4 is a synthetic feature dataset; real commodity-to-material linkages would require empirical validation.

---

## Future Work

- Replace XGBoost ensemble with a true CGNN (e.g., MEGNet, SchNet) once PyTorch/TF dependency is acceptable
- Replace CoxPH with DeepSurv (PyTorch) for non-linear credit risk stratification
- Replace evolutionary GAN with full WGAN-GP conditional generative model
- Add REST API layer (FastAPI) for programmatic access to model endpoints
- Add data validation pipeline (Great Expectations) for DS1–DS6 freshness checks
- Extend MLflow tracking with model registry and staging/production promotion
- Add explainability layer (SHAP values) for credit risk and material property decisions

---

## GitHub Push Commands

```bash
# Initialize git (if not done)
git init
git remote add origin https://github.com/your-org/matrisk-ai.git

# Stage all files (datasets excluded by .gitignore)
git add .
git status          # verify matrisk_extracted/ is excluded

# Commit
git commit -m "feat: complete MatRisk AI repository — all 8 blocks implemented"

# Push
git push -u origin main
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
