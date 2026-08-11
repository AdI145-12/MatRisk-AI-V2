# MatRisk AI — Single-File Reference Implementation

`matrisk_ai.py` is a runnable, end-to-end implementation of the MatRisk AI
brief: a dual-domain system that embeds material-science intelligence into
financial risk models (commodity trading, infrastructure credit, insurance
catastrophe pricing, ESG) plus **MatRisk Lab**, a gamified portfolio
simulator.

## Setup

```
pip install -r requirements.txt
```

Place the six MatRisk sample datasets in `matrisk_extracted/` next to the
script (exact filenames expected):

```
matrisk_extracted/
  DS1_material_properties_5500.csv
  DS2_commodity_prices_10yr.csv
  DS3_infrastructure_bridges_5000.csv
  DS4_crossdomain_features_daily.csv
  DS5_element_prices_monthly.csv
  DS6_historical_failures_2000.csv
```

## Run

```
python matrisk_ai.py --all          # run every module
python matrisk_ai.py --materials    # material property model + physics audit only
python matrisk_ai.py --commodity    # commodity signal engine + ablation study
python matrisk_ai.py --credit       # infrastructure survival model -> PD/LGD/EL
python matrisk_ai.py --insurance    # catastrophe frequency x severity -> TVaR
python matrisk_ai.py --esg          # carbon intensity / substitution / green bonds
python matrisk_ai.py --gan          # cost-constrained inverse material designer
python matrisk_ai.py --game         # MatRisk Lab campaign simulation (Levels 1-6)
```

Outputs (CSVs, feature-importance tables, campaign results) are written to
`matrisk_outputs/`.

## What's inside (maps to the project brief's Parts A-F)

| Section | Module | Brief reference |
|---|---|---|
| 1 | `MatRiskDataLoader` | Section A4 data sources |
| 2 | Magpie-lite featuriser, `PhysicsConstraints`, `MaterialPropertyModel` | A1-A3 material science + PINN |
| 3.1 | `CommoditySignalEngine` (walk-forward + ablation) | A2.1, A6.3 |
| 3.2 | `InfrastructureCreditRiskModel` (Cox survival -> PD/LGD/EL) | A2.2, A3.4 |
| 3.3 | `InsuranceCatastropheModel` (frequency x severity -> TVaR) | A2.3, A6.5 |
| 3.4 | `ESGModule` | A2.4 |
| 4 | `CostConstrainedInverseDesigner` (GAN-lite) | A3.3 |
| 5 | `MatRiskLabGame`, `ScenarioEvent`, `ScoringEngine` | Part B |

Notes / honest caveats:
- The CGNN/PINN/GAN(WGAN-GP) architectures in the original 88-page brief are
  deep-learning specific; this reference implementation swaps in
  dependency-light equivalents (gradient-boosted ensembles for the
  GNN/PINN role, an evolutionary generator/critic loop for the GAN) that
  preserve the same inputs, outputs, and validation logic, so it runs
  anywhere with just numpy/pandas/sklearn/xgboost/lightgbm/lifelines.
- Property-prediction MAE is reported against the brief's literature
  benchmarks; on this synthetic sample dataset the model does not clear
  those thresholds — swap in the full Materials Project download (DS-1 was
  a 5.5k-row sample) to move those numbers.
