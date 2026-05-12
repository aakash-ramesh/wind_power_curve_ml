# Wind Power Forecasting Model

This repository contains a modularized version of the original `wind_power_model_v7.ipynb` notebook. The project forecasts wind turbine power using physics-inspired feature engineering, wind-profile clustering, regime-aware residual learning, CatBoost, LightGBM, and CatBoost-dominant blended submissions.

The central modeling challenge is that the test turbines are not evenly represented by the training data. Therefore, the task is not only interpolation across similar turbines, but also extrapolation to underrepresented wind regimes.

## Project highlights

- **Regime-transfer validation**: turbines are clustered by normalized 24-hour wind-speed profiles, and validation is performed by holding out entire wind-profile clusters.
- **Test-aware scoring**: a custom `TrueProxy` metric weights validation folds according to the number of test turbines represented in each cluster.
- **Physics-inspired features**: wind speed transforms, air-density proxy, turbulence interactions, terrain × wind-direction interactions, wake/neighbour geometry, and turbine-level wind-profile context.
- **Residual learning architecture**: a smooth spline baseline captures the global wind-power curve, while tree-based models learn structured residual effects.
- **Regime-aware modeling**: a multinomial logistic gate softly assigns observations to low-wind, ramp, and high-wind regimes; separate CatBoost residual models specialize by regime.
- **Model diversity**: CatBoost and LightGBM residual models are evaluated separately and optionally blended.
- **Experiment tracking**: local JSONL/CSV experiment registry with saved prediction artifacts and config snapshots.

## Problem context

A standard approach to wind power curve estimation would treat the problem as supervised regression:

```text
power = f(wind speed, turbine features, terrain, weather, time)
```

However, this dataset has an important generalization issue: the test turbines are concentrated in wind regimes that are underrepresented in the training set.

This means ordinary random cross-validation would overstate performance because it would mostly test interpolation within familiar turbine regimes. The project instead evaluates whether the model can transfer to entire underrepresented wind-profile clusters.

## Repository structure

```text
.
├── data/
│   └── raw/
├── model_registry/                # Generated experiment logs; ignored by git
├── notebooks/
│   └── wind_power_model_v7.ipynb
├── scripts/
│   ├── run_pipeline.py             # End-to-end training, CV, and submission generation
│   └── update_kaggle_score.py      # Update registry after a Kaggle submission
├── src/
│   └── wind_power_model/
│       ├── config.py               # Paths, constants, hyperparameters
│       ├── data.py                 # Data loading and feature-build orchestration
│       ├── features.py             # Feature engineering and feature lists
│       ├── metrics.py              # CV metrics and proxy score
│       ├── models.py               # CV runners and full-fit model functions
│       ├── pipeline.py             # End-to-end experiment pipeline
│       └── registry.py             # Local experiment registry
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

## Data layout
The data is properitery. However, the following can be followed in general:

Place the CSV files in `data/raw/` using the following names:

```text
data/raw/1_Training_Data.csv
data/raw/2_TerrainData.csv
data/raw/3_Testing_Data.csv
```

You can also pass custom paths through CLI arguments.

## Run the full pipeline

```bash
python scripts/run_pipeline.py
```

With custom data paths:

```bash
python scripts/run_pipeline.py \
  --train path/to/1_Training_Data.csv \
  --test path/to/3_Testing_Data.csv \
  --terrain path/to/2_TerrainData.csv
```

To also generate blended submissions:

```bash
python scripts/run_pipeline.py --make-blends
```

Generated submissions are saved under:

```text
submissions/
```

## Experiment registry

Each full pipeline run logs the best model to `model_registry/`.

Generated files include:

```text
model_registry/
├── experiment_registry.jsonl       # Detailed experiment records
├── experiment_registry.csv         # Compact leaderboard-style registry
└── artifacts/
    └── <experiment_id>/            # Config snapshot and prediction arrays
```

After submitting to Kaggle, update the public score:

```bash
python scripts/update_kaggle_score.py <experiment_id> 2.5434 --notes "v7 public score"
```

## Methodology

### 1. Wind-profile clustering

Each turbine is represented by a 24-dimensional vector of mean wind speed by hour of day:

```text
profile = [mean_ws_hour_0, mean_ws_hour_1, ..., mean_ws_hour_23]
```

The hourly profile is normalized by the turbine’s own mean wind speed to isolate shape rather than absolute wind-speed level. K-Means clustering is then applied to these normalized profiles.

The project uses:

```text
K = 3
```

because this produced interpretable wind regimes and had the strongest silhouette score among the tested choices.

### 2. GroupKFold validation

The validation strategy uses `GroupKFold(n_splits=3)`, where the group variable is the turbine’s diurnal wind-profile cluster.

This means each fold holds out one entire wind-pattern regime.

This is stricter than random validation because the model is evaluated on turbines whose daily wind-speed pattern was absent from the training folds.

### 3. TrueProxy metric

Only clusters 1 and 2 contain test turbines. Therefore, the project uses a test-aware validation metric:

```text
TrueProxy = (7 * MAE_cluster_1 + 6 * MAE_cluster_2) / 13
```

where:

```text
Cluster 1: T38–T44, 7 test turbines
Cluster 2: T61–T66, 6 test turbines
```

Cluster 0 is still useful diagnostically, but it is not included in the test-regime-weighted proxy because it contains no test turbines.

The purpose of `TrueProxy` is to emphasize the regimes that actually determine test-set performance.

## Feature engineering

The feature set combines statistical, physical, terrain, weather, turbine-context, and wake-geometry features.

### Wind speed features

Examples include:

```text
v
v^2
v^3
sqrt(v)
log(1 + v)
piecewise knots at 3 m/s and 12 m/s
low/ramp/high wind regime flags
```

These features help represent the nonlinear wind-power curve, especially the low-power, ramp-up, and rated-power regions.

### Wind direction features

Wind direction is represented using circular and categorical encodings:

```text
sin(theta)
cos(theta)
12-sector wind-direction bins
8-sector wind-direction bins
```

This avoids treating direction as a simple linear variable.

### Terrain interactions

Terrain features are interacted with wind speed and wind direction variables.

Examples include:

```text
slope × wind speed
RIX × wind speed
ridge × wind speed
latitude × wind direction
longitude × wind direction
log(RIX)
log(RIX) × wind speed
```

The log-compressed RIX features are especially useful because cluster 2 test turbines have substantially higher RIX values than most training turbines, making terrain extrapolation a key difficulty.

### Weather and turbulence features

Examples include:

```text
air density proxy = 1 / (temperature + 273.15)
wind speed^3 × air density proxy
turbulence intensity^2
turbulence × ramp-region flag
```

These features encode physical effects that influence power generation beyond wind speed alone.

### Wind-profile context features

Turbine-level historical wind profile features are computed jointly over train and test so that test turbines receive meaningful profile statistics.

Examples include:

```text
turbine mean wind speed
turbine wind speed standard deviation
turbine hourly mean wind speed
wind-speed deviation from turbine-hour expectation
wind-speed ratio versus turbine-hour expectation
turbine hour-month mean wind speed
seasonal deviation and ratio features
```

These features help the model understand whether an observation is unusually high or low relative to that turbine’s typical pattern at that hour and season.

### Wake and neighbour features

Wake features are constructed using turbine geometry and wind direction.

The intuition is that an upwind turbine extracts energy from the wind, creating a wake that can reduce wind speed and increase turbulence for downstream turbines.

Construction steps:

1. Convert turbine latitude and longitude to approximate metre coordinates.
2. Compute pairwise turbine distances and bearings.
3. For each observation, identify upwind turbines within:
   - a ±30° wake cone,
   - a maximum distance of 3,000 metres.
4. Compute wake/neighbour features:

```text
n_upwind_turbines
min_upwind_dist_m
wake_deficit = sum(1 / distance_to_upwind_turbine)
wake_deficit_x_v = wake_deficit × wind_speed
```

These features are farm-invariant and physics-motivated.

## Models

### Baseline: spline + CatBoost residual

The baseline decomposes the prediction problem into two stages:

```text
y_hat = f_spline(wind_speed) + g_CatBoost(features)
```

where:

```text
f_spline(wind_speed)
```

captures the global smooth power curve, and:

```text
g_CatBoost(features)
```

learns residual structure from terrain, wind direction, weather, time, turbine profile, and wake features.

This reduces the burden on CatBoost: the tree model is not asked to relearn the basic turbine power curve from scratch; it only learns structured deviations from that curve.

Predictions are clipped to the feasible range:

```text
[0, 100]
```

### Regime-aware CatBoost residual model

The regime-aware model improves on the single residual model by separating the residual problem into wind-speed operating regimes:

| Regime | Wind speed range | Interpretation |
|---|---:|---|
| Low wind | `v < 3` | Power near zero; residuals mostly noise |
| Ramp region | `3 <= v < 12` | Power rises steeply; small wind-speed errors matter more |
| High wind | `v >= 12` | Power approaches rated cap; lower sensitivity to wind speed |

A multinomial logistic regression gate produces soft probabilities for each regime:

```text
p_0(x), p_1(x), p_2(x)
```

Then one CatBoost residual model is trained per regime:

```text
g_0(x), g_1(x), g_2(x)
```

The final residual correction is a probability-weighted blend:

```text
g(x) = p_0(x)g_0(x) + p_1(x)g_1(x) + p_2(x)g_2(x)
```

Final prediction:

```text
y_hat = clip(y_hat_spline + g(x), 0, 100)
```

This soft gating avoids hard boundary artifacts near the 3 m/s and 12 m/s thresholds.

### LightGBM residual model

LightGBM is also tested as an alternative residual learner. It provides model diversity because LightGBM’s leaf-wise growth differs from CatBoost’s symmetric-tree structure.

In validation, LightGBM was competitive on the majority training-like cluster but weaker on the harder test-relevant cluster 2. Therefore, it is not used as the primary model, but it is useful as a smaller complementary component in the ensemble.

### Final ensemble

The final selected ensemble is CatBoost-dominant:

```text
y_hat_final = 0.7 * y_hat_LogitRegime_CatBoost + 0.3 * y_hat_LightGBM_residual
```

CatBoost remains the anchor because it performs better on the test-relevant regime folds. LightGBM is included with a smaller weight to reduce out-of-fold error through model diversity.

## Results

### Baseline model

| Model | Fold Mean MAE | Worst Fold MAE | TrueProxy |
|---|---:|---:|---:|
| Spline + CatBoost residual | 2.124 | 2.482 | 2.194 |

### Regime-aware CatBoost model

| Held-out cluster | Fold MAE | Ramp MAE | Test relevance |
|---|---:|---:|---|
| Cluster 0 | 1.940 | 2.095 | None |
| Cluster 1 | 2.058 | 2.161 | T38–T44 |
| Cluster 2 | 2.364 | 2.511 | T61–T66 |

Overall:

| Model | OOF MAE | Fold Mean MAE | TrueProxy | Ramp MAE |
|---|---:|---:|---:|---:|
| LogitRegime CatBoost | 2.0128 | 2.1207 | 2.1991 | 2.1580 |

Cluster 2 is the hardest test-relevant fold because it has fewer comparable training turbines and requires more terrain extrapolation, especially on higher RIX values.

### Single-model progression

| Modeling step | Change tested | TrueProxy |
|---|---|---:|
| Physics-guided residual baseline | Baseline | 2.194 |
| Depth-tuned residual baseline | More flexible CatBoost | 2.180 |
| Regime-aware residual model | Per-regime residuals | 2.183 |
| Regime-aware + depth/L2 tuning | Controlled complexity | 2.152 |
| Feature-rich v7 model | Added wake/features | 2.199 |

The best single-model TrueProxy was:

```text
2.152
```

This came from combining regime-aware residual learning with controlled CatBoost complexity.

The feature-rich v7 model increased TrueProxy to `2.199`, showing that additional features are not automatically improvements under regime-transfer validation.

### Final ensemble results

| Model | OOF MAE |
|---|---:|
| LogitRegime CatBoost | 2.0128 |
| 50/50 CatBoost-LightGBM ensemble | 2.0051 |
| 60/40 CatBoost-LightGBM ensemble | 2.0009 |
| 70/30 CatBoost-LightGBM ensemble | 1.9995 |

The selected final model was the 70/30 CatBoost-LightGBM ensemble because it produced the lowest observed OOF MAE:

```text
OOF MAE = 1.9995
```

## Key takeaways

This project contributes three main ideas:

1. **GroupKFold + TrueProxy validation**  
   A validation design that directly tests regime-transfer performance instead of random interpolation within familiar turbine regimes.

2. **Logit-gated regime-aware residual learning**  
   Soft regime probabilities allow separate CatBoost residual models to specialize in low-wind, ramp, and high-wind regimes without hard threshold artifacts.

3. **Physics-informed transferable features**  
   Wake geometry, air-density proxy, turbine-profile deviations, terrain interactions, and turbulence features encode mechanisms that should transfer across turbine sites.

## Notes

- The original notebook is preserved under `notebooks/` for reference.
- Generated files such as submissions, model artifacts, and registry logs are ignored by git.
- The full training pipeline requires the original competition CSV files.
- The local validation framework is intentionally conservative because the test set contains turbines from underrepresented wind regimes.
