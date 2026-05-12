# Wind Power Forecasting Model

This repository contains a modularized version of the original `wind_power_model_v7.ipynb` notebook. The project forecasts wind turbine power using physics-inspired feature engineering, diurnal clustering, terrain features, wake/neighbour features, CatBoost, LightGBM, and blended submissions.

## Project highlights

- **Physics-inspired features**: wind speed transforms, air-density proxy, turbulence interactions, terrain × wind-direction interactions, and wake/neighbour features.
- **Farm-aware generalization**: diurnal turbine clustering is used as the cross-validation grouping variable to better simulate held-out turbine regimes.
- **Modeling approach**:
  - spline baseline on wind speed,
  - residual CatBoost model,
  - logistic-regime gated CatBoost residual model,
  - LightGBM residual model,
  - optional CatBoost/LightGBM blended submissions.
- **Experiment tracking**: local JSONL/CSV experiment registry with saved prediction artifacts.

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

Put the CSV files in `data/raw/` using these names:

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

Generated submissions are saved under `submissions/`.

## Experiment registry

Each full pipeline run logs the best model to `model_registry/`:

- `experiment_registry.jsonl`: detailed records,
- `experiment_registry.csv`: compact leaderboard-style registry,
- `model_registry/artifacts/<experiment_id>/`: config snapshot and prediction arrays.

After submitting to Kaggle, update the public score:

```bash
python scripts/update_kaggle_score.py <experiment_id> 2.5434 --notes "v7 public score"
```

## Modeling details

The original v7 notebook added three main improvements:

1. **Wake/neighbour features**: upwind turbine geometry × wind direction features such as number of upwind turbines, nearest upwind distance, and wake deficit.
2. **Diurnal clustering**: turbine-level hourly wind profiles are clustered and used for grouped cross-validation.
3. **Model diversity**: CatBoost and LightGBM residual models are evaluated separately and can be blended.

The primary local ranking metric is `TrueProxy`, which weights the validation folds corresponding to the diurnal clusters represented in the test turbines.

## Notes for GitHub upload

- The raw CSVs are intentionally ignored through `.gitignore`.
- Generated submissions and registry artifacts are ignored to avoid accidentally committing large files or competition outputs.
- Keep the notebook in `notebooks/` as a reference, but use `scripts/run_pipeline.py` for reproducible runs.
