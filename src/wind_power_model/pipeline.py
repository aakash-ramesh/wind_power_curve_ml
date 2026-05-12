from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .config import Config
from .data import build_features
from .features import get_feature_variant
from .models import (
    full_fit_lgbm_residual,
    full_fit_logit_regime,
    full_fit_residual,
    run_lgbm_cv,
    run_logit_regime_cv,
    run_residual_cv,
)
from .registry import ExperimentRegistry


def make_sample_weights(train_ft: pd.DataFrame, cfg: Config) -> np.ndarray:
    return (
        train_ft["cluster_all_vars_k6"].astype(str)
        .map(cfg.terrain_sample_weights)
        .fillna(cfg.default_sample_weight)
        .values
    )


def run_experiment_grid(train_ft: pd.DataFrame, cfg: Config) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    experiments = [
        {"runner": "logit_regime", "feature_variant": "full", "params": cfg.catboost_base_params, "label": "LogitRegime_Full"},
        {"runner": "lgbm_residual", "feature_variant": "full", "params": {}, "label": "LGBM_Residual"},
    ]
    runners = {
        "residual": run_residual_cv,
        "logit_regime": run_logit_regime_cv,
        "lgbm_residual": run_lgbm_cv,
    }
    results, artifacts = [], {}
    for exp in experiments:
        print("\n" + "=" * 60)
        print(f"Running: {exp['label']}")
        print("=" * 60)
        out = runners[exp["runner"]](
            train_ft,
            cfg,
            feature_variant=exp["feature_variant"],
            params=exp["params"],
            label=exp["label"],
            sample_weights=None,
        )
        summary = out["summary"]
        print(
            f"  >> DONE  OOF_MAE={summary['MAE']:.4f}  "
            f"Fold_mean={summary['Fold_MAE_Mean']:.4f}  "
            f"TrueProxy={summary['TrueProxy']:.4f}  "
            f"Ramp={summary['Ramp_MAE']:.4f}"
        )
        results.append(summary)
        artifacts[exp["label"]] = out
    leaderboard = pd.DataFrame(results).sort_values(["TrueProxy", "Fold_MAE_Mean"]).reset_index(drop=True)
    return leaderboard, artifacts


def get_id_values(test_ft: pd.DataFrame) -> np.ndarray:
    id_col = next((c for c in ["Id", "id", "ID", "row_id"] if c in test_ft.columns), None)
    return test_ft[id_col].values if id_col else np.arange(len(test_ft))


def save_submission(test_ft: pd.DataFrame, preds, name: str, cfg: Config) -> Path:
    cfg.submissions_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.submissions_dir / name
    pd.DataFrame({"ID": get_id_values(test_ft), "power": np.clip(preds, 0, 100)}).to_csv(path, index=False)
    print(f"Saved: {path}")
    return path


def fit_best_model_and_submit(train_ft: pd.DataFrame, test_ft: pd.DataFrame, leaderboard: pd.DataFrame, cfg: Config, artifacts: Dict[str, dict], log_to_registry: bool = True) -> Path:
    best_label = leaderboard.iloc[0]["Label"]
    print(f"Selected model: {best_label}")
    sample_weights = make_sample_weights(train_ft, cfg)
    features, cat_features = get_feature_variant("full", train_ft)
    params = {**cfg.catboost_base_params, "iterations": 1000, "verbose": 100}
    if best_label == "LGBM_Residual":
        preds = full_fit_lgbm_residual(train_ft, test_ft, cfg, features, cat_features, {"n_estimators": 1000}, sample_weights)
    elif best_label == "LogitRegime_Full":
        preds = full_fit_logit_regime(train_ft, test_ft, cfg, features, cat_features, params, sample_weights)
    else:
        preds = full_fit_residual(train_ft, test_ft, cfg, features, cat_features, params, sample_weights)
    submission_path = save_submission(test_ft, preds, f"submission__v7__{best_label}.csv", cfg)

    if log_to_registry:
        registry = ExperimentRegistry(cfg)
        best_summary = leaderboard[leaderboard["Label"] == best_label].iloc[0].to_dict()
        registry.log_experiment(
            name=best_label,
            model_family=best_label,
            feature_variant="full",
            validation_scheme=f"GroupKFold_by_diurnal_cluster_n{cfg.n_splits}",
            features=features,
            cat_features=cat_features,
            params=params,
            metrics={
                "fold_mae_mean": best_summary.get("Fold_MAE_Mean"),
                "fold_mae_worst": best_summary.get("Fold_MAE_Worst"),
                "fold_mae_std": best_summary.get("Fold_MAE_Std"),
                "true_proxy": best_summary.get("TrueProxy"),
                "ramp_mae": best_summary.get("Ramp_MAE"),
                "mae": best_summary.get("MAE"),
                "r2": best_summary.get("R2"),
            },
            submission_file=str(submission_path),
            oof_predictions=artifacts[best_label].get("oof"),
            test_predictions=preds,
            notes="v7 modular pipeline: diurnal CV + wake features + terrain sample weighting.",
        )
    return submission_path


def fit_blended_submissions(train_ft: pd.DataFrame, test_ft: pd.DataFrame, cfg: Config) -> Dict[str, Path]:
    sample_weights = make_sample_weights(train_ft, cfg)
    features, cat_features = get_feature_variant("full", train_ft)
    cb_params = {**cfg.catboost_base_params, "iterations": 1000, "verbose": 100}
    print("\nFitting LogitRegime CatBoost")
    pred_logit = full_fit_logit_regime(train_ft, test_ft, cfg, features, cat_features, cb_params, sample_weights)
    print("\nFitting LightGBM residual")
    pred_lgbm = full_fit_lgbm_residual(train_ft, test_ft, cfg, features, cat_features, {"n_estimators": 1000}, sample_weights)
    preds = {
        "submission__v7__LogitRegime_1000iter.csv": pred_logit,
        "submission__v7__LGBM_1000iter.csv": pred_lgbm,
        "submission__v7__ensemble_50_50.csv": 0.5 * pred_logit + 0.5 * pred_lgbm,
        "submission__v7__ensemble_60_40.csv": 0.6 * pred_logit + 0.4 * pred_lgbm,
        "submission__v7__ensemble_70_30.csv": 0.7 * pred_logit + 0.3 * pred_lgbm,
    }
    return {name: save_submission(test_ft, pred, name, cfg) for name, pred in preds.items()}


def run_full_pipeline(cfg: Config, make_blends: bool = False) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    train_ft, test_ft, _, diagnostics = build_features(cfg)
    print("Test turbine diurnal cluster assignments:")
    print(pd.Series(diagnostics["test_diurnal_assignments"]).sort_index().to_string())
    print("\nTraining turbines per diurnal cluster:")
    print(pd.Series(diagnostics["train_turbs_per_diurnal"]).sort_index().to_string())
    leaderboard, artifacts = run_experiment_grid(train_ft, cfg)
    print("\nLeaderboard:")
    print(leaderboard[["Label", "MAE", "Fold_MAE_Mean", "Fold_MAE_Worst", "Ramp_MAE", "TrueProxy"]].to_string(index=False))
    fit_best_model_and_submit(train_ft, test_ft, leaderboard, cfg, artifacts)
    if make_blends:
        fit_blended_submissions(train_ft, test_ft, cfg)
    return leaderboard, artifacts
