from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import Config


def regression_metrics(y_true, y_pred, prefix: str = "") -> dict:
    return {
        f"{prefix}MAE": mean_absolute_error(y_true, y_pred),
        f"{prefix}RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        f"{prefix}R2": r2_score(y_true, y_pred),
        f"{prefix}Bias": float(np.mean(np.asarray(y_pred) - np.asarray(y_true))),
    }


def assign_speed_regime(v) -> np.ndarray:
    return np.select([np.asarray(v) < 3, (np.asarray(v) >= 3) & (np.asarray(v) < 12), np.asarray(v) >= 12], [0, 1, 2]).astype(int)


def regime_mae(y_true, y_pred, v) -> dict:
    reg = assign_speed_regime(v)
    out = {}
    for k, name in enumerate(["Low", "Ramp", "High"]):
        mask = reg == k
        out[f"{name}_MAE"] = mean_absolute_error(np.asarray(y_true)[mask], np.asarray(y_pred)[mask]) if mask.sum() > 0 else np.nan
    return out


def turbine_tail_mae(df_slice: pd.DataFrame, y_true, y_pred, cfg: Config) -> dict:
    if cfg.turbine_col not in df_slice.columns:
        return {"Turbine_P50": np.nan, "Turbine_P90": np.nan, "Turbine_Max": np.nan}
    tmp = pd.DataFrame({"g": df_slice[cfg.turbine_col].values, "y": np.asarray(y_true), "p": np.asarray(y_pred)})
    per_turb = tmp.groupby("g").apply(lambda g: mean_absolute_error(g["y"], g["p"]))
    return {
        "Turbine_P50": float(per_turb.quantile(0.50)),
        "Turbine_P90": float(per_turb.quantile(0.90)),
        "Turbine_Max": float(per_turb.max()),
    }


def true_proxy(fold_df: pd.DataFrame, cfg: Config) -> float:
    cluster_mae = fold_df.set_index("HeldOutCluster")["MAE"].to_dict()
    num, den = 0.0, 0
    for cluster, weight in cfg.true_proxy_weights.items():
        if str(cluster) in {str(k) for k in cluster_mae}:
            key = next(k for k in cluster_mae if str(k) == str(cluster))
            num += weight * cluster_mae[key]
            den += weight
    return num / den if den > 0 else np.nan
