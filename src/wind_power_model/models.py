from __future__ import annotations

import gc
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss, mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .config import Config
from .features import get_feature_variant
from .metrics import (
    assign_speed_regime,
    regime_mae,
    regression_metrics,
    true_proxy,
    turbine_tail_mae,
)


def prep_xy(df: pd.DataFrame, features: List[str], cat_features: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    x = df[features].copy()
    cats = [c for c in cat_features if c in features]
    for c in cats:
        x[c] = x[c].astype(str)
    for c in features:
        if c not in cats:
            x[c] = x[c].astype("float32")
    return x, cats


def fit_spline_baseline(x_tr: pd.DataFrame, y_tr, x_va: pd.DataFrame):
    pipe = Pipeline([
        ("spline", SplineTransformer(n_knots=8, degree=3, include_bias=False)),
        ("linreg", LinearRegression()),
    ])
    pipe.fit(x_tr, y_tr)
    return pipe.predict(x_tr), pipe.predict(x_va), pipe


def run_residual_cv(df: pd.DataFrame, cfg: Config, feature_variant: str = "full", params: Optional[dict] = None, label: str = "Residual", sample_weights=None) -> dict:
    params = cfg.catboost_base_params if params is None else params.copy()
    features, cat_features = get_feature_variant(feature_variant, df)
    split_groups = df[cfg.primary_group_col].astype(str)
    gkf = GroupKFold(n_splits=cfg.n_splits)
    fold_rows, oof = [], np.zeros(len(df), dtype=float)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(df, df[cfg.target_col], split_groups), 1):
        tr, va = df.iloc[tr_idx].copy(), df.iloc[va_idx].copy()
        x_tr, cats = prep_xy(tr, features, cat_features)
        x_va, _ = prep_xy(va, features, cat_features)
        y_tr = tr[cfg.target_col].astype("float32").values
        y_va = va[cfg.target_col].astype("float32").values
        base_tr, base_va, _ = fit_spline_baseline(tr[[cfg.baseline_col]].astype("float32"), y_tr, va[[cfg.baseline_col]].astype("float32"))
        sw = sample_weights[tr_idx] if sample_weights is not None else None
        model = CatBoostRegressor(**params)
        model.fit(Pool(x_tr, label=y_tr - base_tr, cat_features=cats, weight=sw))
        pred_va = np.clip(base_va + model.predict(Pool(x_va, cat_features=cats)), 0, 100)
        oof[va_idx] = pred_va
        held_cluster = va[cfg.primary_group_col].iloc[0]
        row = {"Fold": fold, "HeldOutCluster": str(held_cluster)}
        row.update(regression_metrics(y_va, pred_va))
        row.update(regime_mae(y_va, pred_va, va[cfg.baseline_col].values))
        row.update(turbine_tail_mae(va, y_va, pred_va, cfg))
        fold_rows.append(row)
        flag = " <- TEST FOLD" if str(held_cluster) in cfg.true_proxy_weights else ""
        print(f"  fold {fold}/{cfg.n_splits}  diurnal={held_cluster}  n={len(va):,}  MAE={row['MAE']:.4f}  Ramp={row['Ramp_MAE']:.4f}{flag}")
        del tr, va, x_tr, x_va, model
        gc.collect()

    return _summarize_cv(df, oof, pd.DataFrame(fold_rows), cfg, label, feature_variant, features, cat_features)


def run_logit_regime_cv(df: pd.DataFrame, cfg: Config, feature_variant: str = "full", params: Optional[dict] = None, label: str = "LogitRegime", sample_weights=None) -> dict:
    params = cfg.catboost_base_params if params is None else params.copy()
    features, cat_features = get_feature_variant(feature_variant, df)
    split_groups = df[cfg.primary_group_col].astype(str)
    gkf = GroupKFold(n_splits=cfg.n_splits)
    fold_rows, oof = [], np.zeros(len(df), dtype=float)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(df, df[cfg.target_col], split_groups), 1):
        tr, va = df.iloc[tr_idx].copy(), df.iloc[va_idx].copy()
        x_tr, cats = prep_xy(tr, features, cat_features)
        x_va, _ = prep_xy(va, features, cat_features)
        y_tr = tr[cfg.target_col].astype("float32").values
        y_va = va[cfg.target_col].astype("float32").values
        base_tr, base_va, _ = fit_spline_baseline(tr[[cfg.baseline_col]].astype("float32"), y_tr, va[[cfg.baseline_col]].astype("float32"))
        resid_tr = y_tr - base_tr
        reg_tr = assign_speed_regime(tr[cfg.baseline_col].values)
        reg_va = assign_speed_regime(va[cfg.baseline_col].values)
        gate_feats = [f for f in features if f not in cats]
        gate = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=500, multi_class="multinomial"))])
        gate.fit(tr[gate_feats].astype("float32"), reg_tr)
        p_va = gate.predict_proba(va[gate_feats].astype("float32"))
        sw = sample_weights[tr_idx] if sample_weights is not None else None
        reg_preds = np.zeros((len(va), 3), dtype=float)
        for k in range(3):
            mask = reg_tr == k
            if mask.sum() < 100:
                continue
            sw_k = sw[mask] if sw is not None else None
            m = CatBoostRegressor(**params)
            m.fit(Pool(x_tr.loc[mask], label=resid_tr[mask], cat_features=cats, weight=sw_k))
            reg_preds[:, k] = m.predict(Pool(x_va, cat_features=cats))
            del m
            gc.collect()
        pred_va = np.clip(base_va + (p_va * reg_preds).sum(axis=1), 0, 100)
        oof[va_idx] = pred_va
        held_cluster = va[cfg.primary_group_col].iloc[0]
        row = {"Fold": fold, "HeldOutCluster": str(held_cluster), "Gate_LogLoss": log_loss(reg_va, p_va, labels=[0, 1, 2])}
        row.update(regression_metrics(y_va, pred_va))
        row.update(regime_mae(y_va, pred_va, va[cfg.baseline_col].values))
        row.update(turbine_tail_mae(va, y_va, pred_va, cfg))
        fold_rows.append(row)
        flag = " <- TEST FOLD" if str(held_cluster) in cfg.true_proxy_weights else ""
        print(f"  fold {fold}/{cfg.n_splits}  diurnal={held_cluster}  n={len(va):,}  MAE={row['MAE']:.4f}  Ramp={row['Ramp_MAE']:.4f}{flag}")
        del tr, va, x_tr, x_va, gate
        gc.collect()

    out = _summarize_cv(df, oof, pd.DataFrame(fold_rows), cfg, label, feature_variant, features, cat_features)
    out["summary"]["Gate_LogLoss_Mean"] = out["folds"]["Gate_LogLoss"].mean()
    return out


def run_lgbm_cv(df: pd.DataFrame, cfg: Config, feature_variant: str = "full", params: Optional[dict] = None, label: str = "LGBM", sample_weights=None) -> dict:
    features, cat_features = get_feature_variant(feature_variant, df)
    num_features = [f for f in features if f not in cat_features]
    params = cfg.lgbm_params if params is None or params == {} else {**cfg.lgbm_params, **params}
    gkf = GroupKFold(n_splits=cfg.n_splits)
    groups = df[cfg.primary_group_col].values
    y_all = df[cfg.target_col].astype("float32").values
    oof = np.zeros(len(df))
    fold_records = []

    for fold_i, (tr_idx, va_idx) in enumerate(gkf.split(df, groups=groups), 1):
        tr, va = df.iloc[tr_idx], df.iloc[va_idx]
        held_cluster = str(va[cfg.primary_group_col].iloc[0])
        x_tr = tr[num_features].astype("float32")
        x_va = va[num_features].astype("float32")
        y_tr = y_all[tr_idx]
        y_va = y_all[va_idx]
        base_tr, base_va, _ = fit_spline_baseline(tr[[cfg.baseline_col]].astype("float32"), y_tr, va[[cfg.baseline_col]].astype("float32"))
        sw_tr = sample_weights[tr_idx] if sample_weights is not None else None
        model = LGBMRegressor(**params)
        model.fit(x_tr, y_tr - base_tr, sample_weight=sw_tr)
        pred_va = np.clip(base_va + model.predict(x_va), 0, 100)
        oof[va_idx] = pred_va
        fold_mae = mean_absolute_error(y_va, pred_va)
        fold_ramp = regime_mae(y_va, pred_va, va[cfg.baseline_col].values)["Ramp_MAE"]
        flag = " <- TEST FOLD" if held_cluster in cfg.true_proxy_weights else ""
        print(f"  fold {fold_i}/{cfg.n_splits}  diurnal={held_cluster}  n={len(va):,}  MAE={fold_mae:.4f}  Ramp={fold_ramp:.4f}{flag}")
        fold_records.append({"Fold": fold_i, "HeldOutCluster": held_cluster, "MAE": fold_mae, "Ramp_MAE": fold_ramp, "IsTestFold": held_cluster in cfg.true_proxy_weights})

    return _summarize_cv(df, oof, pd.DataFrame(fold_records), cfg, label, feature_variant, num_features, [])


def _summarize_cv(df: pd.DataFrame, oof: np.ndarray, fold_df: pd.DataFrame, cfg: Config, label: str, feature_variant: str, features: List[str], cat_features: List[str]) -> dict:
    summary = regression_metrics(df[cfg.target_col].values, oof)
    summary.update(regime_mae(df[cfg.target_col].values, oof, df[cfg.baseline_col].values))
    summary.update(turbine_tail_mae(df, df[cfg.target_col].values, oof, cfg))
    summary["Fold_MAE_Mean"] = fold_df["MAE"].mean()
    summary["Fold_MAE_Worst"] = fold_df["MAE"].max()
    summary["Fold_MAE_Std"] = fold_df["MAE"].std(ddof=0)
    summary["TrueProxy"] = true_proxy(fold_df, cfg)
    summary["Label"] = label
    summary["FeatureVariant"] = feature_variant
    return {"summary": summary, "folds": fold_df, "oof": oof, "features": features, "cat_features": cat_features}


def full_fit_residual(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: Config, features: List[str], cat_features: List[str], params: dict, sample_weights=None) -> np.ndarray:
    x_tr, cats = prep_xy(train_df, features, cat_features)
    x_te, _ = prep_xy(test_df, features, cat_features)
    y_tr = train_df[cfg.target_col].astype("float32").values
    base_tr, base_te, _ = fit_spline_baseline(train_df[[cfg.baseline_col]].astype("float32"), y_tr, test_df[[cfg.baseline_col]].astype("float32"))
    model = CatBoostRegressor(**params)
    model.fit(Pool(x_tr, label=y_tr - base_tr, cat_features=cats, weight=sample_weights))
    return np.clip(base_te + model.predict(Pool(x_te, cat_features=cats)), 0, 100)


def full_fit_logit_regime(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: Config, features: List[str], cat_features: List[str], params: dict, sample_weights=None) -> np.ndarray:
    x_tr, cats = prep_xy(train_df, features, cat_features)
    x_te, _ = prep_xy(test_df, features, cat_features)
    y_tr = train_df[cfg.target_col].astype("float32").values
    base_tr, base_te, _ = fit_spline_baseline(train_df[[cfg.baseline_col]].astype("float32"), y_tr, test_df[[cfg.baseline_col]].astype("float32"))
    resid_tr = y_tr - base_tr
    reg_tr = assign_speed_regime(train_df[cfg.baseline_col].values)
    gate_feats = [f for f in features if f not in cats]
    gate = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=500, multi_class="multinomial"))])
    gate.fit(train_df[gate_feats].astype("float32"), reg_tr)
    p_te = gate.predict_proba(test_df[gate_feats].astype("float32"))
    reg_preds = np.zeros((len(test_df), 3), dtype=float)
    for k in range(3):
        mask = reg_tr == k
        if mask.sum() < 100:
            continue
        sw_k = sample_weights[mask] if sample_weights is not None else None
        model_k = CatBoostRegressor(**params)
        model_k.fit(Pool(x_tr.loc[mask], label=resid_tr[mask], cat_features=cats, weight=sw_k))
        reg_preds[:, k] = model_k.predict(Pool(x_te, cat_features=cats))
    return np.clip(base_te + (p_te * reg_preds).sum(axis=1), 0, 100)


def full_fit_lgbm_residual(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: Config, features: List[str], cat_features: List[str], params: Optional[dict] = None, sample_weights=None) -> np.ndarray:
    num_features = [f for f in features if f not in cat_features]
    params = cfg.lgbm_params if params is None else {**cfg.lgbm_params, **params}
    params = {**params, "n_estimators": params.get("n_estimators", 1000)}
    x_tr, _ = prep_xy(train_df, num_features, [])
    x_te, _ = prep_xy(test_df, num_features, [])
    y_tr = train_df[cfg.target_col].astype("float32").values
    base_tr, base_te, _ = fit_spline_baseline(train_df[[cfg.baseline_col]].astype("float32"), y_tr, test_df[[cfg.baseline_col]].astype("float32"))
    model = LGBMRegressor(**params)
    model.fit(x_tr, y_tr - base_tr, sample_weight=sample_weights)
    return np.clip(base_te + model.predict(x_te), 0, 100)
