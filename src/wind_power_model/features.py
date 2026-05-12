from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .config import Config


TIME_FEATURES = [
    "hour", "minute", "dayofyear", "month", "weekofyear",
    "sin_hour", "cos_hour", "sin_doy", "cos_doy",
]
CROSS_CAT_FEATURES = [
    "cluster_slope_rix_k4_x_sec12", "cluster_lat_lon_k4_x_sec12",
    "cluster_all_vars_k6_x_sec12",
]


def add_terrain_clusters(terrain_df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    t = terrain_df.copy()
    sc = StandardScaler()
    t["cluster_slope_rix_k4"] = KMeans(
        4, random_state=cfg.random_seed, n_init=20
    ).fit_predict(sc.fit_transform(t[["slope", "rix", "ridge"]]))
    t["cluster_lat_lon_k4"] = KMeans(
        4, random_state=cfg.random_seed, n_init=20
    ).fit_predict(sc.fit_transform(t[["latitude", "longitude"]]))
    t["cluster_all_vars_k6"] = KMeans(
        6, random_state=cfg.random_seed, n_init=20
    ).fit_predict(sc.fit_transform(t[["slope", "rix", "ridge", "latitude", "longitude"]]))
    return t


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out["time_stamp"], errors="coerce", cache=True)
    out["hour"] = dt.dt.hour.astype("Int16")
    out["minute"] = dt.dt.minute.astype("Int16")
    out["dayofyear"] = dt.dt.dayofyear.astype("Int16")
    out["month"] = dt.dt.month.astype("Int16")
    out["weekofyear"] = dt.dt.isocalendar().week.astype("Int16")
    out["sin_hour"] = np.sin(2 * np.pi * out["hour"].astype(float) / 24)
    out["cos_hour"] = np.cos(2 * np.pi * out["hour"].astype(float) / 24)
    out["sin_doy"] = np.sin(2 * np.pi * out["dayofyear"].astype(float) / 365.25)
    out["cos_doy"] = np.cos(2 * np.pi * out["dayofyear"].astype(float) / 365.25)
    return out


def add_direction_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    rad = np.deg2rad(out["wind_direction"].astype(float))
    out["sin_wdir"] = np.sin(rad)
    out["cos_wdir"] = np.cos(rad)
    out["wdir_sector_12"] = (np.floor((out["wind_direction"] % 360) / 30)).astype("Int16")
    out["wdir_sector_8"] = (np.floor((out["wind_direction"] % 360) / 45)).astype("Int16")
    return out


def add_speed_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    v = out["wind_speed"].astype(float).clip(lower=0)
    out["v"] = v
    out["v2"] = v ** 2
    out["v3"] = v ** 3
    out["sqrt_v"] = np.sqrt(v)
    out["log_v1p"] = np.log1p(v)
    out["low_ws_flag"] = (v < 3).astype("int8")
    out["ramp_ws_flag"] = ((v >= 3) & (v < 12)).astype("int8")
    out["high_ws_flag"] = (v >= 12).astype("int8")
    out["v_above_3"] = np.maximum(v - 3.0, 0)
    out["v_above_3_sq"] = out["v_above_3"] ** 2
    out["v_above_12"] = np.maximum(v - 12.0, 0)
    return out


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    v = out["wind_speed"].astype(float)
    if "temperature" in out.columns:
        temp = out["temperature"].astype(float)
        out["cold_flag"] = (temp < 0).astype("int8")
        out["temp_x_v"] = temp * v
        out["air_density_proxy"] = 1.0 / (temp + 273.15)
        out["v3_density_adj"] = v ** 3 * out["air_density_proxy"]
        out["v_density_adj"] = v * out["air_density_proxy"] ** (1.0 / 3.0)
    if "turbulence_intensity" in out.columns:
        ti = out["turbulence_intensity"].astype(float)
        out["ti2"] = ti ** 2
        out["ti_x_v"] = ti * v
        out["ti2_x_v"] = ti ** 2 * v
        ramp_flag = ((v >= 3) & (v < 12)).astype(float)
        out["ti_x_ramp_flag"] = ti * ramp_flag
    if "std_wind_direction" in out.columns:
        swd = out["std_wind_direction"].astype(float)
        out["std_wdir_x_v"] = swd * v
        out["std_wdir_over_v"] = swd / (v + 1e-3)
    return out


def add_terrain_interactions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    v = out["wind_speed"].astype(float)
    for col in ["slope", "rix", "ridge", "latitude", "longitude"]:
        if col in out.columns:
            c = out[col].astype(float)
            out[f"{col}_x_v"] = c * v
            out[f"{col}_x_sin_wdir"] = c * out["sin_wdir"].astype(float)
            out[f"{col}_x_cos_wdir"] = c * out["cos_wdir"].astype(float)
    if "rix" in out.columns:
        rix = out["rix"].astype(float)
        out["log_rix"] = np.log1p(rix)
        out["log_rix_x_v"] = np.log1p(rix) * v
        out["rix_x_v_x_sinwdir"] = rix * v * out["sin_wdir"].astype(float)
        out["rix_x_v_x_coswdir"] = rix * v * out["cos_wdir"].astype(float)
    return out


def add_cluster_crosses(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ["cluster_slope_rix_k4", "cluster_lat_lon_k4", "cluster_all_vars_k6"]:
        if c in out.columns:
            out[c] = out[c].astype(str)
            out[f"{c}_x_sec12"] = out[c] + "_" + out["wdir_sector_12"].astype(str)
    return out


def featurize_base(df: pd.DataFrame, terrain_df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out = df.merge(terrain_df, left_on=cfg.turbine_col, right_on="Turbine", how="left")
    out = add_time_features(out)
    out = add_direction_features(out)
    out = add_speed_features(out)
    out = add_weather_features(out)
    out = add_terrain_interactions(out)
    out = add_cluster_crosses(out)
    return out


@dataclass
class WakeGeometry:
    turbine_ids: List
    tid_to_idx: Dict
    dist_m: np.ndarray
    bearing: np.ndarray


def build_wake_geometry(terrain_df: pd.DataFrame) -> WakeGeometry:
    turb_pos = terrain_df.set_index("Turbine")[["latitude", "longitude"]]
    lat_to_m = 111000.0
    lon_to_m = 111000.0 * np.cos(np.deg2rad(turb_pos["latitude"].mean()))
    turb_ids = turb_pos.index.tolist()
    lats = turb_pos["latitude"].values
    lons = turb_pos["longitude"].values
    dlat = (lats[:, None] - lats[None, :]) * lat_to_m
    dlon = (lons[None, :] - lons[:, None]) * lon_to_m
    dist_m = np.sqrt(dlat ** 2 + dlon ** 2)
    bearing = (np.degrees(np.arctan2(dlon, dlat)) % 360)
    np.fill_diagonal(dist_m, np.inf)
    return WakeGeometry(turb_ids, {t: i for i, t in enumerate(turb_ids)}, dist_m, bearing)


def add_wake_features(df: pd.DataFrame, geometry: WakeGeometry, cfg: Config) -> pd.DataFrame:
    out = df.copy()
    tids = df[cfg.turbine_col].values
    wdirs = df["wind_direction"].astype(float).values
    n_upwind = np.zeros(len(df), dtype=np.float32)
    min_up_dist = np.full(len(df), cfg.wake_dist_max_m, dtype=np.float32)
    wake_deficit = np.zeros(len(df), dtype=np.float32)

    for row_i, (tid, wd) in enumerate(zip(tids, wdirs)):
        if tid not in geometry.tid_to_idx:
            continue
        i = geometry.tid_to_idx[tid]
        dists = geometry.dist_m[i]
        bearings = geometry.bearing[i]
        ang_diff = np.abs(((bearings - wd + 180) % 360) - 180)
        upwind_mask = (ang_diff <= cfg.wake_angle_deg) & (dists <= cfg.wake_dist_max_m)
        up_dists = dists[upwind_mask]
        n_upwind[row_i] = upwind_mask.sum()
        if len(up_dists) > 0:
            min_up_dist[row_i] = up_dists.min()
            wake_deficit[row_i] = (1.0 / up_dists).sum()

    out["n_upwind_turbines"] = n_upwind
    out["min_upwind_dist_m"] = min_up_dist
    out["wake_deficit"] = wake_deficit
    out["wake_deficit_x_v"] = wake_deficit * df["wind_speed"].astype(float).values
    return out


def add_diurnal_features(train_ft: pd.DataFrame, test_ft: pd.DataFrame, cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    all_obs = pd.concat(
        [
            train_ft[[cfg.turbine_col, "hour", "month", "wind_speed"]],
            test_ft[[cfg.turbine_col, "hour", "month", "wind_speed"]],
        ],
        ignore_index=True,
    )

    turb_mean_ws = all_obs.groupby(cfg.turbine_col)["wind_speed"].mean().rename("turb_mean_ws")
    turb_std_ws = all_obs.groupby(cfg.turbine_col)["wind_speed"].std().rename("turb_std_ws")
    turb_hour_mean = all_obs.groupby([cfg.turbine_col, "hour"])["wind_speed"].mean().rename("turb_hour_mean_ws")
    turb_hour_month_mean = all_obs.groupby([cfg.turbine_col, "hour", "month"])["wind_speed"].mean().rename("turb_hour_month_mean_ws")
    turb_month_mean = all_obs.groupby([cfg.turbine_col, "month"])["wind_speed"].mean().rename("turb_month_mean_ws")

    def _add(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["turb_mean_ws"] = out[cfg.turbine_col].map(turb_mean_ws)
        out["turb_std_ws"] = out[cfg.turbine_col].map(turb_std_ws)
        out = out.join(turb_hour_mean, on=[cfg.turbine_col, "hour"])
        out = out.join(turb_month_mean, on=[cfg.turbine_col, "month"])
        out = out.join(turb_hour_month_mean, on=[cfg.turbine_col, "hour", "month"])
        v = out["wind_speed"].astype(float)
        out["ws_diurnal_dev"] = v - out["turb_hour_mean_ws"].astype(float)
        out["ws_diurnal_ratio"] = v / (out["turb_hour_mean_ws"].astype(float) + 0.1)
        out["ws_monthly_dev"] = v - out["turb_month_mean_ws"].astype(float)
        out["ws_hour_month_dev"] = v - out["turb_hour_month_mean_ws"].astype(float)
        out["ws_hour_month_ratio"] = v / (out["turb_hour_month_mean_ws"].astype(float) + 0.1)
        return out

    train_out = _add(train_ft)
    test_out = _add(test_ft)

    hour_profiles = all_obs.groupby([cfg.turbine_col, "hour"])["wind_speed"].mean().unstack(fill_value=0)
    hour_profiles = hour_profiles.div(hour_profiles.mean(axis=1) + 1e-6, axis=0)
    x_profiles = StandardScaler().fit_transform(hour_profiles)
    labels = KMeans(
        n_clusters=cfg.n_diurnal_clusters,
        random_state=cfg.random_seed,
        n_init=20,
    ).fit_predict(x_profiles)
    diurnal_map = dict(zip(hour_profiles.index, labels.astype(str)))
    train_out["diurnal_cluster"] = train_out[cfg.turbine_col].map(diurnal_map)
    test_out["diurnal_cluster"] = test_out[cfg.turbine_col].map(diurnal_map)

    diagnostics = {
        "test_diurnal_assignments": test_out.drop_duplicates(cfg.turbine_col).set_index(cfg.turbine_col)["diurnal_cluster"].sort_index().to_dict(),
        "train_turbs_per_diurnal": train_out.drop_duplicates(cfg.turbine_col).groupby("diurnal_cluster")[cfg.turbine_col].count().to_dict(),
    }
    return train_out, test_out, diagnostics


def get_feature_lists(train_df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    all_features = [
        "wind_speed", "wind_direction", "temperature", "turbulence_intensity", "std_wind_direction",
        "slope", "rix", "ridge", "longitude", "latitude",
        "cluster_slope_rix_k4", "cluster_lat_lon_k4", "cluster_all_vars_k6", "diurnal_cluster",
        "hour", "minute", "dayofyear", "month", "weekofyear", "sin_hour", "cos_hour", "sin_doy", "cos_doy",
        "sin_wdir", "cos_wdir", "wdir_sector_12", "wdir_sector_8",
        "v", "v2", "v3", "sqrt_v", "log_v1p", "low_ws_flag", "ramp_ws_flag", "high_ws_flag",
        "v_above_3", "v_above_3_sq", "v_above_12",
        "cold_flag", "temp_x_v", "ti2", "ti_x_v", "ti2_x_v", "std_wdir_x_v", "std_wdir_over_v",
        "slope_x_v", "slope_x_sin_wdir", "slope_x_cos_wdir",
        "rix_x_v", "rix_x_sin_wdir", "rix_x_cos_wdir",
        "ridge_x_v", "ridge_x_sin_wdir", "ridge_x_cos_wdir",
        "latitude_x_v", "latitude_x_sin_wdir", "latitude_x_cos_wdir",
        "longitude_x_v", "longitude_x_sin_wdir", "longitude_x_cos_wdir",
        "log_rix", "log_rix_x_v", "rix_x_v_x_sinwdir", "rix_x_v_x_coswdir",
        "cluster_slope_rix_k4_x_sec12", "cluster_lat_lon_k4_x_sec12", "cluster_all_vars_k6_x_sec12",
        "turb_mean_ws", "turb_std_ws", "turb_hour_mean_ws", "ws_diurnal_dev", "ws_diurnal_ratio",
        "turb_month_mean_ws", "ws_monthly_dev", "turb_hour_month_mean_ws", "ws_hour_month_dev", "ws_hour_month_ratio",
        "air_density_proxy", "v3_density_adj", "v_density_adj", "ti_x_ramp_flag",
        "n_upwind_turbines", "min_upwind_dist_m", "wake_deficit", "wake_deficit_x_v",
    ]
    base_cat = [
        "cluster_slope_rix_k4", "cluster_lat_lon_k4", "cluster_all_vars_k6", "diurnal_cluster",
        "wdir_sector_12", "wdir_sector_8",
        "cluster_slope_rix_k4_x_sec12", "cluster_lat_lon_k4_x_sec12", "cluster_all_vars_k6_x_sec12",
    ]
    return [f for f in all_features if f in train_df.columns], [f for f in base_cat if f in train_df.columns]


def get_feature_variant(name: str, train_df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    feats, cats = get_feature_lists(train_df)
    if name == "full":
        return feats, cats
    if name == "no_time":
        return [f for f in feats if f not in TIME_FEATURES], cats
    if name == "no_cross_cat":
        return [f for f in feats if f not in CROSS_CAT_FEATURES], [f for f in cats if f not in CROSS_CAT_FEATURES]
    if name == "no_time_no_cross_cat":
        return [f for f in feats if f not in TIME_FEATURES and f not in CROSS_CAT_FEATURES], [f for f in cats if f not in CROSS_CAT_FEATURES]
    raise ValueError(f"Unknown feature variant: {name!r}")
