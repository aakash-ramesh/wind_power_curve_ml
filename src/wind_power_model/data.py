from __future__ import annotations

from typing import Tuple

import pandas as pd

from .config import Config
from .features import (
    add_diurnal_features,
    add_terrain_clusters,
    add_wake_features,
    build_wake_geometry,
    featurize_base,
)


def load_raw_data(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(cfg.train_path)
    test = pd.read_csv(cfg.test_path)
    terrain = pd.read_csv(cfg.terrain_path)
    return train, test, terrain


def build_features(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    train, test, terrain = load_raw_data(cfg)
    terrain_clustered = add_terrain_clusters(terrain, cfg)
    train_ft = featurize_base(train, terrain_clustered, cfg)
    test_ft = featurize_base(test, terrain_clustered, cfg)

    geometry = build_wake_geometry(terrain)
    train_ft = add_wake_features(train_ft, geometry, cfg)
    test_ft = add_wake_features(test_ft, geometry, cfg)

    train_ft, test_ft, diagnostics = add_diurnal_features(train_ft, test_ft, cfg)
    return train_ft, test_ft, terrain_clustered, diagnostics
