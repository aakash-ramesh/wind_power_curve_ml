from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


@dataclass(frozen=True)
class Config:
    """Project configuration and model hyperparameters."""

    train_path: Path = Path("data/raw/1_Training_Data.csv")
    test_path: Path = Path("data/raw/3_Testing_Data.csv")
    terrain_path: Path = Path("data/raw/2_TerrainData.csv")

    random_seed: int = 42
    target_col: str = "power"
    baseline_col: str = "wind_speed"
    turbine_col: str = "turb_id"

    primary_group_col: str = "diurnal_cluster"
    n_diurnal_clusters: int = 3
    n_splits: int = 3

    true_proxy_weights: Dict[str, int] = field(
        default_factory=lambda: {"1": 7, "2": 6}
    )
    terrain_sample_weights: Dict[str, float] = field(
        default_factory=lambda: {"0": 4.0, "2": 2.0, "3": 7.0}
    )
    default_sample_weight: float = 1.0

    registry_dir: Path = Path("model_registry")
    submissions_dir: Path = Path("submissions")

    wake_angle_deg: float = 30.0
    wake_dist_max_m: float = 3000.0

    @property
    def catboost_base_params(self) -> dict:
        return dict(
            loss_function="MAE",
            eval_metric="MAE",
            iterations=500,
            learning_rate=0.04,
            depth=8,
            l2_leaf_reg=5,
            random_strength=1.0,
            min_data_in_leaf=25,
            verbose=0,
            random_seed=self.random_seed,
        )

    @property
    def catboost_robust_params(self) -> dict:
        return dict(
            loss_function="MAE",
            eval_metric="MAE",
            iterations=700,
            learning_rate=0.03,
            depth=5,
            l2_leaf_reg=8,
            random_strength=1.5,
            min_data_in_leaf=80,
            verbose=0,
            random_seed=self.random_seed,
        )

    @property
    def lgbm_params(self) -> dict:
        return dict(
            objective="mae",
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=127,
            min_child_samples=25,
            reg_lambda=5,
            colsample_bytree=0.8,
            subsample=0.8,
            random_state=self.random_seed,
            n_jobs=-1,
            verbose=-1,
        )
