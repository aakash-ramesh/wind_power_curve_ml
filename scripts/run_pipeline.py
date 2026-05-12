#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from wind_power_model.config import Config
from wind_power_model.pipeline import run_full_pipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Run wind power model training, CV, and submission generation.")
    parser.add_argument("--train", type=Path, default=Path("data/raw/1_Training_Data.csv"), help="Training CSV path")
    parser.add_argument("--test", type=Path, default=Path("data/raw/3_Testing_Data.csv"), help="Test CSV path")
    parser.add_argument("--terrain", type=Path, default=Path("data/raw/2_TerrainData.csv"), help="Terrain CSV path")
    parser.add_argument("--make-blends", action="store_true", help="Also create CatBoost/LightGBM blended submissions")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config(train_path=args.train, test_path=args.test, terrain_path=args.terrain)
    run_full_pipeline(cfg, make_blends=args.make_blends)


if __name__ == "__main__":
    main()
