#!/usr/bin/env python
from __future__ import annotations

import argparse

from wind_power_model.config import Config
from wind_power_model.registry import ExperimentRegistry


def main():
    parser = argparse.ArgumentParser(description="Update an experiment with a Kaggle public MAE score.")
    parser.add_argument("experiment_id")
    parser.add_argument("public_mae", type=float)
    parser.add_argument("--notes", default=None)
    args = parser.parse_args()
    ExperimentRegistry(Config()).update_kaggle_result(args.experiment_id, args.public_mae, args.notes)


if __name__ == "__main__":
    main()
