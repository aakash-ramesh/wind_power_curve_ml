from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import Config


def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, pd.Series):
        return obj.tolist()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_serializable(x) for x in obj]
    return obj


def _stable_hash(payload: Dict) -> str:
    s = json.dumps(_to_serializable(payload), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(s.encode()).hexdigest()[:16]


class ExperimentRegistry:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.registry_dir = cfg.registry_dir
        self.artifacts_dir = self.registry_dir / "artifacts"
        self.jsonl_path = self.registry_dir / "experiment_registry.jsonl"
        self.csv_path = self.registry_dir / "experiment_registry.csv"
        self.registry_dir.mkdir(exist_ok=True, parents=True)
        self.artifacts_dir.mkdir(exist_ok=True, parents=True)

    def _read_jsonl(self) -> List[Dict]:
        if not self.jsonl_path.exists():
            return []
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _write_jsonl(self, rows: List[Dict]) -> None:
        with open(self.jsonl_path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(_to_serializable(row), ensure_ascii=False) + "\n")

    def refresh_csv(self) -> pd.DataFrame:
        rows = self._read_jsonl()
        if not rows:
            pd.DataFrame().to_csv(self.csv_path, index=False)
            return pd.DataFrame()
        summary = [
            {
                "experiment_id": r.get("experiment_id"),
                "created_at": r.get("created_at"),
                "name": r.get("name"),
                "model_family": r.get("model_family"),
                "feature_variant": r.get("feature_variant"),
                "validation_scheme": r.get("validation_scheme"),
                "fold_mae_mean": r.get("metrics", {}).get("fold_mae_mean"),
                "fold_mae_worst": r.get("metrics", {}).get("fold_mae_worst"),
                "true_proxy": r.get("metrics", {}).get("true_proxy"),
                "ramp_mae": r.get("metrics", {}).get("ramp_mae"),
                "kaggle_public_mae": r.get("kaggle", {}).get("public_mae"),
                "submission_file": r.get("artifacts", {}).get("submission_file"),
                "notes": r.get("notes"),
            }
            for r in rows
        ]
        df = pd.DataFrame(summary).sort_values("created_at", ascending=False)
        df.to_csv(self.csv_path, index=False)
        return df

    def log_experiment(
        self,
        *,
        name: str,
        model_family: str,
        feature_variant: str,
        validation_scheme: str,
        features: list,
        cat_features: list,
        params: dict,
        metrics: Optional[dict] = None,
        submission_file: Optional[str] = None,
        oof_predictions=None,
        test_predictions=None,
        notes: Optional[str] = None,
        experiment_id: Optional[str] = None,
    ) -> str:
        now = datetime.utcnow().isoformat(timespec="seconds") + "Z"
        cfg_payload = dict(
            name=name,
            model_family=model_family,
            feature_variant=feature_variant,
            validation_scheme=validation_scheme,
            features=features,
            cat_features=cat_features,
            params=params,
        )
        config_hash = _stable_hash(cfg_payload)
        rows = self._read_jsonl()
        existing_idx = next((i for i, r in enumerate(rows) if r.get("experiment_id") == experiment_id), None)
        if experiment_id is None:
            experiment_id = str(uuid.uuid4())[:8]
        bundle = self.artifacts_dir / experiment_id
        bundle.mkdir(exist_ok=True, parents=True)
        artifact_paths = {}
        if submission_file and os.path.exists(submission_file):
            dst = bundle / Path(submission_file).name
            shutil.copy2(submission_file, dst)
            artifact_paths["submission_file"] = str(dst)
        if oof_predictions is not None:
            path = bundle / "oof_predictions.npy"
            np.save(path, np.asarray(oof_predictions))
            artifact_paths["oof_predictions"] = str(path)
        if test_predictions is not None:
            path = bundle / "test_predictions.npy"
            np.save(path, np.asarray(test_predictions))
            artifact_paths["test_predictions"] = str(path)
        cfg_path = bundle / "config_snapshot.json"
        with open(cfg_path, "w") as f:
            json.dump(_to_serializable({**cfg_payload, "config_hash": config_hash}), f, indent=2)
        artifact_paths["config_snapshot"] = str(cfg_path)
        record = dict(
            experiment_id=experiment_id,
            created_at=now,
            updated_at=now,
            name=name,
            model_family=model_family,
            feature_variant=feature_variant,
            validation_scheme=validation_scheme,
            features=_to_serializable(features),
            cat_features=_to_serializable(cat_features),
            params=_to_serializable(params),
            config_hash=config_hash,
            metrics=_to_serializable(metrics or {}),
            kaggle={"public_mae": None},
            artifacts=artifact_paths,
            notes=notes,
        )
        if existing_idx is not None:
            existing = rows[existing_idx]
            record["created_at"] = existing.get("created_at", now)
            merged_metrics = dict(existing.get("metrics", {}))
            merged_metrics.update(record["metrics"])
            record["metrics"] = merged_metrics
            merged_artifacts = dict(existing.get("artifacts", {}))
            merged_artifacts.update(record["artifacts"])
            record["artifacts"] = merged_artifacts
            rows[existing_idx] = record
        else:
            rows.append(record)
        self._write_jsonl(rows)
        self.refresh_csv()
        print(f"  [registry] logged: {name} | id={experiment_id} | hash={config_hash}")
        return experiment_id

    def update_kaggle_result(self, experiment_id: str, public_mae: float, notes: Optional[str] = None) -> None:
        rows = self._read_jsonl()
        now = datetime.utcnow().isoformat(timespec="seconds") + "Z"
        for row in rows:
            if row.get("experiment_id") == experiment_id:
                row.setdefault("kaggle", {})["public_mae"] = float(public_mae)
                row["updated_at"] = now
                if notes:
                    row["notes"] = notes
                break
        else:
            raise ValueError(f"experiment_id {experiment_id!r} not found")
        self._write_jsonl(rows)
        self.refresh_csv()
