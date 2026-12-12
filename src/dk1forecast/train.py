"""Train, evaluate and register the day-ahead models.

Usage:
    python -m dk1forecast.train --data path/to/00_MAESTRO_DK1.csv
    python -m dk1forecast.train --data path/to/00_MAESTRO_DK1.csv --mlflow

Every run is logged to MLflow (parameters, test metrics, information-constraint audit
and the model itself) when --mlflow is given; browse them with
    mlflow ui --backend-store-uri sqlite:///mlflow.db The models served by the API and the
dashboard are written to models/ together with metadata.json.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import xgboost as xgb

from . import __version__
from .config import PROJECT_ROOT, load_config
from .data import load_master
from .features import audit_information_constraints, build_features
from .metrics import metrics


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def train(data_path: Path, model_dir: Path, use_mlflow: bool = False, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    df = load_master(data_path)
    X, scenarios = build_features(df, cfg)
    y = df["target"]

    audit = audit_information_constraints(df.index, cfg)
    print("Information-constraint audit:")
    for k, v in audit.items():
        print(f"  {k:50s} {'PASS' if v else 'FAIL'}")
    if not all(audit.values()):
        raise RuntimeError("Information-constraint audit failed: the features would leak future data.")

    # both models are trained and evaluated on the same hours
    used = sorted({c for cols in scenarios.values() for c in cols})
    complete = X[used].notna().all(axis=1) & y.notna()
    train_mask = (X.index <= pd.Timestamp(cfg["train_end"])) & complete
    test_mask = (X.index >= pd.Timestamp(cfg["test_start"])) & complete
    y_train, y_test = y[train_mask], y[test_mask]
    print(f"\nTraining: {y_train.index.min()} -> {y_train.index.max()}  (n = {len(y_train)})")
    print(f"Test    : {y_test.index.min()} -> {y_test.index.max()}  (n = {len(y_test)})")

    # naive benchmarks available at issue time
    y_rt = df["load_rt"]
    benchmarks = {
        "Seasonal_2days": metrics(y_test, y_rt.shift(48)[test_mask]),
        "Seasonal_weekly": metrics(y_test, y_rt.shift(168)[test_mask]),
    }

    params = dict(cfg["xgb_params"])
    n_estimators = params.pop("n_estimators")
    model_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "package_version": __version__,
        "zone": cfg["zone"],
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "data_file": Path(data_path).name,
        "data_sha256_16": file_hash(Path(data_path)),
        "train_period": [str(y_train.index.min()), str(y_train.index.max())],
        "test_period": [str(y_test.index.min()), str(y_test.index.max())],
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "xgb_params": cfg["xgb_params"],
        "audit": audit,
        "benchmarks_test": benchmarks,
        "scenarios": {},
    }

    if use_mlflow:
        import mlflow
        import mlflow.xgboost
        mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
        if mlflow.get_experiment_by_name(f"{cfg['zone']}-day-ahead") is None:
            mlflow.create_experiment(f"{cfg['zone']}-day-ahead",
                                     artifact_location=(PROJECT_ROOT / "mlruns").as_uri())
        mlflow.set_experiment(f"{cfg['zone']}-day-ahead")

    for name, cols in scenarios.items():
        dtrain = xgb.DMatrix(X.loc[train_mask, cols], label=y_train, feature_names=cols)
        dtest = xgb.DMatrix(X.loc[test_mask, cols], feature_names=cols)
        booster = xgb.train(params, dtrain, num_boost_round=n_estimators)
        pred = booster.predict(dtest)
        m = metrics(y_test, pred)
        model_file = f"xgb_{cfg['zone'].lower()}_{name}.ubj"
        booster.save_model(model_dir / model_file)
        meta["scenarios"][name] = {
            "label": cfg["scenarios"][name]["label"],
            "model_file": model_file,
            "features": cols,
            "test_metrics": m,
        }
        print(f"\n{name:11s} ({len(cols)} features)  test RMSE {m['RMSE']:.2f}  MAE {m['MAE']:.2f}  "
              f"MAPE {m['MAPE']:.2f}%  R2 {m['R2']:.3f}")

        if use_mlflow:
            with mlflow.start_run(run_name=f"{cfg['zone']}-{name}"):
                mlflow.set_tags({"zone": cfg["zone"], "scenario": name, "package_version": __version__,
                                 "data_sha256_16": meta["data_sha256_16"]})
                mlflow.log_params({**cfg["xgb_params"], "n_features": len(cols),
                                   "train_end": cfg["train_end"], "test_start": cfg["test_start"]})
                mlflow.log_metrics({f"test_{k}": v for k, v in m.items()})
                mlflow.log_dict(audit, "audit.json")
                mlflow.log_dict({"features": cols}, "features.json")
                mlflow.xgboost.log_model(booster, name="model")

    for name, b in benchmarks.items():
        print(f"{name:15s} test RMSE {b['RMSE']:.2f}")

    with open(model_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nModels and metadata written to {model_dir}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="Path to 00_MAESTRO_DK1.csv")
    parser.add_argument("--models", default=PROJECT_ROOT / "models", type=Path, help="Output folder")
    parser.add_argument("--mlflow", action="store_true", help="Log the runs to MLflow (./mlruns)")
    args = parser.parse_args()
    train(args.data, args.models, use_mlflow=args.mlflow)


if __name__ == "__main__":
    main()
