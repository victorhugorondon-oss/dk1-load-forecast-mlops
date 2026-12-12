"""REST API that serves the day-ahead consumption forecasts.

Run locally:
    uvicorn api.main:app --reload
Interactive documentation: http://127.0.0.1:8000/docs
"""

import os
import sys
from datetime import date
from enum import Enum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, HTTPException, Query  # noqa: E402

from dk1forecast import __version__  # noqa: E402
from dk1forecast.data import load_clean  # noqa: E402
from dk1forecast.metrics import metrics  # noqa: E402
from dk1forecast.predict import Forecaster  # noqa: E402

DATA_FILE = Path(os.getenv("DK1_DATA_FILE", ROOT / "data" / "dk1_inputs_2024.parquet"))
MODEL_DIR = Path(os.getenv("DK1_MODEL_DIR", ROOT / "models"))

forecaster = Forecaster(MODEL_DIR)
forecaster.set_data(load_clean(DATA_FILE))
AVAILABLE = {d.date() for d in forecaster.test_dates()}  # out-of-sample days only


class Scenario(str, Enum):
    base = "base"
    renewables = "renewables"


app = FastAPI(
    title="DK1 day-ahead electricity consumption forecast",
    version=__version__,
    description=(
        "Hourly consumption forecasts for Western Denmark (DK1) for the next delivery day, "
        "produced with the XGBoost models of Rondón Cordero, Montuori & Alcázar-Ortega (2026), "
        "Sustainability 18(23), 12433. Replays the 2024 test year."
    ),
)


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__, "scenarios": forecaster.scenarios}


@app.get("/model/info")
def model_info():
    meta = forecaster.metadata
    return {
        "zone": meta["zone"],
        "trained_at_utc": meta["trained_at_utc"],
        "train_period": meta["train_period"],
        "test_period": meta["test_period"],
        "scenarios": {
            name: {"label": s["label"], "n_features": len(s["features"]), "test_metrics": s["test_metrics"]}
            for name, s in meta["scenarios"].items()
        },
        "benchmarks_test": meta["benchmarks_test"],
        "information_constraint_audit": meta["audit"],
        "available_dates": [min(AVAILABLE).isoformat(), max(AVAILABLE).isoformat()],
    }


@app.get("/forecast")
def forecast(
    delivery_date: date = Query(..., description="Local delivery day (YYYY-MM-DD)", examples=["2024-06-12"]),
    scenario: Scenario = Query(Scenario.base, description="base (issued 13:00) or renewables (issued 18:30)"),
):
    if delivery_date not in AVAILABLE:
        raise HTTPException(
            status_code=404,
            detail=f"No complete inputs for {delivery_date}. Available: {min(AVAILABLE)} to {max(AVAILABLE)}.",
        )
    out = forecaster.forecast(delivery_date, scenario.value)
    hours = [
        {
            "time_local": t.strftime("%Y-%m-%d %H:%M"),
            "time_utc": u.strftime("%Y-%m-%d %H:%M"),
            "forecast_mwh": round(float(f), 1),
            "actual_mwh": None if a != a else round(float(a), 1),
        }
        for t, u, f, a in zip(out["time_local"], out["time_utc"], out["forecast_mwh"], out["actual_mwh"])
    ]
    result = {"zone": forecaster.metadata["zone"], "delivery_date": delivery_date.isoformat(),
              "scenario": scenario.value, "n_hours": len(hours), "hours": hours}
    known = out.dropna(subset=["actual_mwh"])
    if len(known) == len(out):
        result["day_metrics"] = {k: round(v, 3) for k, v in
                                 metrics(known["actual_mwh"], known["forecast_mwh"]).items()}
    return result
