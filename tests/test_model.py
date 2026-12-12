import pytest

from dk1forecast.metrics import metrics


def test_both_scenarios_are_served(forecaster):
    assert set(forecaster.scenarios) == {"base", "renewables"}


@pytest.mark.parametrize("day,hours", [("2024-06-12", 24), ("2024-03-31", 23), ("2024-10-27", 25)])
def test_one_forecast_per_local_hour(forecaster, day, hours):
    out = forecaster.forecast(day, "base")
    assert len(out) == hours
    assert out["forecast_mwh"].notna().all()


def test_forecasts_are_physically_plausible(forecaster):
    out = forecaster.forecast("2024-01-24", "renewables")
    assert out["forecast_mwh"].between(1000, 5000).all()


def test_served_model_matches_its_registered_accuracy(forecaster):
    """Guards against serving a wrong or corrupted model file."""
    for scenario, info in forecaster.metadata["scenarios"].items():
        assert info["test_metrics"]["RMSE"] < 260
    errors = [metrics(o["actual_mwh"], o["forecast_mwh"])["RMSE"]
              for o in (forecaster.forecast(d, "base") for d in forecaster.test_dates()[::30])]
    assert sum(errors) / len(errors) < 300


def test_renewables_model_beats_naive_benchmark(forecaster):
    meta = forecaster.metadata
    naive = min(b["RMSE"] for b in meta["benchmarks_test"].values())
    assert meta["scenarios"]["renewables"]["test_metrics"]["RMSE"] < naive


def test_unknown_scenario_is_rejected(forecaster):
    with pytest.raises(KeyError):
        forecaster.forecast("2024-06-12", "magic")
