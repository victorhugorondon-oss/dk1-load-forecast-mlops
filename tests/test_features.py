import numpy as np

from dk1forecast.features import audit_information_constraints, build_features, calendar_features
from dk1forecast.metrics import metrics


def test_scenarios_have_the_article_feature_counts(data, cfg):
    _, scenarios = build_features(data, cfg)
    assert len(scenarios["base"]) == 50  # E1_Base
    assert len(scenarios["renewables"]) == 53  # E5_RenForecast


def test_no_future_information_is_used(data, cfg):
    audit = audit_information_constraints(data.index, cfg)
    assert all(audit.values()), audit


def test_lags_are_at_least_48_hours_old(data, cfg):
    X, _ = build_features(data, cfg)
    t = data.index[400]
    assert X.loc[t, "cons_lag48"] == data["load_rt"].iloc[400 - 48]


def test_calendar_dummies_are_one_hot(data, cfg):
    cal = calendar_features(data.index, cfg["timezone"])
    hours = cal[[c for c in cal if c.startswith("hour_")]].sum(axis=1)
    assert set(hours.unique()) <= {0, 1}


def test_metrics_on_a_perfect_forecast():
    y = np.array([1.0, 2.0, 3.0])
    m = metrics(y, y)
    assert m["RMSE"] == 0 and m["MAE"] == 0 and m["R2"] == 1
