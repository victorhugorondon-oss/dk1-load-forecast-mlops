from pathlib import Path

import pytest

from dk1forecast.config import load_config
from dk1forecast.data import load_clean
from dk1forecast.predict import Forecaster

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def data():
    return load_clean(ROOT / "data" / "dk1_inputs_2024.parquet")


@pytest.fixture(scope="session")
def forecaster(data):
    f = Forecaster(ROOT / "models")
    f.set_data(data)
    return f
