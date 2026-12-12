# DK1 day-ahead electricity consumption forecasting: from research to production

[![CI](https://github.com/victorhugorondon-oss/dk1-load-forecast-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/victorhugorondon-oss/dk1-load-forecast-mlops/actions/workflows/ci.yml)
[![Paper](https://img.shields.io/badge/DOI-10.3390%2Fsu182312433-blue)](https://doi.org/10.3390/su182312433)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![Live dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://dk1-load-forecast.streamlit.app/)

**▶ Live dashboard: [dk1-load-forecast.streamlit.app](https://dk1-load-forecast.streamlit.app/)**

This project turns the forecasting models of a peer-reviewed article into a **tested, versioned, containerised and deployable forecasting service**.
It predicts the hourly electricity consumption of Western Denmark (DK1) for every hour of the next day, using only information that is actually available when the forecast is issued.

> Rondón Cordero, V. H., Montuori, L., & Alcázar-Ortega, M. (2026). The Horizon-Dependent Value of Renewable Information for Electricity Consumption Forecasting in Sustainable Power Systems: A Hybrid Ensemble Approach for Western Denmark (DK1). *Sustainability*, 18(23), 12433. https://doi.org/10.3390/su182312433
>
> Research code: [renewable-information-consumption-forecasting-dk1](https://github.com/victorhugorondon-oss/renewable-information-consumption-forecasting-dk1)

![Dashboard](docs/dashboard.png)

## What is in this repository

| Piece | Tool | Where |
|---|---|---|
| Reusable Python package (data, features, training, inference) | Python, pandas, XGBoost | `src/dk1forecast/` |
| Single configuration file (issue times, splits, hyperparameters) | YAML | `configs/config.yaml` |
| Experiment tracking and model logging | MLflow | `python -m dk1forecast.train --mlflow` |
| Data-leakage audit that blocks training if a feature uses future data | Python | `features.audit_information_constraints` |
| Automated tests (time zones and daylight saving, features, model, API) | pytest | `tests/` (22 tests) |
| REST API with interactive documentation | FastAPI | `api/main.py` |
| Container image | Docker | `Dockerfile` |
| Continuous integration: tests, image build and a live call to the container on every push | GitHub Actions | `.github/workflows/ci.yml` |
| Interactive dashboard | Streamlit, Plotly | `app/streamlit_app.py` |

```mermaid
flowchart LR
    A[Energinet and weather data<br/>hourly, 2021-2024] --> B[load_master<br/>cleaning]
    B --> C[build_features<br/>calendar, lags >= 48 h,<br/>price, temperature, wind and solar forecasts]
    C --> D{Leakage audit}
    D -- pass --> E[train.py<br/>XGBoost, chronological split]
    E --> F[(MLflow<br/>params, metrics, models)]
    E --> G[models/<br/>xgb_*.ubj + metadata.json]
    G --> H[FastAPI<br/>/forecast]
    G --> I[Streamlit dashboard]
    H --> J[Docker image]
    K[GitHub Actions] -. tests + build + smoke test .-> J
```

## The forecasting problem

* **Target:** hourly gross consumption minus behind-the-meter self-consumption (solar and local CHP), from Energinet settlement data.
* **Base model, issued at 13:00 local time on the day before delivery** (lead times 11 to 34 h): calendar dummies and Danish holidays, consumption lags of at least 48 h, the day-ahead price (published at 12:45) and the archived GFS temperature forecast from a run published at least 6 h before issue.
* **Renewables model, issued at 18:30:** the same inputs plus Energinet's day-ahead wind and solar forecasts, published at 18:00.
* **Split:** training 2021 to 2023, out-of-sample test 2024. Daylight-saving days (23 and 25 hours) are handled explicitly.

## Results on the 2024 test year (out of sample)

| Model | Features | RMSE (MWh) | MAE (MWh) | MAPE | R² |
|---|---:|---:|---:|---:|---:|
| Base model (issued 13:00) | 50 | 208.2 | 154.2 | 5.77% | 0.81 |
| With wind and solar forecasts (issued 18:30) | 53 | **182.1** | **132.7** | **4.95%** | **0.85** |
| Naive: same hour one week before | 1 | 328.1 | 234.9 | 8.65% | 0.53 |
| Naive: same hour two days before | 1 | 366.0 | 278.4 | 10.57% | 0.41 |

Both models are evaluated on the same 8,203 hours. The base model reproduces the article closely (RMSE 213.79 in the paper).
The small differences come from one step left out of this package: the paper fills missing temperature forecasts with a second weather model, which needs an internet download.

![MLflow runs](docs/mlflow_runs.png)

## Quick start

```bash
git clone https://github.com/victorhugorondon-oss/dk1-load-forecast-mlops.git
cd dk1-load-forecast-mlops
pip install -r requirements-dev.txt
```

**Use the trained models** (included in `models/`, with the 2024 inputs in `data/`):

```bash
pytest                                   # run the 22 tests
uvicorn api.main:app --reload            # API at http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py       # dashboard at http://localhost:8501
```

**Retrain from the raw data.** Download `datos_revision_sustainability.zip` from the [research repository](https://github.com/victorhugorondon-oss/renewable-information-consumption-forecasting-dk1), unzip it, then:

```bash
python -m dk1forecast.train --data path/to/00_MAESTRO_DK1.csv --mlflow
python scripts/make_demo_data.py --data path/to/00_MAESTRO_DK1.csv
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the runs at http://127.0.0.1:5000
```

**Run the API in Docker:**

```bash
docker build -t dk1-forecast-api .
docker run -p 8000:8000 dk1-forecast-api
```

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Service status and available models |
| `GET /model/info` | Training period, test metrics, leakage audit, available dates |
| `GET /forecast?delivery_date=2024-06-12&scenario=renewables` | Hourly forecast for one delivery day (`scenario` = `base` or `renewables`) |

Example response (shortened):

```json
{
  "zone": "DK1",
  "delivery_date": "2024-06-12",
  "scenario": "renewables",
  "n_hours": 24,
  "hours": [
    {"time_local": "2024-06-12 00:00", "time_utc": "2024-06-11 22:00", "forecast_mwh": 2130.7, "actual_mwh": 2103.2}
  ],
  "day_metrics": {"RMSE": 63.083, "MAE": 46.433, "MAPE": 1.79, "R2": 0.97}
}
```

## Project structure

```
├── api/main.py                 REST API (FastAPI)
├── app/streamlit_app.py        dashboard (Streamlit)
├── configs/config.yaml         issue times, splits and hyperparameters
├── data/                       2024 inputs used by the API, dashboard and tests
├── docs/                       images for this page
├── models/                     trained models and metadata.json
├── scripts/make_demo_data.py   builds data/ from the raw master file
├── src/dk1forecast/            the Python package
│   ├── data.py                 loading and cleaning
│   ├── features.py             features and leakage audit
│   ├── metrics.py              RMSE, MAE, MAPE, R²
│   ├── predict.py              Forecaster class used in production
│   ├── timeutils.py            time zones, issue times, daylight saving
│   └── train.py                training, evaluation and MLflow logging
├── tests/                      pytest suite
├── Dockerfile
└── .github/workflows/ci.yml    continuous integration
```

## Roadmap

* Live mode: pull the latest data from the Energi Data Service API every day at 13:00 and publish the next-day forecast.
* Scheduled retraining and data-drift monitoring.
* The hybrid ensemble (HYB_ALL) and the 1 to 48 h horizon models from the article.
* Bidding zone DK2.

## Author

**Victor Hugo Rondón Cordero** · PhD candidate, Universitat Politècnica de València · [Google Scholar](https://scholar.google.com/citations?user=vmvCPdUAAAAJ) · [ORCID](https://orcid.org/0000-0002-8647-5909)

Code released under the MIT license. Data: Energinet (Energi Data Service) and Open-Meteo, under their own terms.
