"""Dashboard: day-ahead electricity consumption forecast for Western Denmark (DK1).

Run locally:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from dk1forecast.data import load_clean  # noqa: E402
from dk1forecast.metrics import metrics  # noqa: E402
from dk1forecast.predict import Forecaster  # noqa: E402

ARTICLE = "https://doi.org/10.3390/su182312433"
REPO = "https://github.com/victorhugorondon-oss/dk1-load-forecast-mlops"
RESEARCH_REPO = "https://github.com/victorhugorondon-oss/renewable-information-consumption-forecasting-dk1"

st.set_page_config(page_title="DK1 day-ahead load forecast", page_icon="⚡", layout="wide")


@st.cache_resource
def get_forecaster() -> Forecaster:
    f = Forecaster(ROOT / "models")
    f.set_data(load_clean(ROOT / "data" / "dk1_inputs_2024.parquet"))
    return f


@st.cache_data
def daily_errors(scenario: str) -> pd.DataFrame:
    f = get_forecaster()
    rows = []
    for d in f.test_dates():
        out = f.forecast(d, scenario)
        rows.append({"date": d, "RMSE": metrics(out["actual_mwh"], out["forecast_mwh"])["RMSE"]})
    return pd.DataFrame(rows)


f = get_forecaster()
meta = f.metadata
dates = f.test_dates()
labels = {name: s["label"] for name, s in meta["scenarios"].items()}

st.title("⚡ Day-ahead electricity consumption forecast · Western Denmark (DK1)")
st.caption(
    "Production version of the XGBoost models in "
    f"[Rondón Cordero, Montuori & Alcázar-Ortega (2026), *Sustainability* 18(23), 12433]({ARTICLE}). "
    "Replays the 2024 out-of-sample year: for each delivery day the model only uses information "
    "available at the moment the forecast is issued."
)

with st.sidebar:
    st.header("Forecast settings")
    day = st.date_input("Delivery day (local time)", value=pd.Timestamp("2024-06-12").date(),
                        min_value=dates[0].date(), max_value=dates[-1].date())
    scenario = st.radio("Model", list(labels), format_func=lambda s: labels[s])
    compare = st.checkbox("Show the other model too", value=True)
    st.divider()
    st.markdown(f"[📄 Article]({ARTICLE})  \n[💻 This project]({REPO})  \n[🔬 Research code]({RESEARCH_REPO})")

if pd.Timestamp(day) not in set(dates):
    st.warning(f"No complete inputs for {day}. Pick another day between {dates[0].date()} and {dates[-1].date()}.")
    st.stop()

out = f.forecast(day, scenario)
m = metrics(out["actual_mwh"], out["forecast_mwh"])
other = [s for s in labels if s != scenario][0]
out_other = f.forecast(day, other)
m_other = metrics(out_other["actual_mwh"], out_other["forecast_mwh"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("RMSE this day (MWh)", f"{m['RMSE']:.0f}", f"{m['RMSE'] - m_other['RMSE']:+.0f} vs other model",
          delta_color="inverse")
c2.metric("MAE this day (MWh)", f"{m['MAE']:.0f}")
c3.metric("MAPE this day", f"{m['MAPE']:.1f}%")
c4.metric("Peak forecast (MWh)", f"{out['forecast_mwh'].max():.0f}",
          f"at {out.loc[out['forecast_mwh'].idxmax(), 'time_local']:%H:%M}", delta_color="off")

fig = go.Figure()
fig.add_scatter(x=out["time_local"], y=out["actual_mwh"], name="Actual", mode="lines+markers",
                line=dict(color="#222222", width=2))
fig.add_scatter(x=out["time_local"], y=out["forecast_mwh"], name=labels[scenario], mode="lines",
                line=dict(color="#1f77b4", width=3))
if compare:
    fig.add_scatter(x=out_other["time_local"], y=out_other["forecast_mwh"], name=labels[other], mode="lines",
                    line=dict(color="#ff7f0e", width=2, dash="dash"))
fig.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                  yaxis_title="Consumption (MWh/h)", xaxis_title="Local time (Europe/Copenhagen)",
                  legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, use_container_width=True)

st.subheader("Test-year performance (2024, out of sample)")
rows = [{"Model": s["label"], "Features": len(s["features"]), **{k: round(v, 2) for k, v in s["test_metrics"].items()}}
        for s in meta["scenarios"].values()]
rows += [{"Model": f"Naive: {name.replace('_', ' ')}", "Features": 1, **{k: round(v, 2) for k, v in b.items()}}
         for name, b in meta["benchmarks_test"].items()]
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

err = daily_errors(scenario)
fig2 = go.Figure(go.Scatter(x=err["date"], y=err["RMSE"], mode="lines", line=dict(color="#1f77b4")))
fig2.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), title=f"Daily RMSE · {labels[scenario]}",
                   yaxis_title="MWh")
st.plotly_chart(fig2, use_container_width=True)

with st.expander("Model card"):
    st.markdown(f"""
- **Target:** hourly gross consumption minus behind-the-meter self-consumption (Energinet settlement data).
- **Algorithm:** XGBoost, {meta['xgb_params']['n_estimators']} trees, depth {meta['xgb_params']['max_depth']},
  learning rate {meta['xgb_params']['learning_rate']}.
- **Training:** {meta['train_period'][0][:10]} to {meta['train_period'][1][:10]} ({meta['n_train']:,} hours).
  **Test:** {meta['test_period'][0][:10]} to {meta['test_period'][1][:10]} ({meta['n_test']:,} hours).
- **Base model (issued 13:00 on the day before):** calendar, consumption lags of at least 48 h,
  day-ahead price (published 12:45) and the archived GFS temperature forecast.
- **Renewables model (issued 18:30):** adds Energinet's day-ahead wind and solar forecasts (published 18:00).
- **Information-constraint audit at training time:** {'all checks passed' if all(meta['audit'].values()) else 'FAILED'}.
- **Limitations:** replays historical data; the live connection to Energi Data Service is on the roadmap.
  Numbers differ slightly from the article because the gap-filling step with a second weather model is not included.
""")
