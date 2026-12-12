"""Monthly demand forecasting and anomaly detection for emergency incidents.

Run from the repo root:
    python src/forecast.py

It builds one monthly series for total medical demand (injuries) and one per
incident type, holds out the last 12 months, compares four forecasters
(seasonal naive, Holt-Winters ETS, SARIMA and, if installed, Prophet), flags
anomalies from STL residuals, and writes tables and figures to results/.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "emergency_incidents.csv.gz"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

SEASON = 12          # monthly data, yearly seasonality
TEST_MONTHS = 12     # hold out the final year
ANOMALY_Z = 3.0      # flag residuals beyond 3 standard deviations


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_incidents(path: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Timestamp"])
    return df.dropna(subset=["Timestamp"])


def build_monthly_series(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Total injuries per month plus incident counts per month for each type."""
    month = df["Timestamp"].dt.to_period("M").dt.to_timestamp()
    series = {"Medical Demand": df.groupby(month)["Number_of_Injuries"].sum()}
    for itype in sorted(df["Incident_Type"].unique()):
        mask = df["Incident_Type"] == itype
        series[itype] = df[mask].groupby(month[mask]).size()
    return {name: s.asfreq("MS").fillna(0).astype(float) for name, s in series.items()}


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------
def adf_test(s: pd.Series) -> dict:
    stat, pval, lags, nobs, crit, _ = adfuller(s, autolag="AIC", result_object=False)
    return {"ADF": round(stat, 3), "p_value": round(pval, 4), "lags": lags,
            "stationary_5pct": pval <= 0.05}


# --------------------------------------------------------------------------
# Forecasters
# --------------------------------------------------------------------------
def seasonal_naive(train: pd.Series, horizon: int, index: pd.DatetimeIndex) -> pd.Series:
    """Each month takes the value of the same month one year earlier."""
    last_year = train.iloc[-SEASON:].to_numpy()
    return pd.Series([last_year[i % SEASON] for i in range(horizon)], index=index)


def ets(train: pd.Series, horizon: int, index: pd.DatetimeIndex) -> pd.Series:
    fit = ExponentialSmoothing(train, trend="add", seasonal="add",
                               seasonal_periods=SEASON).fit(optimized=True)
    return pd.Series(fit.forecast(horizon).to_numpy(), index=index)


def sarima(train: pd.Series, horizon: int, index: pd.DatetimeIndex) -> pd.Series:
    fit = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, SEASON),
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    return pd.Series(fit.get_forecast(horizon).predicted_mean.to_numpy(), index=index)


def prophet(train: pd.Series, horizon: int, index: pd.DatetimeIndex) -> pd.Series:
    from prophet import Prophet  # optional dependency

    model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    model.fit(pd.DataFrame({"ds": train.index, "y": train.to_numpy()}))
    pred = model.predict(pd.DataFrame({"ds": index}))
    return pd.Series(pred["yhat"].to_numpy(), index=index)


MODELS = {"Seasonal Naive": seasonal_naive, "ETS": ets, "SARIMA": sarima, "Prophet": prophet}


def metrics(actual: pd.Series, pred: pd.Series) -> dict:
    return {
        "MAE": mean_absolute_error(actual, pred),
        "RMSE": float(np.sqrt(mean_squared_error(actual, pred))),
        "MAPE_%": float(np.mean(np.abs((actual - pred) / actual.replace(0, np.nan))) * 100),
    }


def evaluate_series(s: pd.Series, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every model on all but the last TEST_MONTHS and score the hold-out."""
    train, test = s.iloc[:-TEST_MONTHS], s.iloc[-TEST_MONTHS:]
    preds = pd.DataFrame({"Actual": test})
    rows = []
    for model_name, fn in MODELS.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred = fn(train, len(test), test.index)
        except ImportError:
            continue  # Prophet not installed
        preds[model_name] = pred
        rows.append({"Series": name, "Model": model_name, **metrics(test, pred)})
    return pd.DataFrame(rows), preds


# --------------------------------------------------------------------------
# Anomalies
# --------------------------------------------------------------------------
def stl_anomalies(s: pd.Series) -> tuple[pd.Series, pd.Series, float]:
    resid = STL(s, period=SEASON, robust=True).fit().resid
    threshold = ANOMALY_Z * resid.std()
    return resid, resid[resid.abs() > threshold], threshold


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def plot_forecasts(s: pd.Series, preds: pd.DataFrame, name: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(s.index, s, color="0.6", lw=1, label="Observed")
    for col in preds.columns.drop("Actual"):
        ax.plot(preds.index, preds[col], "--", lw=1.4, label=col)
    ax.axvline(preds.index[0], color="k", lw=0.8, ls=":")
    ax.set_title(f"{name}: 12-month hold-out forecasts")
    ax.set_ylabel("Monthly count"); ax.grid(ls=":"); ax.legend(ncol=5, fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def plot_anomalies(s: pd.Series, anomalies: pd.Series, name: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(s.index, s, lw=1.2, label="Series")
    if len(anomalies):
        ax.scatter(anomalies.index, s.loc[anomalies.index], s=60, facecolors="none",
                   edgecolors="red", lw=1.5, zorder=5, label="Anomaly")
    ax.set_title(f"{name}: STL residual anomalies (|resid| > {ANOMALY_Z:g} sd)")
    ax.grid(ls=":"); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    plt.switch_backend("Agg")  # write files only, no windows
    FIGURES.mkdir(parents=True, exist_ok=True)
    series = build_monthly_series(load_incidents())

    adf_rows, eval_frames, pred_frames, anomaly_rows = [], [], [], []
    for name, s in series.items():
        adf_rows.append({"Series": name, **adf_test(s)})
        scores, preds = evaluate_series(s, name)
        eval_frames.append(scores)
        pred_frames.append(preds.assign(Series=name).rename_axis("Month").reset_index())

        resid, anomalies, _ = stl_anomalies(s)
        anomaly_rows += [{"Series": name, "Month": m.date(), "Residual": round(r, 1)}
                         for m, r in anomalies.items()]

        slug = name.lower().replace(" ", "_")
        plot_forecasts(s, preds, name, FIGURES / f"forecast_{slug}.png")
        plot_anomalies(s, anomalies, name, FIGURES / f"anomalies_{slug}.png")

    evaluation = pd.concat(eval_frames, ignore_index=True).round(2)
    best = evaluation.sort_values(["Series", "MAE", "RMSE"]).groupby("Series").head(1)

    pd.DataFrame(adf_rows).to_csv(RESULTS / "stationarity_adf.csv", index=False)
    evaluation.to_csv(RESULTS / "model_evaluation.csv", index=False)
    best.to_csv(RESULTS / "best_model_per_series.csv", index=False)
    pd.concat(pred_frames, ignore_index=True).round({c: 1 for c in MODELS}).to_csv(RESULTS / "holdout_predictions.csv", index=False)
    pd.DataFrame(anomaly_rows).to_csv(RESULTS / "anomalies.csv", index=False)

    print(evaluation.to_string(index=False))
    print("\nBest model per series:\n", best.to_string(index=False))


if __name__ == "__main__":
    main()
