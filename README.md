# Emergency Incident Demand Forecasting

Monthly forecasting and anomaly detection for emergency services, built on about 368,000 incident records (10-minute resolution, 2018 to 2024).

The project builds six monthly series (total injuries as a medical-demand proxy, plus incident counts for accidents, cardiac arrests, fires and other incidents). It holds out 2024 and compares four forecasters against a seasonal naive baseline, then flags unusual months from STL residuals.

![Medical demand forecasts](results/figures/forecast_medical_demand.png)

## Results (2024 hold-out, 12 months)

| Series | Seasonal naive MAE | ETS MAE | SARIMA MAE | Best | Gain vs baseline |
|---|---:|---:|---:|---|---:|
| Medical demand | 80.8 | **73.9** | 77.7 | ETS | 9% |
| Accident | 45.7 | **31.2** | 32.1 | ETS | 32% |
| Cardiac arrest | 27.5 | **24.5** | 25.6 | ETS | 11% |
| Fire | 24.0 | **14.6** | 21.1 | ETS | 39% |
| Other | 30.3 | 23.1 | **22.2** | SARIMA | 26% |

RMSE and MAPE for every model are in [`results/model_evaluation.csv`](results/model_evaluation.csv).

**Findings**
- Holt-Winters ETS (additive trend and seasonality) is the best model on 4 of 5 series and always beats the baseline. The untuned SARIMA(1,1,1)(1,1,1,12) is close but less consistent.
- ADF tests show medical demand and accidents are non-stationary (p = 0.83 and 0.26). Cardiac arrest, fire and other are stationary (p < 0.001).
- Most of the monthly "seasonality" is calendar length: February dips every year. Three of the 11 flagged anomalies are leap-year Februaries (2020 and 2024), where the extra day lifts the count above the usual February dip. Normalising to counts per day is the obvious next step.

![Accident anomalies](results/figures/anomalies_accident.png)

## Methods

1. **Aggregation:** 10-minute records are summed to monthly totals per series.
2. **EDA:** trend with 3- and 12-month moving averages, month-of-year boxplots, ACF/PACF, and resource availability by incident type.
3. **Diagnostics:** Augmented Dickey-Fuller test and robust STL decomposition (period 12).
4. **Forecasting:** train on 2018 to 2023, test on 2024. The models are seasonal naive, Holt-Winters ETS, SARIMA and Prophet. Prophet is optional and is skipped if not installed. Scored with MAE, RMSE and MAPE.
5. **Anomalies:** a month is flagged when its STL residual is more than 3 standard deviations from zero.

## Repository layout

```
data/emergency_incidents.csv.gz   incident records (gzip, read directly by pandas)
src/forecast.py                   full pipeline: load, aggregate, test, forecast, detect, save
notebooks/                        walkthrough notebook with plots and commentary
results/                          CSV tables and figures written by src/forecast.py
```

## Run it

```bash
pip install -r requirements.txt
python src/forecast.py            # writes results/ in about a minute
jupyter notebook notebooks/emergency_demand_forecasting.ipynb
```

## Dataset

The records are synthetic. Each row is one incident with severity, type, region, traffic, weather, ambulance, drone and specialist availability, response time, hospital capacity, distance and number of injuries.

## Limitations and next steps

- A single 12-month hold-out is a small test. Rolling-origin cross-validation would give more stable error estimates.
- SARIMA orders are fixed, not searched per series.
- Weather, traffic and hospital capacity are in the data but not yet used as exogenous regressors (SARIMAX).
