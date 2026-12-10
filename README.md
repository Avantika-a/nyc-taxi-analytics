# NYC Taxi Analytics: DuckDB SQL + Machine Learning

An end-to-end analysis of **9.55 million** NYC yellow-taxi trips (Q1 2024), in three parts:

1. **SQL analytics.** DuckDB queries the raw Parquet files directly, with no database server.
2. **Predictive models.** These estimate trip duration and fare before the trip starts, and give a day-ahead pickup forecast for each zone.
3. **An interactive Streamlit dashboard** with a demand explorer, a live fare and ETA estimator, and a forecast monitor.

All model scores below come from **March 2024**, a month the models never saw during training.

![Dashboard: fare & ETA estimator](images/dashboard_estimator.jpg)

## Results at a glance

| Model | Test set | Metric | Model | Best baseline |
|---|---|---|---|---|
| Trip duration (pre-trip ETA) | 3.43M March trips | R² | **0.841** | 0.630 (zone-pair median) |
| | | MAE | **2.90 min** | 4.55 min |
| Fare | 3.43M March trips | R² | **0.958** | 0.898 (linear on distance) |
| | | MAE | **$1.76** | $2.99 |
| Day-ahead pickups, 50 busiest zones (hourly) | 16,800 zone-hours, 18–31 Mar | R² | **0.936** | 0.933 (4-week same-hour mean) |
| | | WAPE | **15.6%** | 16.0% |
| Same forecast, city total per hour | 336 hours | R² | **0.970** | n/a |
| | | WAPE | **6.5%** | n/a |

The duration model also gives an **80% prediction interval**. It is built with quantile regression plus split-conformal calibration (CQR, Romano et al. 2019) and has a median width of 6.7 minutes. On March it covers **77.8%** of trips, slightly below the 80% target. The calibration week was in February, so the gap shows the distribution shifting between months.

![Predicted vs actual](images/model_pred_vs_actual.png)

### How the evaluation avoids leakage
- **Temporal split.** The models train on January–February (a 3M-trip sample) and are tested on every trip in March. There is no random shuffling across time.
- **Only pre-trip features.** These are pickup and dropoff zone, time, weekday, holiday, passengers, vendor, rate code, airport flags, and route distance. Route distance stands in for the estimate a maps or routing engine gives before the trip, as ride-hailing ETA systems do.
  - Ablation with no distance at all: R² is still **0.787** (MAE 3.57 min).
- **Training-only encodings.** Zone-pair median durations and fares are computed from training rows only.
- **Day-ahead demand features.** The forecast uses only lags of 24 hours or more.
  - The model form was picked on a separate validation window (4–17 March) before the final test (18–31 March).
  - The pick was a 50/50 blend of LightGBM and the 4-week same-hour mean.
  - A seasonal average is a hard baseline for city taxi demand, and the blend only edges past it. Against the usual "same hour last week" baseline, it cuts error by 15% (WAPE 15.6% vs 18.4%).

### What drives trip time
Route distance accounts for 69% of the duration model's split gain. The zone-pair historical median accounts for 18%, and time of day for 4%. Errors are smallest at 02:00 (MAE 1.8 min) and largest at 15:00 (3.7 min), when traffic is least predictable.

![Feature importance](images/duration_feature_importance.png)
![Demand forecast](images/demand_forecast.png)

## SQL findings (Q1 2024)

- **Data quality.** 377,165 of 9,554,778 raw rows (3.9%) failed a cleaning rule (a row can fail more than one):
  - non-positive or >100-mile distances: 216,016
  - non-positive fares: 139,596
  - trips under 1 minute or over 3 hours: 115,627
  - pickups outside Q1: 21

  That leaves **9,177,613 clean trips**.
- **Headline.** $252.1M gross revenue, $27.47 average ticket, 12.2-minute median trip.
- **Peak demand** is weekday evenings. The busiest hour of the week is **Thursday 18:00**.
- **Congestion.** Median speed is **16.2 mph at 05:00** and falls to **8.3 mph at 14:00**.
- **Airports.** JFK, LaGuardia and Newark trips are **9.5% of trips but 26.9% of revenue**. A JFK trip averages $83.47.
- **Tipping.** 78% of trips are paid by card, and card riders tip **22.6% of the fare**. Cash tips are not recorded.
- **Manhattan.** 85% of trips start and end in Manhattan. Midtown Center is the busiest pickup zone (4.8% of trips).

![Demand heatmap](images/demand_heatmap.png)
![Speed by hour](images/speed_by_hour.png)

## Dashboard

```bash
streamlit run app.py
```
The dashboard has four tabs:
- **Demand explorer:** KPIs, a weekday × hour heatmap and top zones, filterable by month and borough.
- **Fare & ETA estimator:** pick zones, time and distance to get an ETA, an 80% range and a fare.
- **Demand forecast:** forecast vs actual for any of the 50 zones.
- **Model performance:** every metric in this README.

![Demand forecast tab](images/dashboard_forecast.jpg)

## Project structure

```
sql/00_clean_trips.sql   cleaned table over the Parquet files + zone lookup (rule flags kept for auditing)
sql/queries.sql          analysis queries, each tagged "-- name: <id>"
analysis.py              runs the SQL, writes results/*.csv and images/*.png
models.py                duration / fare / interval / demand models with baselines and ablations
app.py                   Streamlit dashboard
results/model_metrics.json   every number in the table above
```

## Run it

```bash
pip install -r requirements.txt
python scripts/download_data.py   # ~160 MB: Jan-Mar 2024 trips + zone lookup
python analysis.py                # SQL analysis (~10 s)
python models.py                  # trains all models (~10 min on a laptop)
streamlit run app.py
```

## Limitations
- Route distance in the ETA model is the distance actually driven. In production it would come from a routing engine, so real-world error would be a little higher. The no-distance ablation (R² 0.787) gives the lower bound.
- The interval undercovers slightly (77.8% vs 80%). Recalibrating weekly on the most recent week would fix this.
- The meter fare excludes tolls, tips and surcharges.

## Data
[NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page): Yellow Taxi, January–March 2024, plus the taxi zone lookup. Raw files and trained models are not committed (see `.gitignore`).

**Tools:** DuckDB, SQL, Python, pandas, LightGBM, scikit-learn, Plotly, Streamlit, matplotlib
