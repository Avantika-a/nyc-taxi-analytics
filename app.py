"""NYC Taxi dashboard: demand explorer, ML fare & ETA estimator, demand forecast monitor.

    python models.py        # trains models (needs data/raw from scripts/download_data.py)
    streamlit run app.py
"""
import json
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
MODELS, RES, PROC = ROOT / "models", ROOT / "results", ROOT / "data" / "processed"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#c2c2c2"
FONT = dict(family="Segoe UI, system-ui, sans-serif", color="#191919", size=13)
AIRPORTS = (1, 132, 138)
HOLIDAYS = {"2024-01-01", "2024-01-15", "2024-02-19"}
st.set_page_config(page_title="NYC Taxi Analytics", layout="wide")


def style(fig, h=340):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=80, b=10), title_y=0.97, font=FONT, plot_bgcolor="white",
                      paper_bgcolor="white", legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    fig.update_xaxes(showgrid=False, linecolor=GREY)
    fig.update_yaxes(gridcolor="#e7e7e7")
    return fig


@st.cache_resource
def con():
    c = duckdb.connect()
    c.execute(f"CREATE VIEW trips AS SELECT * FROM read_parquet('{(ROOT / 'data/raw').as_posix()}/yellow_tripdata_*.parquet') "
              "WHERE trip_distance > 0 AND trip_distance <= 100 AND fare_amount > 0 AND total_amount > 0 "
              "AND tpep_pickup_datetime >= '2024-01-01' AND tpep_pickup_datetime < '2024-04-01' "
              "AND date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) BETWEEN 60 AND 10800")
    c.execute(f"CREATE TABLE zones AS SELECT * FROM read_csv_auto('{(ROOT / 'data/raw/taxi_zone_lookup.csv').as_posix()}')")
    return c


@st.cache_resource
def models():
    m = {k: lgb.Booster(model_file=str(MODELS / f"{k}.txt"))
         for k in ["duration_lgbm", "duration_q10", "duration_q90", "fare_lgbm"]}
    adj = float((MODELS / "conformal_adjustment_min.txt").read_text()) if (MODELS / "conformal_adjustment_min.txt").exists() else 0.0
    return m, pd.read_parquet(MODELS / "pair_stats.parquet"), adj


@st.cache_data
def pair_distance():
    """Typical route distance per zone pair (Jan-Feb only), used to pre-fill the distance box."""
    return con().execute("""SELECT PULocationID, DOLocationID, round(median(trip_distance), 1) AS median_miles
                            FROM trips WHERE tpep_pickup_datetime < '2024-03-01' GROUP BY 1, 2""").df()


st.title("NYC Yellow Taxi Analytics — Q1 2024")
tab1, tab2, tab3, tab4 = st.tabs(["Demand explorer", "Fare & ETA estimator (ML)", "Demand forecast", "Model performance"])
zones = con().execute("SELECT LocationID, Borough, Zone FROM zones WHERE Borough NOT IN ('Unknown', 'N/A') ORDER BY Zone").df()
zone_label = {r.LocationID: f"{r.Zone} ({r.Borough})" for r in zones.itertuples()}

with tab1:
    c = st.columns([2, 2, 1])
    month = c[0].selectbox("Month", ["All Q1", "2024-01", "2024-02", "2024-03"])
    borough = c[1].selectbox("Pickup borough", ["All"] + sorted(zones.Borough.unique()))
    where = "TRUE"
    if month != "All Q1":
        where += f" AND strftime(tpep_pickup_datetime, '%Y-%m') = '{month}'"
    if borough != "All":
        where += f" AND PULocationID IN (SELECT LocationID FROM zones WHERE Borough = '{borough}')"
    k = con().execute(f"""SELECT count(*), sum(total_amount), median(date_diff('second', tpep_pickup_datetime,
                          tpep_dropoff_datetime)) / 60, avg(trip_distance),
                          100 * sum(tip_amount) FILTER (WHERE payment_type = 1) / sum(fare_amount) FILTER (WHERE payment_type = 1)
                          FROM trips WHERE {where}""").fetchone()
    m = st.columns(5)
    m[0].metric("Trips", f"{k[0]:,}")
    m[1].metric("Revenue", f"${k[1] / 1e6:,.1f}M")
    m[2].metric("Median trip", f"{k[2]:.1f} min")
    m[3].metric("Avg distance", f"{k[3]:.2f} mi")
    m[4].metric("Card tip rate", f"{k[4]:.1f}%")
    hm = con().execute(f"""SELECT isodow(tpep_pickup_datetime) AS d, hour(tpep_pickup_datetime) AS h, count(*) AS n
                           FROM trips WHERE {where} GROUP BY ALL""").df()
    grid = hm.pivot(index="d", columns="h", values="n").reindex(range(1, 8))
    fig = go.Figure(go.Heatmap(z=grid.values, x=list(grid.columns), y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                               colorscale=[[0, "#cce3fd"], [0.5, "#338ced"], [1, "#0e3d7e"]],
                               hovertemplate="%{y} %{x}:00 — %{z:,} trips<extra></extra>"))
    fig.update_layout(title="Trips by weekday and pickup hour", xaxis_title="Hour", yaxis_autorange="reversed")
    l, r = st.columns([3, 2])
    l.plotly_chart(style(fig, 360), width="stretch")
    top = con().execute(f"""SELECT z.Zone AS zone, count(*) AS trips FROM trips JOIN zones z ON z.LocationID = PULocationID
                            WHERE {where} GROUP BY 1 ORDER BY 2 DESC LIMIT 10""").df()
    fig = px.bar(top.iloc[::-1], x="trips", y="zone", orientation="h", title="Top pickup zones",
                 color_discrete_sequence=[BLUE], labels={"zone": "", "trips": "Trips"})
    r.plotly_chart(style(fig, 360), width="stretch")

with tab2:
    if not (MODELS / "duration_lgbm.txt").exists():
        st.error("Train the models first: python models.py")
        st.stop()
    mdl, pairs, adj = models()
    st.markdown("Pre-trip estimates from LightGBM models trained on Jan–Feb 2024 and tested on March 2024. "
                "The 80% range comes from quantile regression with conformal calibration.")
    ids = list(zone_label)
    c = st.columns(3)
    pu = c[0].selectbox("Pickup zone", ids, index=ids.index(161) if 161 in ids else 0, format_func=zone_label.get)
    do = c[1].selectbox("Dropoff zone", ids, index=ids.index(132) if 132 in ids else 1, format_func=zone_label.get)
    when = c[2].date_input("Date", pd.Timestamp("2024-03-15"))
    c = st.columns(3)
    hour = c[0].slider("Pickup hour", 0, 23, 17)
    pair = pairs[(pairs.PULocationID == pu) & (pairs.DOLocationID == do)]
    dist_row = pair_distance()
    dist_row = dist_row[(dist_row.PULocationID == pu) & (dist_row.DOLocationID == do)]
    default_dist = float(dist_row.median_miles.iloc[0]) if len(dist_row) else 3.0
    dist = c[1].number_input("Route distance (miles, from a maps app)", 0.1, 100.0, default_dist, 0.1)
    pax = c[2].selectbox("Passengers", [1, 2, 3, 4, 5, 6])
    ts = pd.Timestamp(when) + pd.Timedelta(hours=hour)
    row = pd.DataFrame([{
        "PULocationID": pu, "DOLocationID": do, "RatecodeID": 2 if 132 in (pu, do) and {pu, do} & {161, 162, 163, 164, 230} else 1,
        "VendorID": 2, "trip_distance": dist, "hour": hour, "dow": ts.dayofweek, "minute_of_day": hour * 60,
        "is_holiday": int(ts.strftime("%Y-%m-%d") in HOLIDAYS), "passenger_count": pax,
        "pu_airport": int(pu in AIRPORTS), "do_airport": int(do in AIRPORTS),
        "pair_median_duration": pair.pair_median_duration.iloc[0] if len(pair) else np.nan,
        "pair_median_fare": pair.pair_median_fare.iloc[0] if len(pair) else np.nan,
        "pair_trips": pair.pair_trips.iloc[0] if len(pair) else 0}])
    for col in ["PULocationID", "DOLocationID", "RatecodeID", "VendorID"]:
        row[col] = row[col].astype("category")
    eta = float(np.expm1(mdl["duration_lgbm"].predict(row)[0]))
    lo = max(float(mdl["duration_q10"].predict(row)[0]) - adj, 1)
    hi = float(mdl["duration_q90"].predict(row)[0]) + adj
    fare = float(mdl["fare_lgbm"].predict(row)[0])
    k = st.columns(3)
    k[0].metric("Estimated trip time", f"{eta:.0f} min")
    k[1].metric("80% range", f"{lo:.0f} – {hi:.0f} min")
    k[2].metric("Estimated meter fare", f"${fare:.2f}", help="Fare before tolls, tips and surcharges")
    if len(pair):
        st.caption(f"Historical median for this zone pair (Jan–Feb): {pair.pair_median_duration.iloc[0]:.0f} min, "
                   f"${pair.pair_median_fare.iloc[0]:.2f} over {int(pair.pair_trips.iloc[0]):,} trips.")
    else:
        st.caption("Rare zone pair: no historical trips, so the estimate relies on distance, time and zones alone.")

with tab3:
    f = PROC / "demand_forecast_test.parquet"
    if not f.exists():
        st.error("Train the models first: python models.py")
    else:
        fc = pd.read_parquet(f)
        names = fc.drop_duplicates("zone").sort_values("zone_name")
        choice = st.selectbox("Zone", ["All 50 zones"] + names.zone_name.tolist())
        d = fc if choice == "All 50 zones" else fc[fc.zone_name == choice]
        d = d.groupby("ts")[["pickups", "forecast", "lag_168"]].sum().reset_index()
        wape = (d.pickups - d.forecast).abs().sum() / d.pickups.sum() * 100
        wape_b = (d.pickups - d.lag_168).abs().sum() / d.pickups.sum() * 100
        k = st.columns(3)
        k[0].metric("Forecast WAPE", f"{wape:.1f}%")
        k[1].metric("Same-hour-last-week WAPE", f"{wape_b:.1f}%")
        k[2].metric("Error reduction", f"{(1 - wape / wape_b) * 100:.0f}%")
        fig = go.Figure()
        fig.add_scatter(x=d.ts, y=d.pickups, name="Actual", line_color=BLUE)
        fig.add_scatter(x=d.ts, y=d.forecast, name="Day-ahead forecast", line_color=ORANGE)
        fig.update_layout(title=f"Hourly pickups — {choice} (test period 18–31 Mar 2024)", hovermode="x unified")
        st.plotly_chart(style(fig, 400), width="stretch")

with tab4:
    p = RES / "model_metrics.json"
    if p.exists():
        mm = json.loads(p.read_text())
        rows = []
        for task in ["duration", "fare"]:
            for name, v in mm[task].items():
                if isinstance(v, dict) and "r2" in v:
                    rows.append({"task": task, "model": name, **v})
        st.subheader("Trip-level models (test: all March 2024 trips)")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.subheader("Prediction interval (target 80%)")
        st.json(mm["duration"].get("interval_80", {}))
        st.subheader("Demand forecasting (test: 18–31 March 2024)")
        dm = mm["demand"]
        st.dataframe(pd.DataFrame([{"model": k, **v} for k, v in dm.items()
                                   if isinstance(v, dict) and "wape_pct" in v]), hide_index=True, width="stretch")
        st.caption(f"Chosen on a separate validation window (4–17 March): {dm.get('chosen')}")
