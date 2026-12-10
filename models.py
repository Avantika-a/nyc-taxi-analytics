"""Predictive models on NYC yellow taxi data, evaluated on unseen future data.

1. Trip duration (pre-trip ETA) - LightGBM on log(duration) + quantile models for an 80% interval
2. Fare amount (pre-trip quote) - LightGBM
3. Day-ahead hourly pickup demand for the 50 busiest zones - LightGBM with seasonal lags

Validation design (no leakage):
  * Temporal split: train on January-February 2024, test on all of March 2024.
  * Only features known before the trip starts. Route distance is treated as known from a routing
    engine (as in ride-hailing ETA systems); an ablation without distance is also reported.
  * Target encodings (zone-pair medians) are computed from training rows only.
  * Demand features use lags of >= 24 hours, so every forecast is genuinely made a day ahead.

Run after analysis.py has built nothing persistent - this script rebuilds the cleaned table itself.
"""
import json
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score

from src.viz_style import plt, SERIES, INK_2, MUTED, finish

ROOT = Path(__file__).parent
MODELS, RES, IMG, PROC = ROOT / "models", ROOT / "results", ROOT / "images", ROOT / "data" / "processed"
for p in (MODELS, RES, IMG, PROC):
    p.mkdir(parents=True, exist_ok=True)

SPLIT = "2024-03-01"
HOLIDAYS = ["2024-01-01", "2024-01-15", "2024-02-19"]
AIRPORTS = (1, 132, 138)
SEED = 42
CAT = ["PULocationID", "DOLocationID", "RatecodeID", "VendorID"]
BASE_FEATURES = CAT + ["trip_distance", "hour", "dow", "minute_of_day", "is_holiday", "passenger_count",
                       "pu_airport", "do_airport", "pair_median_duration", "pair_median_fare", "pair_trips"]


def load(con):
    con.execute((ROOT / "sql" / "00_clean_trips.sql").read_text(encoding="utf-8-sig"))
    cols = """tpep_pickup_datetime AS pickup, PULocationID, DOLocationID, RatecodeID, VendorID,
              coalesce(passenger_count, 1) AS passenger_count, trip_distance, duration_min, fare_amount"""
    t0 = time.perf_counter()
    train = con.execute(f"""SELECT * FROM (SELECT {cols} FROM trips WHERE tpep_pickup_datetime < '{SPLIT}'
                            AND fare_amount < 300) USING SAMPLE 3000000 ROWS (reservoir, {SEED})""").df()
    test = con.execute(f"""SELECT {cols} FROM trips WHERE tpep_pickup_datetime >= '{SPLIT}'
                           AND fare_amount < 300""").df()
    print(f"loaded train {len(train):,} (sampled from Jan-Feb), test {len(test):,} (all of March) "
          f"in {time.perf_counter() - t0:.0f}s")
    return train, test


def add_features(df, pair_stats):
    df = df.copy()
    ts = pd.to_datetime(df["pickup"])
    df["hour"] = ts.dt.hour
    df["dow"] = ts.dt.dayofweek
    df["minute_of_day"] = ts.dt.hour * 60 + ts.dt.minute
    df["is_holiday"] = ts.dt.strftime("%Y-%m-%d").isin(HOLIDAYS).astype(int)
    df["pu_airport"] = df["PULocationID"].isin(AIRPORTS).astype(int)
    df["do_airport"] = df["DOLocationID"].isin(AIRPORTS).astype(int)
    df = df.merge(pair_stats, on=["PULocationID", "DOLocationID"], how="left")
    df["pair_trips"] = df["pair_trips"].fillna(0)
    for c in CAT:
        df[c] = df[c].fillna(-1).astype(int).astype("category")
    return df


def pair_statistics(train):
    g = train.groupby(["PULocationID", "DOLocationID"])
    s = g.agg(pair_median_duration=("duration_min", "median"), pair_median_fare=("fare_amount", "median"),
              pair_trips=("duration_min", "size")).reset_index()
    return s[s["pair_trips"] >= 5]   # too few trips -> left missing, LightGBM handles NaN


def align_categories(train, test):
    for c in CAT:
        cats = train[c].cat.categories
        test[c] = pd.Categorical(test[c].astype(int), categories=cats)
    return test


def fit(X, y, objective="regression", alpha=None, rounds=600):
    params = dict(objective=objective, learning_rate=0.08, num_leaves=127, min_data_in_leaf=200,
                  feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, cat_smooth=20,
                  seed=SEED, verbose=-1, num_threads=0)
    if alpha is not None:
        params["alpha"] = alpha
    return lgb.train(params, lgb.Dataset(X, y, categorical_feature=CAT), num_boost_round=rounds)


def regression_report(y, pred):
    return {"r2": round(r2_score(y, pred), 4), "mae": round(mean_absolute_error(y, pred), 3),
            "median_ae": round(median_absolute_error(y, pred), 3),
            "mape_pct": round(float(np.mean(np.abs(pred - y) / np.maximum(y, 1)) * 100), 2)}


def trip_models(train, test, metrics):
    pairs = pair_statistics(train)
    pairs.to_parquet(MODELS / "pair_stats.parquet", index=False)
    tr, te = add_features(train, pairs), add_features(test, pairs)
    te = align_categories(tr, te)
    X, Xt = tr[BASE_FEATURES], te[BASE_FEATURES]

    # ---- Duration ----
    t0 = time.perf_counter()
    dur = fit(X, np.log1p(tr["duration_min"]))
    p_dur = np.expm1(dur.predict(Xt))
    # Baseline 1: distance / median speed for that pickup hour (learned on train)
    speed = (tr["trip_distance"] / (tr["duration_min"] / 60)).groupby(tr["hour"]).median()
    p_base = te["trip_distance"] / te["hour"].map(speed).astype(float) * 60
    # Baseline 2: zone-pair median duration (falls back to baseline 1)
    p_pair = te["pair_median_duration"].fillna(p_base)
    metrics["duration"] = {"model": regression_report(te["duration_min"], p_dur),
                           "baseline_speed_by_hour": regression_report(te["duration_min"], p_base),
                           "baseline_zone_pair_median": regression_report(te["duration_min"], p_pair),
                           "train_seconds": round(time.perf_counter() - t0)}
    dur.save_model(MODELS / "duration_lgbm.txt")

    # 80% prediction interval: quantile regression (P10, P90), then split-conformal calibration (CQR,
    # Romano et al. 2019). Quantile models are fit before 22 Feb; 22-29 Feb is the calibration week.
    cal_mask = pd.to_datetime(tr["pickup"]) >= "2024-02-22"
    q, qc = {}, {}
    for a in (0.1, 0.9):
        m = fit(X[~cal_mask], tr.loc[~cal_mask, "duration_min"], objective="quantile", alpha=a, rounds=300)
        m.save_model(MODELS / f"duration_q{int(a * 100)}.txt")
        q[a], qc[a] = m.predict(Xt), m.predict(X[cal_mask])
    y_cal = tr.loc[cal_mask, "duration_min"].to_numpy()
    scores = np.maximum(qc[0.1] - y_cal, y_cal - qc[0.9])          # conformity score
    n_cal = len(scores)
    adj = float(np.quantile(scores, min(1, np.ceil((n_cal + 1) * 0.8) / n_cal)))
    (MODELS / "conformal_adjustment_min.txt").write_text(f"{adj:.4f}")
    y = te["duration_min"]
    raw_in = (y >= q[0.1]) & (y <= q[0.9])
    lo, hi = np.maximum(q[0.1] - adj, 0), q[0.9] + adj
    cqr_in = (y >= lo) & (y <= hi)
    metrics["duration"]["interval_80"] = {
        "quantile_regression": {"coverage_pct": round(raw_in.mean() * 100, 1),
                                "median_width_min": round(float(np.median(q[0.9] - q[0.1])), 1)},
        "conformalized": {"coverage_pct": round(cqr_in.mean() * 100, 1),
                          "median_width_min": round(float(np.median(hi - lo)), 1),
                          "adjustment_min": round(adj, 3), "calibration_rows": n_cal}}

    # Ablation: no route distance (zones + time only)
    feats_nd = [f for f in BASE_FEATURES if f != "trip_distance"]
    m_nd = lgb.train(dict(objective="regression", learning_rate=0.08, num_leaves=127, min_data_in_leaf=200,
                          seed=SEED, verbose=-1), lgb.Dataset(tr[feats_nd], np.log1p(tr["duration_min"]),
                                                              categorical_feature=CAT), 400)
    metrics["duration"]["ablation_without_distance"] = regression_report(
        te["duration_min"], np.expm1(m_nd.predict(te[feats_nd])))

    # ---- Fare ----
    fare = fit(X, tr["fare_amount"])
    p_fare = fare.predict(Xt)
    lin = LinearRegression().fit(tr[["trip_distance"]], tr["fare_amount"])
    metrics["fare"] = {"model": regression_report(te["fare_amount"], p_fare),
                       "baseline_linear_on_distance": regression_report(
                           te["fare_amount"], lin.predict(te[["trip_distance"]]))}
    fare.save_model(MODELS / "fare_lgbm.txt")

    # ---- Error analysis + charts ----
    te = te.assign(pred_duration=p_dur, pred_fare=p_fare)
    err = te.assign(abs_err=(te.pred_duration - te.duration_min).abs(),
                    ape=(te.pred_duration - te.duration_min).abs() / te.duration_min * 100)
    by_hour = err.groupby("hour").agg(mae_min=("abs_err", "mean"), mape_pct=("ape", "mean"),
                                      trips=("abs_err", "size")).round(2).reset_index()
    by_hour.to_csv(RES / "duration_error_by_hour.csv", index=False)
    imp = pd.DataFrame({"feature": BASE_FEATURES, "gain": dur.feature_importance("gain")})
    imp["gain_pct"] = 100 * imp["gain"] / imp["gain"].sum()
    imp.sort_values("gain_pct", ascending=False).to_csv(RES / "duration_feature_importance.csv", index=False)
    charts_trip(te, imp, metrics)


def charts_trip(te, imp, metrics):
    s = te.sample(20000, random_state=SEED)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, (y, p, name, unit, lim) in zip(axes, [("duration_min", "pred_duration", "Trip duration", "min", 90),
                                                  ("fare_amount", "pred_fare", "Fare", "$", 100)]):
        ax.scatter(s[y], s[p], s=3, alpha=0.25, color=SERIES[0], linewidths=0)
        ax.plot([0, lim], [0, lim], color=MUTED, linewidth=1, linestyle="--")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        key = "duration" if y == "duration_min" else "fare"
        m = metrics[key]["model"]
        ax.set_title(f"{name}: R² {m['r2']:.3f}, MAE {m['mae']:.2f} {unit}", fontsize=11)
        ax.set_xlabel(f"Actual ({unit})")
        ax.set_ylabel(f"Predicted ({unit})")
        ax.grid(axis="x", visible=True)
    fig.suptitle("Predicted vs actual on March 2024 (unseen month)", x=0.01, ha="left", fontweight="bold", fontsize=12)
    finish(fig, IMG / "model_pred_vs_actual.png", "Random 20,000 of the test trips shown. Dashed line = perfect prediction.")

    top = imp.sort_values("gain_pct").tail(10)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(top["feature"], top["gain_pct"], color=SERIES[0], height=0.6)
    for y, v in enumerate(top["gain_pct"]):
        ax.text(v, y, f" {v:.1f}%", va="center", fontsize=9, color=INK_2)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Share of total split gain (%)")
    ax.set_title("What drives the duration model (top 10 features)")
    finish(fig, IMG / "duration_feature_importance.png")


# ---------------------------------------------------------------- demand forecasting
def demand_model(con, metrics):
    grid = con.execute("""
        WITH top AS (SELECT PULocationID FROM trips WHERE tpep_pickup_datetime < '2024-03-01'
                     GROUP BY 1 ORDER BY count(*) DESC LIMIT 50),
        hours AS (SELECT unnest(generate_series(TIMESTAMP '2024-01-01', TIMESTAMP '2024-03-31 23:00:00',
                                                INTERVAL 1 HOUR)) AS ts),
        counts AS (SELECT PULocationID, date_trunc('hour', tpep_pickup_datetime) AS ts, count(*) AS pickups
                   FROM trips WHERE PULocationID IN (SELECT * FROM top) GROUP BY 1, 2)
        SELECT t.PULocationID AS zone, h.ts, coalesce(c.pickups, 0) AS pickups
        FROM top t CROSS JOIN hours h
        LEFT JOIN counts c ON c.PULocationID = t.PULocationID AND c.ts = h.ts
        ORDER BY zone, ts""").df()
    g = grid.groupby("zone")["pickups"]
    for L in (24, 48, 168, 192, 336, 504, 672):
        grid[f"lag_{L}"] = g.shift(L)
    grid["same_hour_4wk_mean"] = grid[["lag_168", "lag_336", "lag_504", "lag_672"]].mean(axis=1)
    # exponentially weighted same-hour history: recent weeks count more
    grid["same_hour_ewm"] = (0.4 * grid.lag_168 + 0.3 * grid.lag_336 + 0.2 * grid.lag_504 + 0.1 * grid.lag_672)
    grid["roll24_mean_lag24"] = g.transform(lambda s: s.shift(24).rolling(24).mean())
    grid["roll24_mean_lag192"] = g.transform(lambda s: s.shift(192).rolling(24).mean())
    # Is this zone running hotter or colder than usual? (yesterday vs the same day a week earlier)
    grid["zone_trend"] = (grid.roll24_mean_lag24 + 1) / (grid.roll24_mean_lag192 + 1)
    city = grid.groupby("ts")[["roll24_mean_lag24", "roll24_mean_lag192"]].transform("sum")
    grid["city_trend"] = (city.roll24_mean_lag24 + 1) / (city.roll24_mean_lag192 + 1)
    grid["trend_adjusted_ewm"] = grid.same_hour_ewm * grid.zone_trend
    grid["hour"] = grid["ts"].dt.hour
    grid["dow"] = grid["ts"].dt.dayofweek
    grid["is_holiday"] = grid["ts"].dt.strftime("%Y-%m-%d").isin(HOLIDAYS).astype(int)
    grid["zone_cat"] = grid["zone"].astype("category")
    grid = grid.dropna(subset=["lag_672"])          # need four weeks of history

    base_feats = ["zone_cat", "hour", "dow", "is_holiday", "lag_24", "lag_48", "lag_168", "lag_336",
                  "same_hour_4wk_mean", "roll24_mean_lag24"]
    rich_feats = base_feats + ["same_hour_ewm", "zone_trend", "city_trend", "trend_adjusted_ewm",
                               "lag_192", "lag_504", "lag_672"]
    tweedie = dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.05, num_leaves=63,
                   min_data_in_leaf=50, seed=SEED, verbose=-1)
    candidates = {
        "base features, tweedie": (base_feats, tweedie, 800, False),
        "rich features, tweedie": (rich_feats, tweedie, 800, False),
        "rich features, poisson slow": (rich_feats, dict(tweedie, objective="poisson", learning_rate=0.03), 1500, False),
        "rich features, residual on EWM": (rich_feats, dict(objective="regression_l1", learning_rate=0.05,
                                                            num_leaves=63, min_data_in_leaf=50, seed=SEED, verbose=-1), 800, True),
    }

    candidates["ensemble: 0.5 x base model + 0.5 x 4-week mean"] = "ensemble"

    def train_predict(cfg, tr, ev):
        if cfg == "ensemble":
            m, p = train_predict(candidates["base features, tweedie"], tr, ev)
            return m, 0.5 * p + 0.5 * ev["same_hour_4wk_mean"].to_numpy()
        feats, params, rounds, residual = cfg
        y = tr["pickups"] - tr["trend_adjusted_ewm"] if residual else tr["pickups"]
        m = lgb.train(params, lgb.Dataset(tr[feats], y, categorical_feature=["zone_cat"]), rounds)
        p = m.predict(ev[feats]) + (ev["trend_adjusted_ewm"].to_numpy() if residual else 0)
        return m, np.maximum(p, 0)

    def wape(y, p):
        return round(float(np.abs(y - p).sum() / y.sum() * 100), 2)

    # Model selection on a validation window that the test period never touches
    val_start, test_start = pd.Timestamp("2024-03-04"), pd.Timestamp("2024-03-18")
    tr_v, va = grid[grid.ts < val_start], grid[(grid.ts >= val_start) & (grid.ts < test_start)]
    selection = {name: wape(va.pickups, train_predict(cfg, tr_v, va)[1]) for name, cfg in candidates.items()}
    selection["baseline: 4-week same-hour mean"] = wape(va.pickups, va.same_hour_4wk_mean)
    best = min(candidates, key=lambda k: selection[k])
    print("validation WAPE:", selection, "-> chosen:", best)

    tr, te = grid[grid.ts < test_start], grid[grid.ts >= test_start].copy()
    m, te["forecast"] = train_predict(candidates[best], tr, te)
    m.save_model(MODELS / "demand_lgbm.txt")

    y = te["pickups"]
    metrics["demand"] = {
        "test_period": "2024-03-18 to 2024-03-31 (day-ahead, 50 zones x 336 hours)",
        "model_selection_validation_wape_pct": selection, "chosen": best,
        "model": {"r2": round(r2_score(y, te.forecast), 4), "mae": round(mean_absolute_error(y, te.forecast), 2),
                  "wape_pct": wape(y, te.forecast)},
        "baseline_same_hour_last_week": {"r2": round(r2_score(y, te.lag_168), 4),
                                         "mae": round(mean_absolute_error(y, te.lag_168), 2), "wape_pct": wape(y, te.lag_168)},
        "baseline_4_week_same_hour_mean": {"r2": round(r2_score(y, te.same_hour_4wk_mean), 4),
                                           "mae": round(mean_absolute_error(y, te.same_hour_4wk_mean), 2),
                                           "wape_pct": wape(y, te.same_hour_4wk_mean)},
    }
    city = te.groupby("ts")[["pickups", "forecast", "lag_168"]].sum().reset_index()
    metrics["demand"]["city_total_hourly"] = {"r2": round(r2_score(city.pickups, city.forecast), 4),
                                              "wape_pct": wape(city.pickups, city.forecast)}
    zones = con.execute("SELECT LocationID AS zone, Zone AS zone_name, Borough AS borough FROM zones").df()
    te.merge(zones, on="zone")[["zone", "zone_name", "borough", "ts", "pickups", "forecast", "lag_168"]] \
        .to_parquet(PROC / "demand_forecast_test.parquet", index=False)

    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(city.ts, city.pickups, color=SERIES[0], linewidth=1.6, label="Actual")
    ax.plot(city.ts, city.forecast, color=SERIES[1], linewidth=1.6, label="Day-ahead forecast")
    ax.set_ylim(0)
    ax.set_ylabel("Pickups per hour")
    ax.legend(loc="upper left", ncol=2)
    ax.set_title(f"Hourly pickups, 50 busiest zones combined: forecast vs actual "
                 f"(R² {metrics['demand']['city_total_hourly']['r2']:.3f})")
    fig.autofmt_xdate()
    finish(fig, IMG / "demand_forecast.png", "Test period 18-31 March 2024; the model never saw these weeks.")


def main(part="all"):
    con = duckdb.connect()
    path = RES / "model_metrics.json"
    metrics = json.loads(path.read_text()) if path.exists() else {}
    metrics["split"] = {"train": "2024-01-01 to 2024-02-29 (3M-row sample)", "test": "2024-03-01 to 2024-03-31 (all trips)"}
    if part in ("all", "trips"):
        train, test = load(con)
        metrics["split"]["test_rows"] = len(test)
        trip_models(train, test, metrics)
    if part in ("all", "demand"):
        if part == "demand":
            con.execute((ROOT / "sql" / "00_clean_trips.sql").read_text(encoding="utf-8-sig"))
        demand_model(con, metrics)
    (RES / "model_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "all")   # all | trips | demand
