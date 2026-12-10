"""NYC Yellow Taxi analytics with DuckDB.

Runs sql/00_clean_trips.sql, then every named query in sql/queries.sql,
saves results to results/ and charts to images/.
"""
import time
from pathlib import Path

import duckdb
import numpy as np

from src.sql_runner import run_all
from src.viz_style import plt, SEQ, SERIES, INK_2, finish

ROOT = Path(__file__).parent
IMG = ROOT / "images"
IMG.mkdir(exist_ok=True)


def main():
    con = duckdb.connect()
    t0 = time.perf_counter()
    con.execute((ROOT / "sql" / "00_clean_trips.sql").read_text())
    print(f"Cleaned + joined trips in {time.perf_counter() - t0:.1f}s")
    r = run_all(con, ROOT / "sql" / "queries.sql", ROOT / "results")

    # 1. Demand heatmap: weekday x hour
    d = r["demand_by_hour_weekday"]
    order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    grid = d.pivot(index="weekday", columns="hour", values="trips").reindex(order)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    im = ax.imshow(grid.values / 1000, aspect="auto", cmap=SEQ)
    ax.set_yticks(range(7), order)
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_xlabel("Pickup hour")
    ax.grid(False)
    ax.set_title("Yellow taxi trips by weekday and pickup hour, Q1 2024 (thousands)")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01).outline.set_visible(False)
    finish(fig, IMG / "demand_heatmap.png", "Totals over Jan-Mar 2024 (13 of each weekday).")

    # 2. Speed by hour
    s = r["speed_by_hour"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(s["hour"], s["median_mph"], color=SERIES[0], marker="o", markersize=4)
    lo, hi = s.loc[s["median_mph"].idxmin()], s.loc[s["median_mph"].idxmax()]
    for row, va in ((lo, "top"), (hi, "bottom")):
        ax.annotate(f"{row.median_mph} mph at {int(row.hour):02d}:00", (row.hour, row.median_mph),
                    textcoords="offset points", xytext=(0, -10 if va == "top" else 8), ha="center", va=va, fontsize=9)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Pickup hour")
    ax.set_ylabel("Median speed (mph)")
    ax.set_ylim(0, hi.median_mph * 1.2)
    ax.set_title("Median taxi speed by pickup hour, Q1 2024")
    finish(fig, IMG / "speed_by_hour.png", "Trips under 20 miles; speed = distance / door-to-door time.")

    # 3. Top pickup zones
    z = r["top_pickup_zones"].head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.barh(z["pickup_zone"], z["trips"] / 1000, color=SERIES[0], height=0.6)
    for y, v in enumerate(z["trips"] / 1000):
        ax.text(v, y, f" {v:,.0f}k", va="center", fontsize=9, color=INK_2)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Trips (thousands)")
    ax.set_title("Top 10 pickup zones by trips, Q1 2024")
    finish(fig, IMG / "top_pickup_zones.png")

    # 4. Daily trips
    dd = r["daily_trips"]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(dd["day"], dd["trips"] / 1000, color=SERIES[0])
    low = dd.loc[dd["trips"].idxmin()]
    ax.annotate(f"{low.trips/1000:.0f}k on {low.day:%b %d}", (low.day, low.trips / 1000),
                textcoords="offset points", xytext=(0, -12), ha="center", va="top", fontsize=9)
    ax.set_ylim(0, dd["trips"].max() / 1000 * 1.15)
    ax.set_ylabel("Trips (thousands)")
    ax.set_title("Daily yellow taxi trips, Q1 2024")
    fig.autofmt_xdate()
    finish(fig, IMG / "daily_trips.png")

    # Benchmark: aggregate over the cleaned table
    t0 = time.perf_counter()
    n = con.sql("SELECT count(*), sum(total_amount) FROM trips GROUP BY PULocationID").df()
    print(f"Group-by over {con.execute('select count(*) from trips').fetchone()[0]:,} trips "
          f"into {len(n)} zones: {(time.perf_counter() - t0) * 1000:.0f} ms")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
