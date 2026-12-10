"""Run named SQL blocks ("-- name: x") with DuckDB and save each result as CSV."""
import re
import time
from pathlib import Path

import duckdb


def load_named_queries(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    parts = re.split(r"^-- name:\s*(\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def run_all(con: duckdb.DuckDBPyConnection, sql_file, out_dir, verbose=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, sql in load_named_queries(sql_file).items():
        t0 = time.perf_counter()
        df = con.sql(sql).df()
        ms = (time.perf_counter() - t0) * 1000
        df.to_csv(out_dir / f"{name}.csv", index=False)
        results[name] = df
        if verbose:
            print(f"[{ms:7.0f} ms] {name}  ({len(df)} rows)")
    return results
