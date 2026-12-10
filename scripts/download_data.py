"""Download NYC TLC Yellow Taxi trip data (Parquet) and the taxi zone lookup.

Usage:
    python scripts/download_data.py              # Q1 2024: Jan, Feb, Mar (default, ~160 MB)
    python scripts/download_data.py 2024-01 2024-02 2024-03
"""
import sys
import urllib.request
from pathlib import Path

BASE = "https://d37ci6vzurychx.cloudfront.net"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"already have {dest.name}")
        return
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"  -> {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")


def main(months: list[str]) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    fetch(f"{BASE}/misc/taxi_zone_lookup.csv", RAW / "taxi_zone_lookup.csv")
    for m in months:
        fetch(f"{BASE}/trip-data/yellow_tripdata_{m}.parquet", RAW / f"yellow_tripdata_{m}.parquet")


if __name__ == "__main__":
    main(sys.argv[1:] or ["2024-01", "2024-02", "2024-03"])
