-- Build a cleaned view on top of the raw Parquet files.
-- DuckDB reads Parquet in place: no load step, no database server.
CREATE OR REPLACE VIEW raw_trips AS
SELECT * FROM read_parquet('data/raw/yellow_tripdata_*.parquet');

CREATE OR REPLACE TABLE zones AS
SELECT * FROM read_csv_auto('data/raw/taxi_zone_lookup.csv');

-- Study period: Q1 2024 (Jan-Mar). Widen outside_period if you download more months.
-- Data-quality rules. Each flag is kept so we can report how many rows each rule removes.
CREATE OR REPLACE VIEW trips_flagged AS
SELECT
    *,
    date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0 AS duration_min,
    trip_distance <= 0 OR trip_distance > 100                                 AS bad_distance,
    fare_amount <= 0 OR total_amount <= 0                                     AS bad_fare,
    date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) < 60
        OR date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) > 3 * 3600 AS bad_duration,
    tpep_pickup_datetime < TIMESTAMP '2024-01-01'
        OR tpep_pickup_datetime >= TIMESTAMP '2024-04-01'                    AS outside_period
FROM raw_trips;

CREATE OR REPLACE TABLE trips AS
SELECT
    t.*,
    pz.Borough AS pickup_borough,  pz.Zone AS pickup_zone,
    dz.Borough AS dropoff_borough, dz.Zone AS dropoff_zone,
    trip_distance / (duration_min / 60.0) AS speed_mph
FROM trips_flagged t
LEFT JOIN zones pz ON pz.LocationID = t.PULocationID
LEFT JOIN zones dz ON dz.LocationID = t.DOLocationID
WHERE NOT (bad_distance OR bad_fare OR bad_duration OR outside_period);
