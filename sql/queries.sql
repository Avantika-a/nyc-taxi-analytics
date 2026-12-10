-- Analysis queries. Each block starts with "-- name: <id>" so analysis.py can run and save them one by one.

-- name: data_quality
-- How many raw rows each cleaning rule removes.
SELECT
    count(*)                                   AS raw_rows,
    count(*) FILTER (WHERE bad_distance)       AS bad_distance,
    count(*) FILTER (WHERE bad_fare)           AS bad_fare,
    count(*) FILTER (WHERE bad_duration)       AS bad_duration,
    count(*) FILTER (WHERE outside_period)     AS outside_period,
    count(*) FILTER (WHERE NOT (bad_distance OR bad_fare OR bad_duration OR outside_period)) AS clean_rows
FROM trips_flagged;

-- name: headline_kpis
SELECT
    count(*)                              AS trips,
    round(sum(total_amount), 0)           AS gross_revenue,
    round(avg(trip_distance), 2)          AS avg_miles,
    round(median(duration_min), 1)        AS median_minutes,
    round(avg(total_amount), 2)           AS avg_ticket
FROM trips;

-- name: demand_by_hour_weekday
-- When do people ride? Trips by weekday x hour (heatmap).
SELECT
    dayofweek(tpep_pickup_datetime) AS dow,          -- 0 = Sunday
    strftime(tpep_pickup_datetime, '%a') AS weekday,
    hour(tpep_pickup_datetime) AS hour,
    count(*) AS trips
FROM trips
GROUP BY ALL
ORDER BY dow, hour;

-- name: speed_by_hour
-- Congestion: median speed and trip time by hour of day (trips under 20 miles).
SELECT
    hour(tpep_pickup_datetime) AS hour,
    round(median(speed_mph), 1)    AS median_mph,
    round(median(duration_min), 1) AS median_minutes,
    count(*) AS trips
FROM trips
WHERE trip_distance < 20
GROUP BY hour
ORDER BY hour;

-- name: top_pickup_zones
SELECT pickup_borough, pickup_zone, count(*) AS trips,
       round(100.0 * count(*) / sum(count(*)) OVER (), 2) AS pct_of_trips,
       round(avg(total_amount), 2) AS avg_ticket
FROM trips
GROUP BY ALL
ORDER BY trips DESC
LIMIT 15;

-- name: borough_flows
-- Where do trips start and end? Borough-to-borough matrix.
SELECT pickup_borough, dropoff_borough, count(*) AS trips
FROM trips
WHERE pickup_borough NOT IN ('Unknown', 'N/A') AND dropoff_borough NOT IN ('Unknown', 'N/A')
GROUP BY ALL
ORDER BY trips DESC
LIMIT 12;

-- name: tips_by_payment
-- Tips are only recorded for card payments, so tip % is computed on card trips.
SELECT
    CASE payment_type WHEN 1 THEN 'Credit card' WHEN 2 THEN 'Cash' WHEN 3 THEN 'No charge'
                      WHEN 4 THEN 'Dispute' ELSE 'Other/unknown' END AS payment,
    count(*) AS trips,
    round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct_of_trips,
    round(avg(tip_amount), 2) AS avg_tip,
    round(100 * sum(tip_amount) / nullif(sum(fare_amount), 0), 1) AS tip_pct_of_fare
FROM trips
GROUP BY ALL
ORDER BY trips DESC;

-- name: tip_pct_by_hour
SELECT hour(tpep_pickup_datetime) AS hour,
       round(100 * sum(tip_amount) / sum(fare_amount), 1) AS tip_pct_of_fare
FROM trips
WHERE payment_type = 1
GROUP BY hour
ORDER BY hour;

-- name: airport_trips
-- JFK (132), LaGuardia (138), Newark (1) vs everything else.
SELECT
    CASE WHEN PULocationID = 132 OR DOLocationID = 132 THEN 'JFK'
         WHEN PULocationID = 138 OR DOLocationID = 138 THEN 'LaGuardia'
         WHEN PULocationID = 1   OR DOLocationID = 1   THEN 'Newark'
         ELSE 'Non-airport' END AS trip_type,
    count(*) AS trips,
    round(avg(trip_distance), 1) AS avg_miles,
    round(avg(total_amount), 2) AS avg_ticket,
    round(100.0 * sum(total_amount) / sum(sum(total_amount)) OVER (), 1) AS pct_of_revenue
FROM trips
GROUP BY ALL
ORDER BY trips DESC;

-- name: daily_trips
SELECT CAST(tpep_pickup_datetime AS DATE) AS day, count(*) AS trips,
       round(sum(total_amount), 0) AS revenue
FROM trips
GROUP BY day
ORDER BY day;
