"""Spark SQL business summaries and a simple same-data storage benchmark."""

from pathlib import Path
from time import perf_counter
from pyspark.sql import functions as F


QUERIES = {
    "overall_kpis": """
        SELECT COUNT(*) AS total_trips,
               COUNT(passenger_count) AS known_passenger_records,
               SUM(passenger_count) AS recorded_passengers,
               MIN(trip_distance) AS min_distance, MAX(trip_distance) AS max_distance,
               ROUND(AVG(trip_distance), 2) AS average_distance,
               MIN(fare_amount) AS min_fare, MAX(fare_amount) AS max_fare,
               ROUND(AVG(fare_amount), 2) AS average_fare,
               ROUND(AVG(total_amount), 2) AS average_total,
               ROUND(SUM(total_amount), 2) AS revenue,
               MIN(duration_minutes) AS min_duration, MAX(duration_minutes) AS max_duration,
               ROUND(AVG(duration_minutes), 2) AS average_duration
        FROM trips
    """,
    "passenger_distribution": """
        SELECT CASE WHEN passenger_missing THEN 'Unknown'
                    ELSE CAST(CAST(passenger_count AS INT) AS STRING) END AS passengers,
               COUNT(*) AS trips
        FROM trips GROUP BY 1 ORDER BY trips DESC
    """,
    "distance_histogram": """
        SELECT LEAST(FLOOR(trip_distance), 20) AS lower_mile,
               COUNT(*) AS trips
        FROM trips
        GROUP BY LEAST(FLOOR(trip_distance), 20)
        ORDER BY lower_mile
    """,
    "average_fare_borough": """
        SELECT pickup_borough, COUNT(*) AS trips,
               ROUND(AVG(fare_amount), 2) AS average_fare,
               MIN(fare_amount) AS min_fare, MAX(fare_amount) AS max_fare
        FROM trips GROUP BY pickup_borough ORDER BY average_fare DESC
    """,
    "origin_destination": """
        SELECT pickup_borough, pickup_zone, dropoff_borough, dropoff_zone,
               COUNT(*) AS trips, ROUND(AVG(fare_amount), 2) AS average_fare
        FROM trips GROUP BY pickup_borough, pickup_zone, dropoff_borough, dropoff_zone
        ORDER BY trips DESC LIMIT 25
    """,
    "hourly_demand": """
        SELECT pickup_hour, COUNT(*) AS trips,
               ROUND(AVG(fare_amount), 2) AS average_fare,
               ROUND(AVG(duration_minutes), 2) AS average_duration
        FROM trips GROUP BY pickup_hour ORDER BY pickup_hour
    """,
    "weekday_weekend": """
        SELECT CASE WHEN weekend THEN 'Weekend' ELSE 'Weekday' END AS day_type,
               pickup_hour, COUNT(*) AS trips,
               ROUND(AVG(average_speed), 2) AS speed_mph,
               ROUND(AVG(tip_percentage), 2) AS average_tip_percent
        FROM trips GROUP BY weekend, pickup_hour ORDER BY day_type, pickup_hour
    """,
    "top_pickup_zones": """
        SELECT pickup_borough, pickup_zone, COUNT(*) AS trips,
               ROUND(SUM(total_amount), 2) AS revenue
        FROM trips GROUP BY pickup_borough, pickup_zone
        ORDER BY trips DESC LIMIT 20
    """,
    "top_dropoff_zones": """
        SELECT dropoff_borough, dropoff_zone, COUNT(*) AS trips,
               ROUND(SUM(total_amount), 2) AS revenue
        FROM trips GROUP BY dropoff_borough, dropoff_zone
        ORDER BY trips DESC LIMIT 20
    """,
    "payment_methods": """
        SELECT CASE payment_type
                   WHEN 1 THEN 'Credit card'
                   WHEN 2 THEN 'Cash'
                   WHEN 3 THEN 'No charge'
                   WHEN 4 THEN 'Dispute'
                   WHEN 5 THEN 'Unknown'
                   WHEN 6 THEN 'Voided'
                   ELSE 'Unknown'
               END AS payment_method,
               COUNT(*) AS trips,
               ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_percent,
               ROUND(AVG(fare_amount), 2) AS average_fare,
               ROUND(AVG(tip_percentage), 2) AS recorded_tip_percent,
               COUNT(tip_percentage) AS recorded_tip_trips
        FROM trips GROUP BY 1 ORDER BY trips DESC
    """,
    "distance_fare": """
        SELECT FLOOR(trip_distance) AS distance_miles,
               COUNT(*) AS trips, ROUND(AVG(fare_amount), 2) AS average_fare,
               ROUND(AVG(total_amount), 2) AS average_total
        FROM trips WHERE trip_distance < 30
        GROUP BY FLOOR(trip_distance) ORDER BY distance_miles
    """,
    "daily_demand": """
        SELECT CAST(pickup_time AS DATE) AS trip_date,
               COUNT(*) AS trips, ROUND(SUM(total_amount), 2) AS revenue
        FROM trips GROUP BY CAST(pickup_time AS DATE) ORDER BY trip_date
    """,
    "borough_demand": """
        SELECT pickup_borough, COUNT(*) AS trips,
               ROUND(SUM(total_amount), 2) AS revenue,
               ROUND(AVG(trip_distance), 2) AS average_distance
        FROM trips GROUP BY pickup_borough ORDER BY trips DESC
    """,
    "monthly_kpis": """
        SELECT year, month, COUNT(*) AS trips,
               ROUND(SUM(total_amount), 2) AS revenue,
               ROUND(AVG(fare_amount), 2) AS average_fare,
               ROUND(AVG(duration_minutes), 2) AS average_duration,
               ROUND(AVG(average_speed), 2) AS average_speed,
               ROUND(AVG(tip_percentage), 2) AS average_tip_percentage
        FROM trips GROUP BY year, month ORDER BY year, month
    """
}


def run_analytics(spark, config):
    curated = spark.read.parquet(config["paths"]["curated"])
    curated.createOrReplaceTempView("trips")
    for name, query in QUERIES.items():
        summary = spark.sql(query)
        print("Exporting SQL summary:", name)
        summary.show(5, truncate=False)
        # Only aggregate results are written to single CSV parts. The full
        # trip dataset stays distributed in partitioned Parquet files.
        path = config["paths"]["summaries"] + "/" + name
        summary.coalesce(1).write.mode("overwrite").option("header", True).csv(path)
    return curated


def folder_size(path):
    # Measure local data files only, excluding small metadata and CRC files.
    return sum(file.stat().st_size for file in Path(path).rglob("*.parquet"))


def benchmark_storage(spark, curated, config):
    # Compare equivalent data and the same filtered query. Comparing raw rows
    # against a smaller cleaned dataset would not isolate partition pruning.
    reference = config["paths"]["landing"] + "/unpartitioned_benchmark"
    curated.write.mode("overwrite").option("compression", "snappy").parquet(reference)
    latest = curated.select("year", "month").orderBy(F.desc("year"), F.desc("month")).first()
    results = []
    for name, path in [
        ("Unpartitioned", reference),
        ("Partitioned", config["paths"]["curated"])
    ]:
        times = []
        for attempt in range(3):
            start = perf_counter()
            result = spark.read.parquet(path).filter(
                (F.col("year") == latest.year) & (F.col("month") == latest.month)
            ).agg(F.count("*").alias("trips"), F.sum("total_amount").alias("revenue")).first()
            times.append(perf_counter() - start)
        results.append((name, folder_size(path), min(times), result.trips, float(result.revenue)))
    if results[0][3] != results[1][3]:
        raise ValueError("Benchmark query returned inconsistent counts.")
    # Local benchmark timings depend on caching, hardware and file layout.
    # Report measured values; partitioning is not guaranteed to reduce size.
    spark.createDataFrame(results, [
        "layout", "bytes", "best_query_seconds", "trips", "revenue"
    ]).coalesce(1).write.mode("overwrite").option("header", True).csv(
        config["paths"]["summaries"] + "/storage_benchmark"
    )
