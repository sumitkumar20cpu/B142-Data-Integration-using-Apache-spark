"""Generate a small fictional taxi dataset to demonstrate the pipeline."""

from datetime import datetime, timedelta
from src.ingest import make_spark
from pathlib import Path
import csv
import json
import random
import yaml


def main():
    random.seed(42)
    folder = Path("data/demo")
    folder.mkdir(parents=True, exist_ok=True)
    columns = [
        "VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime",
        "passenger_count", "trip_distance", "RatecodeID", "payment_type",
        "PULocationID", "DOLocationID", "fare_amount", "tip_amount", "total_amount"
    ]
    rows = []
    for number in range(400):
        pickup = datetime(2025, 1, 1) + timedelta(
            days=random.randint(0, 30), hours=random.randint(0, 23)
        )
        minutes = random.randint(8, 40)
        distance = round(random.uniform(1, 7), 2)
        fare = round(4 + distance * 3, 2)
        payment = random.choice([1, 1, 2])
        tip = round(fare * 0.2, 2) if payment == 1 else 0
        rows.append([
            1, pickup, pickup + timedelta(minutes=minutes),
            random.randint(1, 4), distance, 1, payment,
            random.choice([1, 2, 3, 4]), random.choice([1, 2, 3, 4]),
            fare, tip, round(fare + tip + 2, 2)
        ])
    # Insert examples of corrupted and duplicate records for the audit.
    bad = rows[0].copy()
    bad[4] = 0
    invalid = rows[1].copy()
    invalid[2] = invalid[1] - timedelta(minutes=5)
    unmatched = rows[2].copy()
    unmatched[7] = 999
    rows.extend([bad, invalid, unmatched, rows[3].copy()])
    with open(folder / "trips.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)

    zones = [
        {"LocationID": 1, "Borough": "Manhattan", "Zone": " Midtown ", "service_zone": "Yellow Zone"},
        {"LocationID": 2, "Borough": "Queens", "Zone": "Long Island City"},
        {"LocationID": 3, "Borough": "Brooklyn", "Zone": "Downtown"},
        {"LocationID": 4, "Borough": "Bronx", "Zone": "Fordham"}
    ]
    with open(folder / "zones.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["LocationID", "Borough", "Zone", "service_zone"])
        writer.writeheader()
        writer.writerows(zones)
    with open("config/pipeline.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    # Create the same Parquet/CSV format combination as the real assignment.
    spark = make_spark(config["spark"])
    try:
        spark.read.option("header", True).option("inferSchema", True).csv(
            str(folder / "trips.csv")
        ).write.mode("overwrite").parquet(str(folder / "trips.parquet"))
    finally:
        spark.stop()
    config["paths"].update({
        "trips": "data/demo/trips.parquet", "trips_format": "parquet",
        "zones": "data/demo/zones.csv", "zones_format": "csv",
        "landing": "data/demo_landing", "curated": "data/demo_curated/trips",
        "summaries": "demo_results/tables", "charts": "demo_results/charts"
    })
    with open("config/demo.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file)
    print("Synthetic demonstration input files generated.")


if __name__ == "__main__":
    main()
