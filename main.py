# NYC Yellow Taxi - January 2025 Big Data Management and Analytics.
# Run from the extracted project directory using Python and Java 17 or 21.
# Install packages: python -m pip install -r requirements.txt
# For real NYC yellow taxi data, put the trip Parquet and taxi zone lookup CSV
# at the paths in config/pipeline.yaml, then execute: python main.py
# For a small generated demonstration, execute: python generate_demo.py
# followed by: python main.py --config config/demo.yaml
# Demonstration results are synthetic, not evidence of actual city demand.

import argparse
from pathlib import Path
from time import perf_counter
import json
import platform
import yaml
from src.ingest import make_spark, ingest
from src.transform import clean_trips, integrate_zones, check_quality, write_curated
from src.analytics import run_analytics, benchmark_storage
from src.visualize import create_charts


def read_config(path):
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def main():
    parser = argparse.ArgumentParser(description="Run the NYC January 2025 batch analytics pipeline.")
    parser.add_argument("--config", default="config/pipeline.yaml")
    args = parser.parse_args()
    config = read_config(args.config)
    for name in ["trips", "zones"]:
        if not Path(config["paths"][name]).exists():
            raise FileNotFoundError("Input not found: " + config["paths"][name])
    timings = {}
    def run_stage(name, operation):
        started = perf_counter()
        result = operation()
        timings[name] = round(perf_counter() - started, 3)
        return result

    spark = make_spark(config["spark"])
    try:
        trips, zones = run_stage("ingestion", lambda: ingest(spark, config))
        clean, audit = run_stage("cleaning", lambda: clean_trips(trips, config))
        integrated = integrate_zones(clean, zones, config)
        run_stage("integration_audit", lambda: check_quality(integrated, audit, config))
        run_stage("parquet_write", lambda: write_curated(integrated, config))
        curated = run_stage("spark_sql", lambda: run_analytics(spark, config))
        if config["benchmark"]["enabled"]:
            benchmark_storage(spark, curated, config)
        run_stage("visualization", lambda: create_charts(config))
        # Compare measured file bytes rather than promising that Parquet is
        # always smaller. Raw and processed datasets contain different rows.
        def size(path):
            item = Path(path)
            if item.is_file():
                return item.stat().st_size
            return sum(p.stat().st_size for p in item.rglob("*") if p.is_file() and not p.name.startswith("."))
        report = {
            "environment": platform.platform(), "spark_version": spark.version,
            "spark_master": config["spark"]["master"],
            "raw_trip_bytes": size(config["paths"]["trips"]),
            "processed_bytes": size(config["paths"]["curated"]),
            "timings_seconds": timings,
            "study_start": config["cleaning"]["start_date"],
            "study_end_exclusive": config["cleaning"]["end_date"],
            "input_rows": dict(audit)["Raw trip rows"],
            "output_rows": dict(audit)["Integrated trip rows"]
        }
        path = Path(config["paths"]["summaries"]) / "performance.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Pipeline finished. Results are available in", config["paths"]["summaries"])
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
