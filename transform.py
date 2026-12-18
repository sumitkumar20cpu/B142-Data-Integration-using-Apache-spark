"""Clean January trip records and enrich them with taxi zone information."""

from pyspark.sql import functions as F
from pyspark.sql.types import FloatType, DoubleType


def save_summary(frame, config, name):
    path = config["paths"]["summaries"] + "/" + name
    frame.coalesce(1).write.mode("overwrite").option("header", True).csv(path)


def profile(frame, stage, config):
    # Screen every column in one Spark aggregation instead of one job per field.
    count = frame.count()
    expressions = []
    for field in frame.schema.fields:
        if field.name.startswith("_"):
            continue
        column = F.col(field.name)
        missing = column.isNull()
        if isinstance(field.dataType, (DoubleType, FloatType)):
            missing = missing | F.isnan(column) | (F.abs(column) == float("inf"))
        expressions.append(F.sum(F.when(missing, 1).otherwise(0)).alias(field.name))
    values = frame.agg(*expressions).first().asDict()
    schema = {field.name: field.dataType.simpleString() for field in frame.schema.fields}
    rows = [(name, schema[name], count, int(value or 0), float((value or 0) / count) if count else 0.0)
            for name, value in values.items()]
    report = frame.sparkSession.createDataFrame(
        rows, ["column", "data_type", "rows", "missing_count", "missing_rate"]
    )
    save_summary(report, config, "missing_values_" + stage)
    print("Data quality profile:", stage, count, "rows")
    return count


def normalize_trips(trips, config):
    keys = config["columns"]
    trips = (
        trips.withColumnRenamed(keys["pickup"], "pickup_time")
        .withColumnRenamed(keys["dropoff"], "dropoff_time")
        .withColumnRenamed(keys["origin"], "pickup_id")
        .withColumnRenamed(keys["destination"], "dropoff_id")
    )
    # A missing or non-finite reading must not silently become a valid fare.
    for field in trips.schema.fields:
        if isinstance(field.dataType, (DoubleType, FloatType)):
            col = F.col(field.name)
            trips = trips.withColumn(field.name, F.when(~F.isnan(col) & (F.abs(col) != float("inf")), col))
    return trips


def classify_rows(trips, config):
    rules, features = config["cleaning"], config["features"]
    trips = trips.withColumn("duration_minutes", F.expr(features["duration_minutes"]))
    trips = trips.withColumn("average_speed", F.when(
        F.col("duration_minutes") > 0, F.expr(features["average_speed"])
    ))
    trips = trips.withColumn("tip_percentage", F.when(
        F.col("fare_amount") > 0, F.expr(features["tip_percentage"])
    ))
    reason = (
        F.when(F.col("pickup_time").isNull() | F.col("dropoff_time").isNull(), "Missing timestamp")
        .when((F.col("pickup_time") < F.lit(rules["start_date"]).cast("timestamp")) |
              (F.col("pickup_time") >= F.lit(rules["end_date"]).cast("timestamp")), "Outside study month")
        .when(F.col("duration_minutes") <= 0, "Invalid trip duration")
        .when(F.col("duration_minutes") > rules["max_duration_minutes"], "Excessive duration")
        .when(F.col("trip_distance").isNull(), "Missing distance")
        .when(F.col("trip_distance") <= rules["min_distance"], "Non-positive distance")
        .when(F.col("fare_amount").isNull(), "Missing fare")
        .when(F.col("fare_amount") <= rules["min_fare"], "Non-positive fare")
        .when(F.col("total_amount").isNull() | (F.col("total_amount") <= 0), "Invalid total")
        .when(F.col("average_speed") > rules["max_speed_mph"], "Excessive speed")
        .otherwise("Valid")
    )
    return trips.withColumn("quality_status", reason)


def clean_trips(trips, config):
    trips = normalize_trips(trips, config)
    raw_count = profile(trips, "before", config)
    # The signature contains the complete pre-cast raw record and avoids
    # using approximate trip keys that could merge different journeys.
    unique = trips.dropDuplicates(["_raw_signature"]).drop("_raw_signature")
    unique_count = unique.count()
    checked = classify_rows(unique, config).cache()
    rejected = checked.filter(F.col("quality_status") != "Valid")
    valid = checked.filter(F.col("quality_status") == "Valid")
    valid_count = valid.count()
    reasons = rejected.groupBy("quality_status").count()
    save_summary(reasons, config, "rejection_reasons")
    rejected_counts = [(r["quality_status"], r["count"]) for r in reasons.collect()]

    # Preserve unknown passenger counts by default, and distinguish true zero
    # counts from missing information. Median imputation is optional and flagged.
    passenger = F.col("passenger_count")
    valid = valid.withColumn("passenger_count", F.when(passenger >= 0, passenger))
    valid = valid.withColumn("passenger_missing", F.col("passenger_count").isNull())
    if config["cleaning"]["impute_passengers"]:
        median = valid.approxQuantile("passenger_count", [0.5], 0.01)
        if median:
            valid = valid.fillna(float(round(median[0])), subset=["passenger_count"])
    valid = valid.fillna(0, subset=["RatecodeID", "payment_type", "VendorID"])
    for name in ["pickup_date", "pickup_hour", "weekday", "weekend", "year", "month"]:
        valid = valid.withColumn(name, F.expr(config["features"][name]))
    valid = valid.drop("quality_status")

    audit = [
        ("Raw trip rows", raw_count),
        ("Exact duplicate rows", raw_count - unique_count),
        ("Rows after duplicate removal", unique_count),
        ("Rejected unique rows", unique_count - valid_count),
        ("Clean trip rows", valid_count)
    ]
    audit.extend(rejected_counts)
    if raw_count != valid_count + (raw_count - unique_count) + sum(n for _, n in rejected_counts):
        raise ValueError("Row count reconciliation failed.")
    if raw_count and (raw_count - valid_count) / raw_count > config["cleaning"]["max_rejected_rate"]:
        print("WARNING: trip removal rate exceeds the configured limit.")
    # Retain rejected data separately for review rather than overwriting raw.
    rejected.write.mode("overwrite").parquet(config["paths"]["landing"] + "/rejected_trips")
    path = config["paths"]["landing"] + "/clean_trips"
    valid.write.mode("overwrite").parquet(path)
    clean = trips.sparkSession.read.parquet(path)
    checked.unpersist()
    profile(clean, "after", config)
    return clean, audit


def prepare_zones(zones, config):
    key = config["columns"]["zone_key"]
    zones = zones.withColumnRenamed(key, "zone_id")
    for name in ["Borough", "Zone", "service_zone"]:
        cleaned = F.trim(F.col(name))
        zones = zones.withColumn(name, F.when(F.length(cleaned) > 0, cleaned))
    zones = zones.filter(F.col("zone_id").isNotNull()).dropDuplicates()
    conflicts = zones.groupBy("zone_id").count().filter("count > 1")
    if conflicts.limit(1).count():
        # Unresolved conflicting reference rows can multiply trip counts.
        # Fail explicitly so the input reference table can be corrected.
        raise ValueError("Conflicting taxi-zone lookup IDs detected.")
    return zones


def integrate_zones(trips, zones, config):
    zones = prepare_zones(zones, config)
    pickup = zones.select(
        F.col("zone_id").alias("pickup_id"),
        F.col("Borough").alias("pickup_borough"),
        F.col("Zone").alias("pickup_zone"),
        F.col("service_zone").alias("pickup_service_zone"),
        F.lit(True).alias("pickup_matched")
    )
    dropoff = zones.select(
        F.col("zone_id").alias("dropoff_id"),
        F.col("Borough").alias("dropoff_borough"),
        F.col("Zone").alias("dropoff_zone"),
        F.col("service_zone").alias("dropoff_service_zone"),
        F.lit(True).alias("dropoff_matched")
    )
    # Left broadcast joins retain all valid trips including unmatched IDs.
    integrated = trips.join(F.broadcast(pickup), "pickup_id", "left")
    integrated = integrated.join(F.broadcast(dropoff), "dropoff_id", "left")
    integrated = integrated.fillna(False, subset=["pickup_matched", "dropoff_matched"])
    return integrated.fillna("Unknown", subset=[
        "pickup_borough", "pickup_zone", "pickup_service_zone",
        "dropoff_borough", "dropoff_zone", "dropoff_service_zone"
    ])


def check_quality(integrated, audit, config):
    cleaned_count = dict(audit)["Clean trip rows"]
    integrated_count = integrated.count()
    if integrated_count != cleaned_count:
        raise ValueError("Zone joins unexpectedly changed the number of trips.")
    if not integrated_count:
        raise ValueError("No valid trip records remain after cleaning.")
    audit.append(("Integrated trip rows", integrated_count))
    counts = integrated.select(
        F.sum(F.col("pickup_matched").cast("int")).alias("pickup"),
        F.sum(F.col("dropoff_matched").cast("int")).alias("dropoff"),
        F.sum((F.col("pickup_matched") & F.col("dropoff_matched")).cast("int")).alias("both")
    ).first().asDict()
    rows = [(name, int(matched), integrated_count - int(matched),
             float(matched / integrated_count)) for name, matched in counts.items()]
    spark = integrated.sparkSession
    save_summary(spark.createDataFrame(audit, ["stage", "rows"]), config, "row_audit")
    save_summary(spark.createDataFrame(rows, ["join", "matched", "unmatched", "match_rate"]),
                 config, "integration_audit")
    for direction in ["pickup", "dropoff"]:
        if 1 - counts[direction] / integrated_count > config["cleaning"]["max_unknown_zone_rate"]:
            print("WARNING: high unmatched zone rate:", direction)
        # Explicit flags distinguish a matched TLC 'Unknown' lookup value
        # from an ID that is missing from the reference table entirely.
        unmapped = integrated.filter(~F.col(direction + "_matched")).groupBy(
            direction + "_id").count().orderBy(F.desc("count"))
        save_summary(unmapped, config, "unmatched_" + direction)
    profile(integrated, "integrated", config)


def write_curated(integrated, config):
    # Full snapshot overwrite is repeatable for the same input month.
    integrated.write.mode("overwrite").partitionBy("year", "month").option(
        "compression", "snappy"
    ).parquet(config["paths"]["curated"])
