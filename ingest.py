"""Read trip and reference files and enforce a common landing schema."""

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (
    StructType, StructField, IntegerType,
    DoubleType, TimestampType, StringType
)


def make_spark(settings):
    # Local mode is convenient for coursework and demonstration. The master
    # can be changed in the YAML file when running on a Spark cluster.
    spark = (
        SparkSession.builder
        .appName(settings["app_name"])
        .master(settings["master"])
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.shuffle.partitions", settings["shuffle_partitions"])
        .config("spark.sql.session.timeZone", "America/New_York")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel(settings["log_level"])
    return spark


def trip_schema(config):
    columns = config["columns"]
    return StructType([
        StructField("VendorID", IntegerType(), True),
        StructField(columns["pickup"], TimestampType(), True),
        StructField(columns["dropoff"], TimestampType(), True),
        StructField("passenger_count", DoubleType(), True),
        StructField("trip_distance", DoubleType(), True),
        StructField("RatecodeID", IntegerType(), True),
        StructField("payment_type", IntegerType(), True),
        StructField(columns["origin"], IntegerType(), True),
        StructField(columns["destination"], IntegerType(), True),
        StructField("fare_amount", DoubleType(), True),
        StructField("tip_amount", DoubleType(), True),
        StructField("total_amount", DoubleType(), True)
    ])


def zone_schema(config):
    return StructType([
        StructField(config["columns"]["zone_key"], IntegerType(), True),
        StructField("Borough", StringType(), True),
        StructField("Zone", StringType(), True),
        StructField("service_zone", StringType(), True)
    ])


def read_file(spark, path, kind):
    # Read names before casting so shuffled CSV columns or newer optional
    # Parquet fields cannot shift values into the wrong analytical columns.
    if kind == "csv":
        data = spark.read.option("header", True).csv(path)
    elif kind == "json":
        data = spark.read.option("multiLine", True).json(path)
    elif kind == "parquet":
        data = spark.read.option("mergeSchema", True).parquet(path)
    else:
        raise ValueError("Unsupported input format: " + kind)

    return data.withColumn("source_file", F.input_file_name())


def source_signature(data):
    # Compare all original trip columns, not only the analytical subset.
    # Trips with identical selected fare and timing fields but distinct
    # other source attributes must not be incorrectly treated as duplicates.
    columns = sorted(name for name in data.columns if name != "source_file")
    payload = F.to_json(F.struct(*[F.col(name) for name in columns]),
                        options={"ignoreNullFields": "false"})
    return data.withColumn("_raw_signature", F.sha2(payload, 256))


def enforce_schema(data, schema, required):
    existing = {name.strip().lower(): name for name in data.columns}
    selected = []
    for field in schema.fields:
        name = existing.get(field.name.lower())
        if name is None:
            if field.name in required:
                raise ValueError("Missing required input column: " + field.name)
            value = F.lit(None).cast(field.dataType)
        else:
            safe_name = name.replace("`", "``")
            # try_cast converts invalid values to null instead of crashing.
            value = F.expr(f"try_cast(`{safe_name}` as {field.dataType.simpleString()})")
        selected.append(value.alias(field.name))
    metadata = ["source_file"]
    if "_raw_signature" in data.columns:
        metadata.append("_raw_signature")
    return data.select(*selected, *metadata)


def log_sources(data, name, location):
    # Track input file names, row counts and ingestion time separately from
    # trip records so metadata does not interfere with duplicate detection.
    log = data.groupBy("source_file").count()
    log = log.withColumn("ingested_at", F.current_timestamp())
    log.withColumn("dataset", F.lit(name)).write.mode("overwrite").json(location)
    log.show(truncate=False)


def ingest(spark, config):
    paths = config["paths"]
    keys = config["columns"]
    trips = read_file(spark, paths["trips"], paths["trips_format"])
    required_trips = [
        keys["pickup"], keys["dropoff"], "trip_distance",
        "fare_amount", "total_amount", keys["origin"], keys["destination"]
    ]
    print("Raw trip schema and sample:")
    trips.printSchema()
    trips.show(5, truncate=False)
    trips = enforce_schema(source_signature(trips), trip_schema(config), required_trips)
    zones = read_file(spark, paths["zones"], paths["zones_format"])
    print("Raw zone lookup schema and sample:")
    zones.printSchema()
    zones.show(5, truncate=False)
    zones = enforce_schema(zones, zone_schema(config), [keys["zone_key"], "Borough", "Zone"])

    log_sources(trips, "trips", paths["landing"] + "/trip_ingestion_log")
    log_sources(zones, "zones", paths["landing"] + "/zone_ingestion_log")
    from pathlib import Path
    report_path = Path(paths["summaries"])
    report_path.mkdir(parents=True, exist_ok=True)
    (report_path / "trip_schema.json").write_text(trips.schema.json(), encoding="utf-8")
    (report_path / "zone_schema.json").write_text(zones.schema.json(), encoding="utf-8")
    # Save normalized landing data once, which avoids rereading input CSV
    # each time a transformation or data-quality check is performed.
    trips.drop("source_file").write.mode("overwrite").parquet(paths["landing"] + "/trips")
    zones.drop("source_file").write.mode("overwrite").parquet(paths["landing"] + "/zones")
    return (
        spark.read.parquet(paths["landing"] + "/trips"),
        spark.read.parquet(paths["landing"] + "/zones")
    )
