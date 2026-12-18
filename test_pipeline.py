"""Small Spark tests. Execute with python -m unittest discover -s tests."""

import unittest
import yaml
from pyspark.sql import functions as F
from src.ingest import make_spark, source_signature
from src.transform import classify_rows, integrate_zones


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open("config/pipeline.yaml", encoding="utf-8") as file:
            cls.config = yaml.safe_load(file)
        cls.spark = make_spark(cls.config["spark"])

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_cleaning_rules(self):
        trips = self.spark.createDataFrame([
            ("2025-01-01 10:00:00", "2025-01-01 10:20:00", 4.0, 15.0, 3.0, 20.0),
            ("2025-01-01 10:00:00", "2025-01-01 09:00:00", 4.0, 15.0, 3.0, 20.0),
            ("2025-01-01 10:00:00", "2025-01-01 10:20:00", 0.0, 15.0, 3.0, 20.0)
        ], ["pickup_time", "dropoff_time", "trip_distance",
            "fare_amount", "tip_amount", "total_amount"])
        for column in ["pickup_time", "dropoff_time"]:
            trips = trips.withColumn(column, F.to_timestamp(column))
        results = classify_rows(trips, self.config)
        valid = results.filter("quality_status = 'Valid'").collect()
        self.assertEqual(len(valid), 1)
        self.assertAlmostEqual(valid[0].duration_minutes, 20)
        self.assertAlmostEqual(valid[0].average_speed, 12)
        self.assertAlmostEqual(valid[0].tip_percentage, 20)

    def test_lookup_missing_and_duplicates(self):
        trips = self.spark.createDataFrame([(1, 2), (999, 1)], ["pickup_id", "dropoff_id"])
        zones = self.spark.createDataFrame([
            (1, "Manhattan", "Midtown", "Yellow Zone"),
            (1, "Manhattan", "Midtown", "Yellow Zone"),
            (2, "Queens", "Astoria", "Boro Zone")
        ], ["LocationID", "Borough", "Zone", "service_zone"])
        joined = integrate_zones(trips, zones, self.config)
        self.assertEqual(joined.count(), 2)
        unknown = joined.filter("pickup_id = 999").first()
        self.assertEqual(unknown.pickup_borough, "Unknown")
        self.assertEqual(unknown.dropoff_borough, "Manhattan")
        self.assertFalse(unknown.pickup_matched)
        self.assertTrue(unknown.dropoff_matched)

    def test_exact_duplicates(self):
        rows = self.spark.createDataFrame(
            [(1, "A"), (1, "A"), (1, "B")], ["trip", "original_extra"]
        )
        marked = source_signature(rows)
        self.assertEqual(marked.dropDuplicates(["_raw_signature"]).count(), 2)



if __name__ == "__main__":
    unittest.main()
