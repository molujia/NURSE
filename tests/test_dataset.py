import csv
import tempfile
import unittest
from pathlib import Path

from nurse_stat_neural.dataset import CaseRef, read_telemetry


class TelemetryReaderTests(unittest.TestCase):
    def make_case(self, columns, rows):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with (folder / "simple_data.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)
        return CaseRef("test-case", 1_000, folder)

    def test_enhanced_profile_selects_one_latency_source_per_service(self):
        case = self.make_case(
            [
                "time", "a-service_latency-50", "a-service_latency-90", "b-service_latency-90",
                "b-service_latency", "c-service_latency-50", "c-service_cpu",
            ],
            [
                [1_000, 5, 9, 8, 10, 4, 1],
                [1_001, 6, "", 7, 11, 3, 2],
                [1_002, 7, 12, 6, 13, 2, 3],
            ],
        )
        telemetry = read_telemetry(case)
        a = "a-service", "latency"
        b = "b-service", "latency"
        c = "c-service", "latency"
        self.assertEqual(telemetry.series[a], ((0, 9.0), (2, 12.0)))
        self.assertEqual(telemetry.series[b], ((0, 10.0), (1, 11.0), (2, 13.0)))
        self.assertEqual(telemetry.series[c], ((0, 4.0), (1, 3.0), (2, 2.0)))
        self.assertEqual(telemetry.source_columns[a], "a-service_latency-90")
        self.assertEqual(telemetry.source_columns[b], "b-service_latency")
        self.assertEqual(telemetry.source_columns[c], "c-service_latency-50")

    def test_supplementary_metrics_and_legacy_candidate_scope(self):
        case = self.make_case(
            [
                "time", "a-service_cpu", "a-service_latency-90", "a-service_workload",
                "a-service_error", "b-service_latency", "dashboard_latency-90", "db-mongo_mem",
            ],
            [[1_000, 1, 2, 3, 4, 5, 6, 7]],
        )
        telemetry = read_telemetry(case, profile="sre")
        self.assertEqual(set(telemetry.series), {
            ("a-service", "cpu"), ("a-service", "latency"), ("a-service", "workload"),
            ("a-service", "error"), ("b-service", "latency"),
        })
        self.assertEqual(telemetry.series["a-service", "error"], ((0, 4.0),))
        legacy = read_telemetry(case, profile="legacy")
        self.assertEqual(legacy.series, {
            ("a-service", "cpu"): ((0, 1.0),),
            ("b-service", "latency"): ((0, 5.0),),
        })

    def test_conflicting_sample_is_not_taken_from_a_lower_quantile(self):
        case = self.make_case(
            ["time", "a-service_latency-90", "a-service_latency-50"],
            [[1_000, 9, 5], [1_000, 10, 5], [1_001, 11, 5]],
        )
        self.assertEqual(read_telemetry(case).series["a-service", "latency"], ((1, 11.0),))


if __name__ == "__main__":
    unittest.main()
