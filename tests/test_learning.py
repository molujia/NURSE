import dataclasses
import math
import unittest

from nurse_stat_neural.learning import FaultPair, HealthyCheck, LearningSnapshot, build_snapshot


def healthy_checks():
    return [
        HealthyCheck(f"h{index}", index, index + 2, "cpu-v1", "worker",
                     "below_threshold", f"h-receipt-{index}")
        for index in range(1, 31)
    ]


def fault_pairs():
    return [
        FaultPair(f"f{index}", 100 + index, 110 + index, "cpu-v1", "worker", "gateway",
                  "supported", "below_threshold", f"root-{index}", f"control-{index}")
        for index in range(1, 13)
    ]


class LearningTests(unittest.TestCase):
    def test_promotion_is_independently_recomputed_and_repeatable(self):
        healthy, faults = healthy_checks(), fault_pairs()
        archive = build_snapshot(healthy, faults, cutoff=500, test_ids=("cpu-v1", "memory-v1"))
        same = build_snapshot([*reversed(healthy), healthy[0]], reversed(faults), cutoff=500,
                              test_ids=("memory-v1", "cpu-v1"))
        self.assertEqual(archive.version, same.version)
        self.assertEqual(archive, LearningSnapshot.from_dict(archive.to_dict()))
        cpu, memory = archive.evaluations
        self.assertEqual(cpu.healthy_evaluable, 30)
        self.assertAlmostEqual(cpu.false_trigger_upper, 1 - math.pow(0.025, 1 / 30))
        self.assertEqual(cpu.discrimination_p, 2 ** -12)
        self.assertTrue(cpu.promoted)
        self.assertFalse(memory.promoted)
        self.assertEqual(archive.weight("cpu-v1", at=501), 1.0)
        self.assertEqual(archive.weight("cpu-v1", at=500), 0.0)
        self.assertEqual(archive.weight("cpu-v1", at=archive.expires_at), 0.0)
        tampered = archive.to_dict()
        tampered["evaluations"][0]["weight"] = 0.5
        with self.assertRaisesRegex(ValueError, "recomputed provenance"):
            LearningSnapshot.from_dict(tampered)

    def test_labels_in_the_future_do_not_enter_the_snapshot(self):
        healthy, faults = healthy_checks(), fault_pairs()
        healthy[-1] = dataclasses.replace(healthy[-1], verified_at=500)
        faults[-1] = dataclasses.replace(faults[-1], event_time=500, verified_at=501)
        archive = build_snapshot(healthy, faults, cutoff=500)
        self.assertEqual(archive.evaluations[0].healthy_cases, 29)
        self.assertEqual(archive.evaluations[0].fault_cases, 11)
        self.assertIn("insufficient_paired_fault_cases", archive.evaluations[0].reasons)
        self.assertEqual(archive.weight("cpu-v1"), 0.0)

    def test_unknown_outcomes_do_not_convert_to_negatives(self):
        healthy = [
            dataclasses.replace(row, status="unknown") if index < 9 else row
            for index, row in enumerate(healthy_checks())
        ]
        faults = fault_pairs()
        faults[0] = dataclasses.replace(faults[0], root_status="unknown")
        summary = build_snapshot(healthy, faults, cutoff=500).evaluations[0]
        self.assertEqual(summary.healthy_evaluable, 21)
        self.assertEqual(summary.fault_evaluable, 11)
        self.assertIn("insufficient_healthy_coverage", summary.reasons)
        self.assertIn("insufficient_paired_fault_cases", summary.reasons)

    def test_healthy_activation_is_counted_once_across_services(self):
        healthy = healthy_checks()
        healthy.extend(dataclasses.replace(healthy[0], service=f"service-{index}", status="supported",
                                           receipt_id=f"secondary-{index}") for index in range(5))
        summary = build_snapshot(healthy, fault_pairs(), cutoff=500).evaluations[0]
        self.assertEqual(summary.healthy_evaluable, 30)
        self.assertEqual(summary.healthy_triggers, 1)

    def test_overlapping_or_ambiguous_cohorts_are_rejected(self):
        healthy, faults = healthy_checks(), fault_pairs()
        overlap = dataclasses.replace(faults[0], case_id=healthy[0].case_id,
                                      event_time=healthy[0].event_time)
        with self.assertRaisesRegex(ValueError, "disjoint cases"):
            build_snapshot(healthy, [overlap, *faults[1:]], cutoff=500)
        duplicate_pair = dataclasses.replace(faults[0], control_service="another-gateway",
                                             control_receipt_id="another-control", root_receipt_id="rerun")
        with self.assertRaisesRegex(ValueError, "at most one matched pair"):
            build_snapshot(healthy, [*faults, duplicate_pair], cutoff=500)

    def test_healthy_false_triggers_and_equal_support_block_promotion(self):
        healthy = [dataclasses.replace(row, status="supported") if index < 3 else row
                   for index, row in enumerate(healthy_checks())]
        faults = [dataclasses.replace(row, control_status="supported") for row in fault_pairs()]
        summary = build_snapshot(healthy, faults, cutoff=500).evaluations[0]
        self.assertIn("false_trigger_bound_exceeds_limit", summary.reasons)
        self.assertIn("insufficient_paired_discrimination", summary.reasons)
        self.assertEqual(summary.weight, 0)


if __name__ == "__main__":
    unittest.main()
